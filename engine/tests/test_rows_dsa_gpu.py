"""Unit U2 (docs/prompt-rows.md; design review 15 section 3.5): a sparse (DSA) layer of a prompt piece by rows, both
stations' parts on one GB300, against the whole call: bits and times. No model, no server: vLLM's own
MultiHeadLatentAttentionWrapper.forward, KimiK3DSAIndexer.forward / score / _fused_k_insert, the indexer op
(DeepGEMM's scorer, DeepSelect) and MLAAttention (FlashInfer's TRT-LLM sparse MLA, FP8 cache; K31_DSA_ROW_SLICE's
slices) run on stand-in linears with the engine's prompt-path kernels (fp6.py's apply: int8 through bigm.py's table,
CUTLASS FP8 for g_proj, vLLM's block FP8 kernel for wq_index, BF16 for wkv_index) at Kimi K3.1's shapes, random weights
and inputs. prows.dsa_rows is a station's forward on its rows: the key side (q / kv-a projection, kv norm, the index
key, both cache inserts) on every row, the rest on its own rows.
Sections (SECTIONS, default "bits kernels time"):
  bits     per context and piece size: the whole call twice (the kernels' own determinism), then A's rows [0, m) and
           B's rows [m, T) (prows.dsa_rows; m = prows.dsa_cut: the indexer plan's boundary nearest T / 2): the layer's
           output rows, the top-k rows in their order, the new rows of the MLA cache and the index cache, bit for bit
  kernels  each own-row kernel against its rows of the whole call (DIAG lines, not the verdict): q_a norm, q_b,
           wq_index, the index query's quantization, g_proj, o_proj, o_proj in 2 / 4 / 8 row blocks (the Y blocks);
           the scorer and DeepSelect on one sub-chunk split in two calls at another row (a cut off the plan's
           boundaries) and on the halves of a one-sub-chunk piece
  time     CUDA events, median of REPS: the whole call; A's part; B's part (each alone on the GPU, as each station runs
           its own); each part's phases (key side, query side, index scoring and top-k, attention, gate and o_proj)
Env: CTXS (default "32768 131072 524288 1048576"), TS (default "8192 16384"), REPS (5), SEED,
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (vLLM's, default 512); the engine's prompt-path flags are set here as the duo profile
sets them (below). Output: PASS / FAIL lines, "ROWSDSA ..." lines with the numbers, "DIAG ..." lines, "KILL RULE" and
"ROWS DSA: ALL PASS" or "ROWS DSA: FAILED ...". The script ends itself after WATCHDOG_S (2,400 s).
   engine/tests/run_unit.sh rowsdsa test_rows_dsa_gpu.py        (or the window wrapper ur2.sh)"""
import os
import statistics
import sys
import threading
import time
import traceback
import types

# the engine's prompt-path flags as engine/profiles/fast.env and duo.env set them (flags.py reads K31_* per call)
for _k, _v in (("K31_FLAGS_FILE", "/nonexistent/k31-flags.json"), ("K31_I8_BIG_M_KERNEL", "1"),
               ("K31_BIGM_CFG", "/engine/profiles/bigm-duo.json"), ("K31_W8A16_BIG_M", "1"),
               ("K31_DSA_ROW_SLICE", "2048"), ("K31_PDL", "1"), ("K31_I8_PDL", "1")):
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

WATCHDOG_S = int(os.environ.get("WATCHDOG_S", "2400"))


def _timeout():
    print(f"ROWS DSA: FAILED (watchdog after {WATCHDOG_S} s)", flush=True)
    os._exit(3)


_wd = threading.Timer(WATCHDOG_S, _timeout)
_wd.daemon = True
_wd.start()
t_start = time.time()
dev = torch.device("cuda")
bf16, FP8 = torch.bfloat16, torch.float8_e4m3fn
HID, QR, KVR, PE, NOPE, V, H, TOPK, BS = 7168, 1536, 512, 64, 128, 128, 96, 2048, 64
IXH, IXD = 32, 128
SECTIONS = (os.environ.get("SECTIONS") or "bits kernels time").split()
CTXS = [int(v) for v in (os.environ.get("CTXS") or "32768 131072 524288 1048576").split()]
TS = [int(v) for v in (os.environ.get("TS") or "8192 16384").split()]
REPS = int(os.environ.get("REPS", "5"))
T_MAX = max(TS)
fails = []
gen = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "1513")))


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def say(msg):
    print(f"ROWSDSA {msg}", flush=True)


def diag(name, ok, detail=""):
    print(f"DIAG {'equal' if ok else 'DIFFERS'}: {name} {detail}", flush=True)


def randn(*s, scale=1.0):
    return torch.randn(*s, device=dev, generator=gen) * scale


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


def rows_differ(a, b):
    return int((a != b).reshape(a.shape[0], -1).any(1).sum()) if a.numel() else 0


print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}; contexts {CTXS}, pieces {TS}", flush=True)
from vllm.config import (CacheConfig, CompilationConfig, CompilationMode, SchedulerConfig,  # noqa: E402
                         VllmConfig, set_current_vllm_config)
from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment  # noqa: E402

cfg = VllmConfig(cache_config=CacheConfig(cache_dtype="fp8", block_size=BS),
                 scheduler_config=SchedulerConfig.default_factory(max_model_len=max(CTXS) + T_MAX,
                                                                  max_num_batched_tokens=T_MAX, max_num_seqs=4),
                 compilation_config=CompilationConfig(mode=CompilationMode.NONE, custom_ops=["all"]))
_ctx = set_current_vllm_config(cfg)
_ctx.__enter__()


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


init_distributed_environment(world_size=1, rank=0, distributed_init_method=f"tcp://127.0.0.1:{_free_port()}",
                             local_rank=0, backend="nccl")
ensure_model_parallel_initialized(1, 1)
from vllm.v1.worker.workspace import init_workspace_manager  # noqa: E402

init_workspace_manager(dev)

import vllm.forward_context as vfc  # noqa: E402
import vllm.model_executor.layers.attention.mla_attention as M  # noqa: E402
import vllm.model_executor.layers.sparse_attn_indexer  # noqa: E402,F401  (registers the indexer op)
import vllm.v1.attention.backends.mla.flashinfer_mla_sparse as F  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLAPrefillMetadata  # noqa: E402
from vllm.model_executor.layers.indexer_topk import deep_select_topk  # noqa: E402
from vllm.model_executor.layers.layernorm import RMSNorm  # noqa: E402
from vllm.model_executor.layers.linear import ColumnParallelLinear  # noqa: E402
from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8  # noqa: E402
from vllm.models.kimi_k3.nvidia import dsa as DSA  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops.dsa_indexer import (indexer_k_norm_quant_insert,  # noqa: E402
                                                        indexer_q_quant_fold_weights)
from vllm.utils.deep_gemm import fp8_fp4_mqa_logits, mqa_logits_mx_inputs  # noqa: E402
from vllm.v1.attention.backends.mla import indexer as VI  # noqa: E402

from k31_engine import prows, rowslice, w8i  # noqa: E402


# ------------------------------------------------------------------------------------------------- stand-in linears
class I8Lin:
    """K31_DENSE_FMT ...:w8i (fp6.py's apply): w8i.I8W; prompt-size calls through bigm.py's table (K31_BIGM_CFG)."""

    def __init__(self, n, k):
        self.iw = w8i.I8W((randn(n, k) * k ** -0.5).to(bf16))
        self.N = n

    def __call__(self, x):
        y = self.iw(x.reshape(-1, x.shape[-1]))
        return y.reshape(*x.shape[:-1], self.N), None


class C8Lin:
    """K31_DENSE_FMT g_proj:fp8c (fp6.py's apply): FP8 128 x 128 block weights, per-token-group FP8 activations,
    vLLM's CUTLASS blockwise GEMM."""

    def __init__(self, n, k):
        w = randn(n, k) * k ** -0.5
        wb = w.view(n // 128, 128, k // 128, 128)
        sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
        self.wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(FP8).view(n, k).contiguous()
        self.sw, self.N = sw.contiguous(), n

    def __call__(self, x):
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1]).to(bf16).contiguous()
        xq, sx = per_token_group_quant_fp8(x2, 128, column_major_scales=True, use_ue8m0=False)
        return ops.cutlass_scaled_mm(xq, self.wq.t(), sx, self.sw.t(), bf16).reshape(*lead, self.N), None


class Fp8BlockLin:
    """vLLM's online FP8 per-block linear (wq_index keeps it: no K31_DENSE_FMT entry): the kernel vLLM selects for the
    shape (FlashInfer below 32 rows, DeepGEMM above), its weights as Fp8PerBlockOnlineLinearMethod prepares them; the
    test_dsa_chain.py stand-in (per-token-group FP8, DeepGEMM) if that cannot be built here."""

    def __init__(self, n, k):
        w = (randn(n, k) * k ** -0.5).to(bf16)
        self.N = n
        try:
            from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
            from vllm.model_executor.layers.quantization.utils.quant_utils import (GroupShape, create_fp8_quant_key,
                                                                                    kFp8Dynamic128Sym)
            from vllm.utils.deep_gemm import per_block_cast_to_fp8
            self.kern = init_fp8_linear_kernel(
                activation_quant_key=kFp8Dynamic128Sym,
                weight_quant_key=create_fp8_quant_key(static=True, group_shape=GroupShape(128, 128)),
                input_dtype=bf16, out_dtype=bf16, weight_shape=(n, k), module_name="U2 wq_index")
            lay = torch.nn.Module()
            qw, sinv = per_block_cast_to_fp8(w, block_size=[128, 128], use_ue8m0=False)
            lay.register_parameter("weight", torch.nn.Parameter(qw, requires_grad=False))
            lay.register_parameter("weight_scale_inv", torch.nn.Parameter(sinv, requires_grad=False))
            lay.weight_block_size = [128, 128]
            lay.input_scale = None
            self.kern.process_weights_after_loading(lay)
            self.lay = lay
            y = self.kern.apply_weights(lay, torch.zeros((64, k), dtype=bf16, device=dev), None)   # (it runs here)
            assert tuple(y.shape) == (64, n), tuple(y.shape)
            self.how = type(self.kern).__name__
        except Exception as ex:  # noqa: BLE001
            from vllm.model_executor.layers.quantization.utils import fp8_utils
            from vllm.utils import deep_gemm as dgw
            q, s = dgw.per_block_cast_to_fp8(w, block_size=[128, 128], use_ue8m0=False)
            q, s = fp8_utils.deepgemm_post_process_fp8_weight_block(wq=q, ws=s, quant_block_shape=(128, 128),
                                                                    use_e8m0=True)
            self.q, self.s, self.kern = q, s, None
            self.how = f"the DeepGEMM stand-in (vLLM's kernel not built here: {type(ex).__name__}: {ex})"

    def __call__(self, x):
        if self.kern is not None:
            return self.kern.apply_weights(self.lay, x, None), None
        from vllm.model_executor.layers.quantization.utils import fp8_utils
        from vllm.utils import deep_gemm as dgw
        xq, sx = fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
        y = torch.empty((x.shape[0], self.N), dtype=bf16, device=dev)
        dgw.fp8_gemm_nt((xq, sx), (self.q, self.s), y, is_deep_gemm_e8m0_used=True)
        return y, None


class B16Lin:
    """An unquantized linear (wkv_index: quant_config None): F.linear, cuBLAS."""

    def __init__(self, n, k):
        self.w = (randn(n, k) * k ** -0.5).to(bf16)

    def __call__(self, x):
        return torch.nn.functional.linear(x, self.w), None


def rms(n):
    m = RMSNorm(n, eps=1e-6).to(dev)
    m.weight.data.copy_((1 + 0.1 * randn(n)).to(m.weight.dtype))
    return m


# ------------------------------------------------------------------------------------- the indexer and the wrapper
class IX:
    """A KimiK3DSAIndexer's state with vLLM's own methods (no module: its cache registration needs a model)."""
    forward = DSA.KimiK3DSAIndexer.forward
    score = DSA.KimiK3DSAIndexer.score
    _fused_k_insert = DSA.KimiK3DSAIndexer._fused_k_insert
    _shardq_indexer_rows = DSA.KimiK3DSAIndexer._shardq_indexer_rows

    def __call__(self, *a, **k):
        return self.forward(*a, **k)


class W:
    """A MultiHeadLatentAttentionWrapper's state with vLLM's own forward."""
    forward = MultiHeadLatentAttentionWrapper.forward

    def __call__(self, *a, **k):
        return self.forward(*a, **k)


topk_buf = torch.full((T_MAX, TOPK), -1, dtype=torch.int32, device=dev)
old_dtype = torch.get_default_dtype()
torch.set_default_dtype(bf16)
try:
    with torch.device(dev):
        kv_b = ColumnParallelLinear(KVR, H * (NOPE + V), bias=False, params_dtype=bf16, quant_config=None,
                                    prefix="model.layers.3.self_attn.kv_b_proj")
        kv_b.weight.data.copy_((torch.randn(tuple(kv_b.weight.shape), generator=torch.Generator(device="cpu").manual_seed(7),
                                            dtype=torch.float32, device="cpu") * KVR ** -0.5).to(device=dev, dtype=bf16))
        attn = M.MLAAttention(num_heads=H, scale=(NOPE + PE) ** -0.5, qk_nope_head_dim=NOPE, qk_rope_head_dim=PE,
                              v_head_dim=V, q_lora_rank=QR, kv_lora_rank=KVR, kv_b_proj=kv_b,
                              cache_config=cfg.cache_config, quant_config=None, prefix="model.layers.3.self_attn.attn",
                              attn_backend=F.FlashInferMLASparseTRTLLMBackend, use_sparse=True,
                              indexer=types.SimpleNamespace(topk_indices_buffer=topk_buf), topk_indices_buffer=topk_buf)
        attn.process_weights_after_loading(bf16)
        q_a_norm, kv_a_norm = rms(QR), rms(KVR)
finally:
    torch.set_default_dtype(old_dtype)
F._reserve_kv_counters(dev, T_MAX, F.trtllm_gen_query_heads(H))
rowslice.install_dsa(M)                                  # K31_DSA_ROW_SLICE=2048: the prompt's attention in slices

ix = IX()
ix.__dict__.update(
    index_head_dim=IXD, index_num_heads=IXH, indexer_weight_scale=IXH ** -0.5, index_softmax_scale=IXD ** -0.5,
    topk_tokens=TOPK, index_rope_dim=0, use_fp4_cache=False, padded_index_num_heads=32, quant_block_size=IXD,
    scale_fmt="ue8m0", max_model_len=max(CTXS) + T_MAX, max_total_seq_len=max(CTXS) + T_MAX, topk_indices_buffer=topk_buf,
    use_pcp=False, _parallel_config=types.SimpleNamespace(pcp_shard_decode_requests=False),
    dense_mha_metadata_layer_name=attn.layer_name, shardq_layer_name="", dcp_rank=0, dcp_world_size=1,
    cp_kv_cache_interleave_size=1, topk_backend="deep_select", dcp_local_topk=0, use_fused_k_insert=True,
    k_index_norm=types.SimpleNamespace(weight=(1 + 0.1 * randn(IXD)).to(bf16), bias=(0.1 * randn(IXD)).to(bf16),
                                       eps=1e-6),
    wq_index=Fp8BlockLin(IXH * IXD, QR), wkv_index=B16Lin(IXD + IXH, HID),
    k_cache=types.SimpleNamespace(prefix="model.layers.3.self_attn.dsa_indexer.k_cache", kv_cache=None))
w = W()
w.__dict__.update(
    hidden_size=HID, qk_nope_head_dim=NOPE, qk_rope_head_dim=PE, qk_head_dim=NOPE + PE, v_head_dim=V, q_lora_rank=QR,
    kv_lora_rank=KVR, num_heads=H, fused_qkv_a_proj=I8Lin(QR + KVR + PE, HID), kv_a_proj_with_mqa=None,
    q_a_layernorm=q_a_norm, q_b_proj=I8Lin(H * (NOPE + PE), QR), q_proj=None, kv_a_layernorm=kv_a_norm, kv_b_proj=kv_b,
    rotary_emb=None, o_proj=I8Lin(HID, H * V), indexer=ix, indexer_rope_emb=None, is_sparse=True,
    g_proj=C8Lin(H * V, HID), skip_topk=False, fuse_qkv_rmsnorm=False, dcp_q_replicate=False, topk_tokens=TOPK,
    topk_indices_buffer=topk_buf, mla_attn=attn, prefix="model.layers.3.self_attn")
say(f"layer: MLA impl {type(attn.impl).__name__}, kv cache {attn.kv_cache_dtype}; wq_index on {ix.wq_index.how}; "
    f"K31_DSA_ROW_SLICE {os.environ['K31_DSA_ROW_SLICE']}, bigm table {os.environ['K31_BIGM_CFG']}; "
    f"logits budget {prows.logits_budget_bytes() >> 20} MiB ({time.time() - t_start:.0f} s)")


# --------------------------------------------------------------------------------------------- caches and metadata
class Ctx:
    """One request with C keys at the piece's end: the caches (the earlier P = C - T keys random, inserted as vLLM
    does), the block table, the step's metadata for a piece of T rows."""

    def __init__(self, C, T):
        self.C, self.T, self.P = C, T, C - T
        nb = -(-C // BS)
        self.NB = nb + 8
        perm = torch.randperm(self.NB, device=dev, generator=gen)[:nb].to(torch.int32)
        self.bt = perm.view(1, nb).contiguous()
        self.kv = torch.empty((self.NB, BS, KVR + PE), dtype=torch.uint8, device=dev)
        flat = self.kv.view(-1)
        step = 1 << 26
        for i in range(0, flat.numel(), step):
            n = min(step, flat.numel() - i)
            flat[i:i + n] = (torch.randn(n, device=dev, generator=gen) * 0.5).to(FP8).view(torch.uint8)
        self.icache = torch.zeros((self.NB, BS, IXD + 4), dtype=torch.uint8, device=dev)
        for p0 in range(0, self.P, T_MAX):                 # the earlier keys through vLLM's own insert
            p1 = min(self.P, p0 + T_MAX)
            pos = torch.arange(p0, p1, device=dev)
            slots = (self.bt[0, pos // BS].long() * BS + pos % BS)
            indexer_k_norm_quant_insert(randn(p1 - p0, IXD).to(bf16), ix.k_index_norm.weight, ix.k_index_norm.bias,
                                        ix.k_index_norm.eps, slots, self.icache, topk_buf, p1 - p0)
        pos = torch.arange(self.P, C, device=dev)
        self.slots = (self.bt[0, pos // BS].long() * BS + pos % BS).contiguous()
        self.positions = pos
        qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
        seq = torch.tensor([C], dtype=torch.int32, device=dev)
        pf = SparseMLAPrefillMetadata(block_table=self.bt, query_start_loc=qsl, max_query_len=T, use_dense_mha=False)
        self.md = F.FlashInferMLASparseMetadata(
            num_reqs=1, max_query_len=T, max_seq_len=C, num_actual_tokens=T, query_start_loc=qsl,
            slot_mapping=self.slots, num_decodes=0, num_decode_tokens=0, num_prefills=1, block_table=self.bt,
            req_id_per_token=torch.zeros(T, dtype=torch.int32, device=dev), seq_lens=seq, block_size=BS,
            topk_tokens=TOPK, prefill_max_seq_len=C, prefill=pf)
        specs = VI.DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks(
            torch.tensor([C], device="cpu"), torch.tensor([T], device="cpu"), 1 << 40, prows.logits_budget_bytes(), 0)
        chunks = []
        try:                                             # vLLM's builder (as the engine's metadata is made) ...
            for rs, qs in specs:
                c = VI.build_prefill_chunk_metadata(rs.start, rs.stop, qsl, qsl.cpu(), seq, seq, seq.cpu(), self.bt,
                                                    1, query_slice=qs, skip_kv_gather=qs.start > 0)
                if c is not None:
                    chunks.append(c)
            how = "vLLM's chunk builder"
        except Exception as ex:  # noqa: BLE001         # ... else the same values by hand (one request: a row at
            chunks = []                                  # position p scores keys [0, p])
            cu = torch.tensor([0, C], dtype=torch.int32, device=dev)
            for _, qs in specs:
                q0, q1 = qs.start, qs.stop
                chunks.append(VI.DeepseekV32IndexerPrefillChunkMetadata(
                    block_table=self.bt, cu_seqlen_ks=torch.zeros(q1 - q0, dtype=torch.int32, device=dev),
                    cu_seqlen_ke=torch.arange(self.P + q0 + 1, self.P + q1 + 1, dtype=torch.int32, device=dev),
                    cu_seq_lens=cu, token_to_seq=torch.zeros(C, dtype=torch.int32, device=dev), total_seq_lens=C,
                    max_seqlen_k=C, token_start=q0, token_end=q1, num_reqs=1, skip_kv_gather=q0 > 0,
                    local_cu_seq_lens=cu, local_total_seq_lens=C, max_local_total_seq_lens=C))
            how = f"by hand (vLLM's builder: {type(ex).__name__}: {ex})"
        self.how = how
        self.imeta = VI.DeepseekV32IndexerMetadata(
            seq_lens=seq, max_seq_len=C, slot_mapping=self.slots, num_decodes=0, num_decode_tokens=0, num_prefills=1,
            num_prefill_tokens=T, prefill=VI.DeepseekV32IndexerPrefillMetadata(chunks, max_prefill_seq_len=C))
        self.spans = [(c.token_start, c.token_end) for c in chunks]
        self.m = prows.dsa_cut(T, [s for s, _ in self.spans])
        self.x = randn(T, HID).to(bf16)

    def bind(self):
        attn.kv_cache = self.kv
        ix.k_cache.kv_cache = self.icache

    def fc(self):
        return vfc.override_forward_context(vfc.create_forward_context(
            {attn.layer_name: self.md, ix.k_cache.prefix: self.imeta}, cfg, slot_mapping={attn.layer_name: self.slots}))

    def new_rows(self):
        """The piece's new cache rows: the MLA cache's and the index cache's bytes at its slots."""
        b, o = self.slots // BS, self.slots % BS
        return self.kv[b, o].clone(), self.icache[b, o].clone()


def whole(c):
    with c.fc():
        y = w(c.positions, c.x)
    return y


def part(c, a, b):
    with c.fc():
        y = prows.dsa_rows(w, c.positions, c.x, a, b)
    return y


def timed(fn, reps=REPS):
    for _ in range(2):
        fn()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def phases(c, a, b, reps=REPS):
    """prows.dsa_rows's steps with an event between them (ms, medians): key side, query side, index scoring and
    top-k, attention, gate and o_proj."""
    out = {k: [] for k in ("key", "query", "index", "attention", "out")}
    for k in range(reps + 2):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        torch.cuda.synchronize()
        with c.fc():
            fc = vfc.get_forward_context()
            am = fc.attn_metadata
            T = c.x.shape[0]
            ev[0].record()
            qkv = w.fused_qkv_a_proj(c.x)[0]
            q_c, kv_lora = qkv.split([QR, KVR + PE], dim=-1)
            kv_c, k_pe = kv_lora.split([KVR, PE], dim=-1)
            kvn = w.kv_a_layernorm(kv_c)
            k_pe = k_pe.unsqueeze(1)
            ik, iw = ix.wkv_index(c.x)[0].split([IXD, IXH], dim=-1)
            ix._fused_k_insert(ik, T)
            attn.update_kv_cache(kvn, k_pe, attn.kv_cache, c.slots, c.md, attn.kv_cache_dtype, attn._k_scale)
            ev[1].record()
            qn = w.q_a_layernorm(q_c[a:b])
            q = w.q_b_proj(qn)[0].view(-1, H, NOPE + PE)
            iq = ix.wq_index(qn)[0].view(-1, IXH, IXD)
            ev[2].record()
            with prows._Swap(am, ix.k_cache.prefix, prows.indexer_rows_meta(c.imeta, a, b)):
                ix.score(c.x[a:b], iq, iw[a:b], None)
            ev[3].record()
            o = q.new_empty((b - a, H * V))
            attn.forward_impl(q, kvn[a:b], k_pe[a:b], attn.kv_cache, prows.mla_rows_meta(c.md, a, b), output=o)
            ev[4].record()
            w.o_proj(o * w.g_proj(c.x[a:b])[0].sigmoid())
            ev[5].record()
        torch.cuda.synchronize()
        if k >= 2:
            for i, key in enumerate(out):
                out[key].append(ev[i].elapsed_time(ev[i + 1]))
    return {k: statistics.median(v) for k, v in out.items()}


# --------------------------------------------------------------------------------------------------------- run
summary = []
for T in TS:
    for C in CTXS:
        if T > C:
            continue
        try:
            t0 = time.time()
            c = Ctx(C, T)
            c.bind()
            m = c.m
            R = prows.subchunk_rows(C)
            say(f"{T} rows at {C} keys: {len(c.spans)} indexer sub-chunk(s) of {R} rows; cut at {m} "
                f"({'a plan boundary' if m in [s for s, _ in c.spans] else 'inside the one sub-chunk'}); "
                f"all-MQA path {not attn._use_sparse_mha(c.md)}; metadata {c.how} (set up in {time.time() - t0:.0f} s)")
            if attn._use_sparse_mha(c.md):
                check(f"{T} rows at {C} keys: the piece takes the sparse all-MQA path (else the rows are not split)",
                      False)
                continue
            if "bits" in SECTIONS:
                y0 = whole(c)
                tk0 = topk_buf[:T].clone()
                kv0, ic0 = c.new_rows()
                y1 = whole(c)
                det = torch.equal(y0, y1) and torch.equal(tk0, topk_buf[:T])
                check(f"{T} rows at {C} keys: the whole call twice, the same bits (output, top-k)", det,
                      "" if det else f"(max abs {maxdiff(y0, y1):.3e})")
                ya = part(c, 0, m)
                tka = topk_buf[:m].clone()
                kva, ica = c.new_rows()
                yb = part(c, m, T)
                tkb = topk_buf[:T - m].clone()
                kvb, icb = c.new_rows()
                eq_y = torch.equal(ya, y0[:m]) and torch.equal(yb, y0[m:])
                eq_t = torch.equal(tka, tk0[:m]) and torch.equal(tkb, tk0[m:])
                eq_ts = torch.equal(tka.sort(1).values, tk0[:m].sort(1).values) and \
                    torch.equal(tkb.sort(1).values, tk0[m:].sort(1).values)
                eq_c = all(torch.equal(u, v) for u, v in ((kva, kv0), (ica, ic0), (kvb, kv0), (icb, ic0)))
                check(f"{T} rows at {C} keys: A's [0, {m}) and B's [{m}, {T}) output rows = the whole call's, bit for bit",
                      eq_y, "" if eq_y else f"(A max abs {maxdiff(ya, y0[:m]):.3e}, {rows_differ(ya, y0[:m])} rows; "
                                            f"B max abs {maxdiff(yb, y0[m:]):.3e}, {rows_differ(yb, y0[m:])} rows)")
                check(f"{T} rows at {C} keys: the top-k rows, in their order", eq_t,
                      "" if eq_t else f"(as sets: {'equal' if eq_ts else 'DIFFERENT'})")
                check(f"{T} rows at {C} keys: the MLA and index caches' new rows written by each part = the whole's",
                      eq_c)
                summary.append((T, C, eq_y and eq_t and eq_c))
                del y0, y1, ya, yb
            if "kernels" in SECTIONS:
                with c.fc():
                    qkv = w.fused_qkv_a_proj(c.x)[0]
                    q_c = qkv[:, :QR]
                    qn = w.q_a_layernorm(q_c)
                    for a, b in ((0, m), (m, T)):
                        qa = w.q_a_layernorm(q_c[a:b])
                        diag(f"{T}/{C} rows [{a}, {b}): q_a norm", torch.equal(qa, qn[a:b]))
                        for nm, lin in (("q_b (int8, bigm)", w.q_b_proj), ("wq_index (FP8 block)", ix.wq_index)):
                            f, p = lin(qn)[0], lin(qn[a:b])[0]
                            diag(f"{T}/{C} rows [{a}, {b}): {nm}", torch.equal(p, f[a:b]),
                                 f"(max abs {maxdiff(p, f[a:b]):.3e}, rows {rows_differ(p, f[a:b])})")
                        g, gp = w.g_proj(c.x)[0], w.g_proj(c.x[a:b])[0]
                        diag(f"{T}/{C} rows [{a}, {b}): g_proj (CUTLASS FP8)", torch.equal(gp, g[a:b]),
                             f"(max abs {maxdiff(gp, g[a:b]):.3e})")
                        iq = ix.wq_index(qn)[0].view(-1, IXH, IXD)
                        iw = ix.wkv_index(c.x)[0][:, IXD:]
                        sc = ix.index_softmax_scale * ix.indexer_weight_scale
                        f8, fw = indexer_q_quant_fold_weights(iq, iw, sc, 32)
                        p8, pw = indexer_q_quant_fold_weights(iq[a:b], iw[a:b], sc, 32)
                        diag(f"{T}/{C} rows [{a}, {b}): the index query's FP8 and folded weights",
                             torch.equal(p8.view(torch.uint8), f8[a:b].view(torch.uint8)) and torch.equal(pw, fw[a:b]))
                    xo = randn(T, H * V).to(bf16)
                    f = w.o_proj(xo)[0]
                    for a, b in ((0, m), (m, T)):
                        p = w.o_proj(xo[a:b])[0]
                        diag(f"{T}/{C} rows [{a}, {b}): o_proj (int8, bigm)", torch.equal(p, f[a:b]),
                             f"(max abs {maxdiff(p, f[a:b]):.3e}, rows {rows_differ(p, f[a:b])})")
                        for nb in (2, 4, 8):
                            pb = torch.cat([w.o_proj(xo[r0:r1])[0] for r0, r1 in prows.y_blocks(a, b, nb)])
                            diag(f"{T}/{C} rows [{a}, {b}): o_proj in {nb} row blocks", torch.equal(pb, f[a:b]),
                                 f"(max abs {maxdiff(pb, f[a:b]):.3e})")
                # the scorer and DeepSelect on rows of one sub-chunk split at another row (a cut off the plan)
                q0, q1 = c.spans[len(c.spans) // 2]
                if q1 - q0 >= 8:
                    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales
                    mid = q0 + (q1 - q0) // 2 + 3
                    kq = torch.empty((C, IXD), dtype=FP8, device=dev)            # the op's gather workspace
                    kraw = torch.empty((C, 4), dtype=torch.uint8, device=dev)
                    ch = c.imeta.prefill.chunks[0]
                    ops.cp_gather_indexer_k_quant_cache(c.icache, kq, kraw, ch.block_table, ch.local_cu_seq_lens)
                    ksc = kraw.view(torch.int32 if mqa_logits_use_mx_scales() else torch.float32).squeeze(-1)
                    qx = (randn(q1 - q0, IXH, IXD) * 2).to(FP8)
                    wx = randn(q1 - q0, IXH, scale=2 ** -6).float()
                    pos_ke = torch.arange(C - T + q0 + 1, C - T + q1 + 1, dtype=torch.int32, device=dev)

                    def lg_pick(r0, r1):
                        qs_, ws_ = mqa_logits_mx_inputs(qx[r0:r1], None, wx[r0:r1])
                        kss = torch.zeros(r1 - r0, dtype=torch.int32, device=dev)
                        ke = pos_ke[r0:r1].contiguous()
                        lg = fp8_fp4_mqa_logits((qx[r0:r1], qs_), (kq, ksc), ws_, kss, ke, C)
                        z = lg.masked_fill(torch.arange(lg.shape[1], device=dev)[None] >= ke[:, None], 0)
                        o = torch.full((r1 - r0, TOPK), -1, dtype=torch.int32, device=dev)
                        deep_select_topk(lg, TOPK, end=ke, output_idx=o)
                        return z, o
                    zf, of = lg_pick(0, q1 - q0)
                    za, oa = lg_pick(0, mid - q0)
                    zb, ob = lg_pick(mid - q0, q1 - q0)
                    w_ = min(zf.shape[1], za.shape[1], zb.shape[1])
                    diag(f"{T}/{C} the scorer on sub-chunk [{q0}, {q1}) split at {mid}: logits",
                         torch.equal(torch.cat([za[:, :w_], zb[:, :w_]]), zf[:, :w_]))
                    diag(f"{T}/{C} DeepSelect on the same split: picks in their order",
                         torch.equal(torch.cat([oa, ob]), of),
                         f"(as sets {'equal' if torch.equal(torch.cat([oa, ob]).sort(1).values, of.sort(1).values) else 'DIFFERENT'})")
                    del kq, kraw
            if "time" in SECTIONS:
                tw = timed(lambda: whole(c))
                ta = timed(lambda: part(c, 0, m))
                tb = timed(lambda: part(c, m, T))
                pw, pa, pb = phases(c, 0, T), phases(c, 0, m), phases(c, m, T)
                saved = tw - max(ta, tb)
                say(f"{T} rows at {C} keys: whole {tw:.3f} ms; A [0, {m}) {ta:.3f}; B [{m}, {T}) {tb:.3f}; "
                    f"a station saves {saved:.3f} ms a layer ({100 * saved / tw:.1f}%)")
                say(f"{T} rows at {C} keys: phases (ms) whole " + ", ".join(f"{k} {v:.3f}" for k, v in pw.items()) +
                    "; A " + ", ".join(f"{k} {v:.3f}" for k, v in pa.items()) +
                    "; B " + ", ".join(f"{k} {v:.3f}" for k, v in pb.items()))
                summary.append(("time", T, C, tw, ta, tb, pa["index"], pb["index"], pw["index"]))
            del c
            torch.cuda.empty_cache()
        except Exception as ex:  # noqa: BLE001
            traceback.print_exc()
            check(f"{T} rows at {C} keys: ran", False, f"({type(ex).__name__}: {ex})")
            torch.cuda.empty_cache()

# ----------------------------------------------------------------------------------------- the kill rule and verdict
tt = [s for s in summary if s[0] == "time"]
k30 = [s for s in tt if s[1] == 8192 and s[2] <= 40000]
if k30:
    _, T, C, tw, ta, tb, _, _, _ = k30[0]
    saved = tw - max(ta, tb)
    print(f"KILL RULE (a design review 3.5, U2: under 1.5 ms saved a layer at ~30K, 8,192-row pieces): {saved:.2f} ms at {C} keys "
          f"-> {'PASS' if saved >= 1.5 else 'KILLED: the sparse layers by rows do not pay'}", flush=True)
for _, T, C, tw, ta, tb, ia, ib, iw_ in tt:
    if C >= 500000:
        say(f"index part at {C} keys, {T} rows: whole {iw_:.2f} ms, A {ia:.2f} ({100 * ia / max(iw_, 1e-9):.0f}%), "
            f"B {ib:.2f} ({100 * ib / max(iw_, 1e-9):.0f}%) (prediction: 45-55% each)")
_ctx.__exit__(None, None, None)
print(f"ROWS DSA: {'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails[:6])} ({time.time() - t_start:.0f} s)",
      flush=True)
os._exit(1 if fails else 0)
