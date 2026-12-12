"""K31_DSA_CHAIN (k31_engine/dsachain.py, docs/dsa-chain.md) on one GB300, at Kimi K3.1's shapes (5 rows, 96 heads;
SHAPES="5x5 8x4 20x5": other calls, rows x rows per request, for the sections heads, nic and speed): the DSA layers' decode
attention as the engine runs it today (dsa_fused._fused_forward) and as two branches, on stand-in
layers with the engine's own kernels (the int8 GEMVs, CUTLASS's FP8 gate, DeepGEMM's wq, vLLM's norms, upstream's
decode indexer, FlashInfer's sparse attention) and random weights. No model, no server.
   engine/tests/run_unit.sh dsachain test_dsa_chain.py [SECTIONS="q r same graph speed trace"] [ARMS="a;b"]   (~5 minutes;
       ~6 GB of HBM; engine/band built)
Sections:
  q      parts Q and X against the kernels they replace: the query, the index query, the caches' new rows
  r      part R against FlashInfer's reduction and MlaValue, at 64 to 20,000 tokens
  heads  the decode by heads (K31_DSA_CHAIN_HEADS), both stations in this process: their rows against the whole chain's,
         o_proj's output the same bits on both
  sel    part S's top-k against vLLM's, on the scorer's logits and on made-up ones (ties, zeros, negative values)
  wide   part W's GEMV against dense_i8's, and its time
  nic    the same through the NIC and the lockstep's message (duo/ut_dsah.sh: needs the network, the InfiniBand devices,
         build/duo at /duo, duo/ at /duo-src and ADDR): every layer sent on both stations, then every o_proj
  same   one step at contexts of 700, 1,500, 6,000 and 20,000 tokens, every arm against today's path: the output (bit
         for bit for the arm without fused kernels), the top-k rows, the new rows of the MLA and index caches; and two
         runs of every arm, bit for bit (what the two stations need)
  graph  every arm captured in a CUDA graph and replayed on other inputs: bit for bit the eager run's
  speed  graphs of 24 attentions (x -> ... -> o_proj's output) over 6 layers' own weights: us per attention, at
         contexts of 1,500, 20,000 and 100,000 tokens (CTXS)
  trace  the same graphs under the profiler: each kernel's start and end (contexts: TCTX)
Output: PASS / FAIL lines, "DSACHAIN ..." lines with the numbers, and "DSA CHAIN: ALL PASS" or "FAILED: ..."."""
import os
import statistics
import sys
import time
import traceback
import types

if "nic" in os.environ.get("SECTIONS", ""):
    os.environ.update({k: "1" for k in ("K31_LS_KDA_HEADS", "K31_KDA_CORE", "K31_MXFP4_PAD")})
    os.environ.update({k: "0" for k in ("K31_LS_UPST", "K31_LS_LEAN", "K31_LS_SHARED_HALF")})
    sys.path.insert(0, "/duo-src")
for _k, _v in (("K31_PDL", "1"), ("K31_I8_PDL", "1"), ("K31_DSA_WKV_EARLY", "1"), ("K31_DSA_UPSTREAM", "1"),
               ("K31_DSA_CHAIN", "1"), ("K31_DSA_CHAIN_PARTS", "UVKQX")):
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

import vllm._C_stable_libtorch  # noqa: E402,F401  (torch.ops._C)
from vllm import _custom_ops as ops  # noqa: E402
import vllm.forward_context as vfc  # noqa: E402
from vllm.model_executor.layers.quantization.utils import fp8_utils  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as up  # noqa: E402
from vllm.utils import deep_gemm as dgw  # noqa: E402
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fis  # noqa: E402
from vllm.v1.attention.backends.mla import index_group as ixg  # noqa: E402

from k31_engine import dsa_fused as F  # noqa: E402
from k31_engine import dsachain as C  # noqa: E402
from k31_engine import w8i  # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
bf16, FP8 = torch.bfloat16, torch.float8_e4m3fn
T = Q = 5
SHAPES = [tuple(int(v) for v in x.split("x")) for x in (os.environ.get("SHAPES") or "5x5").split()]
MAXR = max(t for t, _ in SHAPES)
HID, QR, KVR, PE, NH, QK = 7168, 1536, 512, 64, 96, 192
NL, PAGE, BLOCKS, USED = 6, 16384, 40, (37, 12, 5, 30, 21, 8, 2, 33)
TOPK, MAXLEN = 2048, 262144
SECTIONS = (os.environ.get("SECTIONS") or "q r same graph speed trace").split()
CALLS = 24
CTXS = tuple(int(v) for v in (os.environ.get("CTXS") or "1500 20000 100000").split())
TCTX = tuple(int(v) for v in (os.environ.get("TCTX") or "1500 100000").split())
fails = []
gen = torch.Generator(device=dev).manual_seed(1211)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def say(msg):
    print(f"DSACHAIN {msg}", flush=True)


def randn(*s):
    return torch.randn(*s, device=dev, generator=gen)


# ---------------------------------------------------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------------------------------------------------

class Lin:
    """A linear: __call__(x) -> (y, None); _k31_orig_fwd is the bare one (as hook.py's gate fork leaves it)."""

    def __init__(self, fn):
        self._k31_orig_fwd = lambda x: (fn(x), None)
        self.forward = self._k31_orig_fwd

    def __call__(self, x):
        return self.forward(x)


def int8(n, k):
    return w8i.I8W((randn(n, k) * k ** -0.5).to(bf16))


def fp8_cutlass(n, k):
    """fp6.py's fp8c (the output gate): (the call, its _k31_c8)."""
    wb = (randn(n, k) * k ** -0.5).view(n // 128, 128, k // 128, 128)
    sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(FP8).view(n, k).contiguous()
    sw = sw.contiguous()

    def fn(x):
        xq, sx = fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
        return ops.cutlass_scaled_mm(xq, wq.t(), sx, sw.t(), bf16)
    return fn, (wq, sw, n)


def fp8_deepgemm(w):
    """vLLM's online FP8 block linear (wq): packed UE8M0 activation scales, DeepGEMM's FP8 GEMM."""
    q, s = dgw.per_block_cast_to_fp8(w, block_size=[128, 128], use_ue8m0=False)
    q, s = fp8_utils.deepgemm_post_process_fp8_weight_block(wq=q, ws=s, quant_block_shape=(128, 128), use_e8m0=True)

    def fn(x):
        xq, sx = fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
        y = torch.empty((x.shape[0], w.shape[0]), dtype=bf16, device=dev)
        dgw.fp8_gemm_nt((xq, sx), (q, s), y, is_deep_gemm_e8m0_used=True)
        return y
    return fn


class Norm:
    def __init__(self, n):
        self.weight = torch.nn.Parameter((1 + 0.1 * randn(n)).to(bf16), requires_grad=False)
        self.variance_epsilon = 1e-5

    def __call__(self, x):
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        torch.ops._C.rms_norm(y, x, self.weight, self.variance_epsilon)
        return y


SIDE = torch.cuda.Stream(device=dev)


class Gate(Lin):
    """g_proj: forked by q_b (hook.py's K31_GATE_SIDE=2) in today's path, joined where the wrapper asks for it."""

    def __init__(self, fn):
        super().__init__(fn)
        self.pre = None

    def __call__(self, x):
        if self.pre is not None:
            (g, e), self.pre = self.pre, None
            torch.cuda.current_stream().wait_event(e)
            return g, None
        return self._k31_orig_fwd(x)


class QB(Lin):
    def __init__(self, fn, gate):
        super().__init__(fn)
        self.gate, self.x0 = gate, None

    def __call__(self, x):
        y = self._k31_orig_fwd(x)
        SIDE.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(SIDE):
            g = self.gate._k31_orig_fwd(self.x0)[0]
            e = torch.cuda.Event()
            e.record(SIDE)
        self.gate.pre = (g, e)
        return y


POOL = torch.zeros(BLOCKS * NL * PAGE * 708, dtype=torch.uint8, device=dev)     # [block][layer][token][576 | 132]
ROWB = NL * PAGE * 708
TOPKBUF = torch.full((max(32, MAXR), TOPK), -1, dtype=torch.int32, device=dev)
fis._reserve_kv_counters(dev, 32, 128)
CTXMAX = 8 * 16384


class MLA:
    """The MLAAttention stand-in: dsa_fused's forward_impl on FlashInfer's own impl class."""

    def __init__(self, i):
        self.layer_name = f"l{i}.attn"
        self.num_heads, self.qk_nope_head_dim, self.qk_rope_head_dim = NH, 128, 64
        self.kv_lora_rank, self.v_head_dim = KVR, 128
        self.use_shardq = False
        self._q_scale_float = self._k_scale_float = 1.0
        self._k31_kv_skip = None
        kvb = (randn(KVR, NH, 256) * KVR ** -0.5).to(bf16)     # kv_b_proj's weight [512][head][256], as vLLM views it
        uk, uv = kvb.split([128, 128], dim=-1)                 # (read out of the FP8 linear: split_kv_b_proj)
        self.W_UK_T = torch.nn.Parameter(uk.permute(1, 2, 0), requires_grad=False)
        self.W_UV = torch.nn.Parameter(uv.transpose(0, 1), requires_grad=False)
        self.kv_cache = POOL[i * PAGE * 576:].as_strided((BLOCKS, PAGE, 576), (ROWB, 576, 1))
        impl = object.__new__(fis.FlashInferMLASparseImpl)
        impl.__dict__.update(use_prims_ts=False, _workspace_buffer=None, bmm1_scale=None, bmm2_scale=None,
                             scale=192 ** -0.5, kv_cache_dtype="fp8", need_to_return_lse_for_decode=False,
                             is_nope_mla=False, qk_nope_head_dim=128, kv_lora_rank=KVR, qk_rope_head_dim=64,
                             num_heads=NH, _indexer=None, _topk_indices_buffer=TOPKBUF, dcp_world_size=1)
        impl.index_group, impl.index_group_index = ixg.SparseMLAIndexGroupBuilder(TOPKBUF, 32).register_layer(True)
        self.impl = impl

    def _v_up_proj(self, x, out):
        x = x.view(-1, NH, KVR).transpose(0, 1)
        torch.bmm(x, self.W_UV, out=out.view(-1, NH, 128).transpose(0, 1))

    def __call__(self, q, kv_c_normed, k_pe, output_shape=None):
        out = torch.empty(output_shape, dtype=q.dtype, device=q.device)
        F._forward_impl(self, q, kv_c_normed, k_pe, self.kv_cache, FC.attn_metadata[self.layer_name], out)
        return out


class Wrapper:
    """MultiHeadLatentAttentionWrapper's stand-in for one DSA layer."""

    def __init__(self, i):
        self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim = QR, KVR, PE
        self.num_heads, self.qk_head_dim, self.v_head_dim = NH, QK, 128
        qkv = int8(QR + KVR + PE, HID)
        self.fused_qkv_a_proj = Lin(qkv)
        self.fused_qkv_a_proj._k31_i8 = (qkv, QR + KVR + PE)
        self.q_a_layernorm, self.kv_a_layernorm = Norm(QR), Norm(KVR)
        g, c8 = fp8_cutlass(NH * 128, HID)
        self.g_proj = Gate(g)
        self.g_proj._k31_c8 = c8
        qb = int8(NH * QK, QR)
        self.q_b_proj = QB(qb, self.g_proj)
        self.q_b_proj._k31_i8 = (qb, NH * QK)
        o = int8(HID, NH * 128)
        self.o_proj = Lin(o)
        self.o_proj._k31_i8 = (o, HID)
        self._k31_idx = i
        wq = (randn(4096, QR) * QR ** -0.5).to(bf16)
        wkv = (randn(160, HID) * HID ** -0.5).to(bf16)
        ix = types.SimpleNamespace(
            wq_index=Lin(fp8_deepgemm(wq)), wkv_index=Lin(lambda x: torch.nn.functional.linear(x, wkv)),
            k_index_norm=types.SimpleNamespace(weight=torch.nn.Parameter(1 + 0.1 * randn(128), requires_grad=False),
                                               bias=torch.nn.Parameter(0.1 * randn(128), requires_grad=False), eps=1e-5),
            index_softmax_scale=128 ** -0.5, indexer_weight_scale=32 ** -0.5, padded_index_num_heads=32,
            index_num_heads=32, index_head_dim=128, topk_tokens=TOPK, max_model_len=MAXLEN, dcp_world_size=1,
            topk_indices_buffer=TOPKBUF)
        ix.wq_index._k31_bf16 = wq
        ix.wkv_index.weight = wkv
        cache = torch.zeros((CTXMAX // 64 + 1, 64, 132), dtype=torch.uint8, device=dev)
        ix.k_cache = types.SimpleNamespace(kv_cache=cache, prefix=f"l{i}.index")
        self.indexer, self.mla_attn = ix, MLA(i)


def fill(w):
    """Random cache contents: FP8 values of about unit size; the index keys' scales 1."""
    kv = w.mla_attn.kv_cache
    for b in USED:
        kv[b] = (randn(PAGE, 576) * 0.8).to(FP8).view(torch.uint8)
    ic = w.indexer.k_cache.kv_cache
    n = ic.shape[0]
    words = ic.view(torch.int32).view(n, 64 * 33)
    words[:, :64 * 32] = (randn(n, 64, 128) * 2).to(FP8).view(torch.uint8).view(n, 8192).view(torch.int32)
    words[:, 64 * 32:] = 0x7F7F7F7F


FC = types.SimpleNamespace(attn_metadata={}, slot_mapping={})
vfc.get_forward_context = lambda: FC
ixg.in_piecewise_cudagraph = lambda: False
META = {}


def context(ctx):
    """The metadata of T / Q requests whose last row sees ctx tokens (request r: 7 r fewer): a request's rows are its last Q
    tokens. The requests have their own pages in both caches (up to CTXMAX / requests tokens; beyond, they share them)."""
    if (ctx, T, Q) not in META:
        n, npage = T // Q, CTXMAX // 64
        perm = torch.randperm(npage, generator=gen, device=dev).to(torch.int32)
        seq, itab, islot, btab, mslot = [], [], [], [], []
        for r in range(n):
            end = ctx - 7 * r
            pages = perm.roll(-r * (npage // n))
            blocks = torch.tensor(list(USED), dtype=torch.int32, device=dev).roll(-r * (len(USED) // n))
            pos = torch.arange(end - Q, end, device=dev)
            seq.append(torch.arange(end - Q + 1, end + 1, dtype=torch.int32, device=dev))
            itab.append(pages.view(1, npage).expand(Q, npage))
            islot.append(pages[pos // 64].long() * 64 + pos % 64)
            btab.append(blocks)
            mslot.append(blocks[pos // PAGE].long() * PAGE + pos % PAGE)
        dm = types.SimpleNamespace(seq_lens=torch.cat(seq).view(T, 1), block_table=torch.cat(itab).contiguous(),
                                   decode_is_uniform=True)
        im = types.SimpleNamespace(num_prefills=0, num_decodes=n, num_decode_tokens=T, decode=dm, slot_mapping=torch.cat(islot))
        mm = types.SimpleNamespace(num_prefills=0, num_decodes=n, num_decode_tokens=T, num_actual_tokens=T,
                                   block_size=PAGE, block_table=torch.stack(btab), shardq=None,
                                   req_id_per_token=torch.arange(n, dtype=torch.int32, device=dev).repeat_interleave(Q))
        META[ctx, T, Q] = (im, mm, torch.cat(mslot))
    return META[ctx, T, Q]


def shape(t, q):
    """The calls from here on: t rows, q of each request."""
    global T, Q, X
    T, Q = t, q
    X = (0.5 * randn(T, HID)).to(bf16)


t0 = time.time()
WS = [Wrapper(i) for i in range(NL)]
for _w in WS:
    fill(_w)
F.install_hooks()
F._STATE["mx"], F._STATE["lut"] = True, F.sigmoid_table(dev)
F._UP["shapes"], F._UP["qs"] = frozenset(SHAPES), tuple(sorted({q for _, q in SHAPES}, reverse=True))
F.WKV_EARLY = True
for _w in WS:
    _w._k31_up = up.FusedIndexer(_w.indexer, set(SHAPES), dev, MAXR, hold=set(SHAPES), page=64)
    _w._k31_up.write_ids(TOPKBUF)
C.prepare(WS, sorted(SHAPES), dev, F._STATE["lut"], say)
check("every layer has a chain, its W_UK and W_UV laid out for the kernels from kv_b_proj's [512][head][256]",
      all(getattr(_w, "_k31_chain", None) is not None for _w in WS) and
      WS[0].mla_attn.W_UK_T.stride() == (256 * KVR, KVR, 1) and WS[0].mla_attn.W_UV.stride() == (256 * KVR, 1, KVR),
      C._shape(WS[0].mla_attn.W_UK_T))
shape(*SHAPES[0])
say(f"built in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB")


def use(ctx):
    """Every layer's metadata at this context."""
    im, mm, mslot = context(ctx)
    for i, w in enumerate(WS):
        FC.attn_metadata[w.indexer.k_cache.prefix] = im
        FC.attn_metadata[w.mla_attn.layer_name] = mm
        FC.slot_mapping[w.mla_attn.layer_name] = mslot
    return im, mm, mslot


def today(w, x, ctx):
    im, mm, mslot = context(ctx)
    w.q_b_proj.x0 = x
    return F._fused_forward(w, None, x, (FC, im, mslot))


SCORERS = {}


def scorer(c, n):
    """The chain's scorer and top-k with the scorer on n processors (K31_DSA_SCORE_SMS)."""
    if (c, n) not in SCORERS:
        had, C.SCORE_SMS = C.SCORE_SMS, n
        try:
            SCORERS[c, n] = c.indexer_for(sorted(SHAPES), MAXR, dev)
        finally:
            C.SCORE_SMS = had
    return SCORERS[c, n]


def chain(parts, gate, sms=0, score=0):
    """parts / gate / sms / score as K31_DSA_CHAIN_PARTS / _GATE / K31_DSA_ATTN_SMS / K31_DSA_SCORE_SMS."""
    def go(w, x, ctx):
        im, mm, mslot = context(ctx)
        C.PARTS, C.GATE, C.ATTN_SMS = parts, gate, sms
        got = C.plan(w, FC, im, mslot, T)
        assert got is not None, "the chain refuses the call"
        c = got[0]
        had, c.f = c.f, scorer(c, score) if score else c.f
        try:
            return C.run(w, x, im, mslot, *got)
        finally:
            c.f = had
    return go


class Peer:
    """The lockstep's by-heads exchange with both stations in one process (kdaheads.py's interface): a station's rows
    stay in a buffer of its own, which the other reads without waiting."""
    BUF = {}

    def __init__(self, me):
        self.me = me

    def _at(self, e, idx):
        if (e, idx) not in Peer.BUF:
            Peer.BUF[e, idx] = torch.zeros(6 * (MAXR * 1024 + 32), dtype=torch.float16, device=dev)
        return Peer.BUF[e, idx].data_ptr()

    def kda_rows(self, idx):
        return self._at(self.me, idx)

    def kda_send(self, idx, rows):
        return dict(out_g=rows * 1024 + 32, f16=1)

    def kda_recv(self, idx, rows):
        return self._at(1 - self.me, idx), dict(xg=rows * 1024 + 32, f16=1)

    @staticmethod
    def rows(e, idx, rows):
        """Station e's rows [rows, 6144] as they lie in its buffer: 8 heads a group."""
        b = Peer.BUF[e, idx][:6 * (rows * 1024 + 32)].view(6, rows * 1024 + 32)[:, :rows * 1024]
        return b.view(6, rows, 1024).transpose(0, 1).reshape(rows, 6144)


PEERS = [Peer(0), Peer(1)]


def heads(me, gate="qb", sms=56, score=56, parts="QXKR"):
    """Station me's half of the chain (the other's rows as its last run left them)."""
    whole = chain(parts, gate, sms, score)

    def go(w, x, ctx):
        from k31_engine import kdaheads
        kdaheads._S["said"] = True
        C.BY_HEADS, C._S["peer"] = True, PEERS[me]
        try:
            return whole(w, x, ctx)
        finally:
            C.BY_HEADS, C._S["peer"] = False, None
    return go


ARMS = {"today": today, "UV": chain("UV", "qb"), "UV 56 s56": chain("UV", "qb", sms=56, score=56),
        "VQXK": chain("VQXK", "qb"), "VQXK 56": chain("VQXK", "qb", sms=56),
        "VQXK 56 s56": chain("VQXK", "qb", sms=56, score=56), "VQXK 56 s48": chain("VQXK", "qb", sms=56, score=48),
        "QXKR 56 s56": chain("QXKR", "qb", sms=56, score=56), "QXKR 56 s48": chain("QXKR", "qb", sms=56, score=48),
        "Q heads": heads(0), "Q heads, all scorers": heads(0, score=0), "Q heads, g behind qkv": heads(0, "qkv"),
        "Q heads, g at x": heads(0, "x"), "Q heads, g at x, all scorers": heads(0, "x", score=0)}


def placed(whole, prio_q=0, prio_x=0, smem_q=0):
    """The chain with launch priorities for the query's and the index's kernels (dsaq_set)."""
    from k31_engine import dsaq

    def go(w, x, ctx):
        dsaq.lib().dsaq_set(prio_q, prio_x, smem_q)
        try:
            return whole(w, x, ctx)
        finally:
            dsaq.lib().dsaq_set(0, 0, 0)
    return go


def g_int8(whole):
    """The chain with g_proj in int8 (K31_DENSE_FMT g_proj:w8i)."""
    def go(w, x, ctx):
        c = w._k31_chain
        had, c.g8 = c.g8, w._g8
        try:
            return whole(w, x, ctx)
        finally:
            c.g8 = had
    return go


ARMS.update({"Q heads, g int8": g_int8(heads(0)), "Q heads, g int8, g behind qkv": g_int8(heads(0, "qkv")),
             "Q heads, g int8, g at x": g_int8(heads(0, "x")),
             "Q heads, query first, g int8, g behind qkv": placed(g_int8(heads(0, "qkv")), -1),
             "Q heads, query first": placed(heads(0), -1), "Q heads, query first, spread": placed(heads(0), -1, 0, 116 << 10),
             "Q heads, spread": placed(heads(0), 0, 0, 116 << 10),
             "Q heads, query first, g behind qkv": placed(heads(0, "qkv"), -1)})


def valued(whole, form=1, trig=1):
    """The chain with the value kernel in one block per head, o_proj launched when it starts (K31_DSA_VALUE_FORM, _TRIG)."""
    from k31_engine import dsar

    def go(w, x, ctx):
        had = dsar.FORM, dsar.TRIG
        dsar.FORM, dsar.TRIG = form, trig
        try:
            return whole(w, x, ctx)
        finally:
            dsar.FORM, dsar.TRIG = had
    return go


ARMS.update({"W heads": g_int8(heads(0, "qkv", parts="QXKRW")), "W heads, g behind q": g_int8(heads(0, "qb", parts="QXKRW")),
             "W heads, g at x": g_int8(heads(0, "x", parts="QXKRW"))})


def early(whole, trig=1):
    """Part W with qkv_a's rows in the small ring, the next kernels launched once its launch wait is over."""
    def go(w, x, ctx):
        c = w._k31_chain
        had, c.wa, C.WIDE_TRIG = (c.wa, C.WIDE_TRIG), w._wa3, trig
        try:
            return whole(w, x, ctx)
        finally:
            c.wa, C.WIDE_TRIG = had
    return go


ARMS.update({"S heads": heads(0, parts="QXKRS"), "WS heads, v1": valued(g_int8(heads(0, "qkv", parts="QXKRWS")))})
ARMS.update({"W heads, small": early(ARMS["W heads"], 0), "W heads, early": early(ARMS["W heads"]),
             "W heads, v1, early": early(valued(ARMS["W heads"]))})
ARMS.update({"Y heads, v1": valued(heads(0, parts="QXKRY")), "YS heads, v1": valued(heads(0, parts="QXKRYS")),
             "S heads, v1": valued(heads(0, parts="QXKRS")), "Q heads, v1, g behind qkv": valued(heads(0, "qkv")),
             "YS heads, v1, g behind qkv": valued(heads(0, "qkv", parts="QXKRYS"))})
ARMS.update({"Q heads, v1": valued(ARMS["Q heads"]), "Q heads, v1, no trigger": valued(ARMS["Q heads"], 1, 0),
             "W heads, v1": valued(ARMS["W heads"]), "W heads, v1, g behind q": valued(ARMS["W heads, g behind q"])})
def forked(whole):
    """The chain with a call's launches of 8 rows side by side (K31_DSA_FORK)."""
    from k31_engine import dsaq

    def go(w, x, ctx):
        had, dsaq.FORK = dsaq.FORK, True
        try:
            return whole(w, x, ctx)
        finally:
            dsaq.FORK = had
    return go


ARMS["Q heads, forked"] = forked(heads(0))
if os.environ.get("ARMS"):
    ARMS = {n: ARMS[n] for n in os.environ["ARMS"].split(";")}
if any(n.startswith("Y") for n in ARMS):                  # (made outside any capture)
    for _w in WS:
        _w._k31_chain.build_wide()
if any("g int8" in n or n.startswith("W ") for n in ARMS) or "wide" in SECTIONS:
    for _w in WS:
        _w._g8 = int8(NH * 128, HID)
        _w._k31_chain.g8 = _w._g8
        _w._k31_chain.gate_rows(0, 48), _w._k31_chain.gate_rows(48, 48)
        _w._k31_chain.build_wide(((0, 48), (48, 48)))
        _w._wa3 = C.i8one.One(_w._k31_chain.qkvk, C.i8one.ROWS_SMALL)
        _w._k31_chain.g8 = None


def rows_of(w, ctx):
    """The cache rows this context's new tokens write: (MLA [T, 576], index keys [T, 128], index scales [T])."""
    im, mm, mslot = context(ctx)
    kv = w.mla_attn.kv_cache
    ic = w.indexer.k_cache.kv_cache
    m = torch.stack([kv[int(s) // PAGE, int(s) % PAGE] for s in mslot])
    k, sc = [], []
    for s in im.slot_mapping.tolist():
        page = ic[s // 64].reshape(-1)
        o = s % 64
        k.append(page[o * 128:(o + 1) * 128])
        sc.append(page[8192 + o * 4:8192 + o * 4 + 4])
    return m.clone(), torch.stack(k).clone(), torch.stack(sc).clone()


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def section_same():
    for ctx in (700, 1500, 6000, 20000):
        use(ctx)
        w = WS[1]
        x = (0.5 * randn(T, HID)).to(bf16)
        ref = today(w, x, ctx).clone()
        torch.cuda.synchronize()
        ids = TOPKBUF[:T].clone()
        rm, rk, rs = rows_of(w, ctx)
        n = min(ctx - T + 1, TOPK)
        for name, fn in ARMS.items():
            if name == "today":
                y = fn(w, x, ctx)
                torch.cuda.synchronize()
                check(f"{ctx} tokens, today twice", torch.equal(y, ref))
                continue
            y = fn(w, x, ctx).clone()
            torch.cuda.synchronize()
            got = w._k31_chain.f.out[:T].clone()
            cnt = w._k31_chain.f.valid[:T].clone()
            m, k, s = rows_of(w, ctx)
            y2 = fn(w, x, ctx)
            torch.cuda.synchronize()
            check(f"{ctx} tokens, {name}: the same bits twice", torch.equal(y, y2))
            im, mm, mslot = context(ctx)
            phys = torch.where(ids >= 0, mm.block_table[0][(ids.clamp_min(0) // PAGE).long()] *
                               w._k31_chain.block_rows + ids % PAGE, ids)
            same_rows = int((got != phys).sum())
            frac = float((got != phys).any(1).sum())
            plain = name == "two branches"
            own = bool(set("XK") & set(name.split()[0]))          # (another wq or wkv: another top-k)
            check(f"{ctx} tokens, {name}: the top-k's cache rows", same_rows == 0 or own,
                  f"{same_rows} of {T * n} differ ({frac:.0f} rows), counts {cnt.tolist()}")
            bad_m = float((m != rm).float().mean())
            bad_k = float((k != rk).float().mean())
            check(f"{ctx} tokens, {name}: the caches' new rows", (bad_m == 0 and bad_k == 0) if plain else
                  (bad_m < 0.02 and bad_k < 0.02 and torch.equal(s, rs)),
                  f"MLA bytes differing {100 * bad_m:.3f}%, index key bytes {100 * bad_k:.3f}%")
            r = rel(y, ref)
            check(f"{ctx} tokens, {name}: the output", torch.equal(y, ref) if plain else r < 0.05 or (own and ctx > TOPK),
                  f"relative difference {r:.1e}" + (" (bit-equal)" if torch.equal(y, ref) else ""))


def section_q():
    """Parts Q and X alone against the kernels they replace: the query's bytes, the index query's, the caches' rows."""
    from k31_engine import dsaq
    for ctx in (1500, 6000):
        use(ctx)
        im, mm, mslot = context(ctx)
        w = WS[3]
        c = w._k31_chain
        for trial in range(3):
            x = (0.5 * randn(T, HID)).to(bf16)
            p = w.fused_qkv_a_proj(x)[0]
            qc = w.q_a_layernorm(p[:, :QR])
            qrows = w.q_b_proj._k31_orig_fwd(qc)[0]
            C.PARTS = "UV"
            q_ref = C.absorb(c, p, qrows, mslot).clone()
            torch.cuda.synchronize()
            m_ref = rows_of(w, ctx)[0]
            for s_ in mslot.tolist():                              # (stale rows must not pass for new ones)
                w.mla_attn.kv_cache[s_ // PAGE, s_ % PAGE] = 0
            C._S["query"][:, :96] = 0
            t1 = time.time()
            q = C.query(c, p, mslot).clone()
            torch.cuda.synchronize()
            took = time.time() - t1
            m = rows_of(w, ctx)[0]
            a, b = q.view(torch.uint8), q_ref.view(torch.uint8)
            bad = float((a[:, :96] != b[:, :96]).float().mean())
            check(f"Q against norm + q_b + MlaAbsorb ({ctx} tokens, {trial})", bad < 0.01 and
                  rel(q[:, :96].float(), q_ref[:, :96].float()) < 1e-2 and int(a[:, 96:].max()) == 0 and took < 2,
                  f"{100 * bad:.4f}% of the query's bytes differ (latent "
                  f"{100 * float((a[:, :96, :512] != b[:, :96, :512]).float().mean()):.4f}%, position "
                  f"{100 * float((a[:, :96, 512:] != b[:, :96, 512:]).float().mean()):.4f}%), relative "
                  f"{rel(q[:, :96].float(), q_ref[:, :96].float()):.1e}; {took:.2f} s")
            check(f"Q: the MLA cache's new rows ({ctx} tokens, {trial})", float((m != m_ref).float().mean()) < 0.01,
                  f"{100 * float((m != m_ref).float().mean()):.4f}% of the bytes differ")
            wkv = w.indexer.wkv_index(x)[0]
            iq = c.wq8(qc).view(T, 32, 128)
            norm = w.indexer.k_index_norm
            q8r, hwr = F.prologue(wkv[:, :128], norm.weight, norm.bias, norm.eps, im.slot_mapping,
                                  w.indexer.k_cache.kv_cache, TOPKBUF, iq, wkv[:, 128:], 2.0 ** -6, 32, True)
            torch.cuda.synchronize()
            _, kr, sr = rows_of(w, ctx)
            q8, hw = dsaq.index(c.wq8, p, wkv, w.q_a_layernorm.weight, c.nw, c.nb, c.ik8, im.slot_mapping, c.eps_q,
                                c.eps_k)
            torch.cuda.synchronize()
            _, k, s2 = rows_of(w, ctx)
            bq = float((q8.view(torch.uint8) != q8r.view(torch.uint8)).float().mean())
            check(f"X against norm + int8 wq + prologue ({ctx} tokens, {trial})", bq < 0.01 and
                  rel(hw, hwr) < 1e-2, f"{100 * bq:.4f}% of the index query's bytes differ, head weights relative "
                  f"{rel(hw, hwr):.1e}")
            check(f"X: the index keys ({ctx} tokens, {trial})", float((k != kr).float().mean()) < 0.01 and
                  torch.equal(s2, sr), f"{100 * float((k != kr).float().mean()):.4f}% of the bytes differ")


def section_r():
    """Part R against FlashInfer's reduction, MlaValue (the output of the whole attention)."""
    for ctx in (64, 300, 700, 1500, 20000):
        use(ctx)
        for sms in (0,):                                      # (told of 56 processors, FlashInfer takes another kernel)
            w = WS[4]
            x = (0.5 * randn(T, HID)).to(bf16)
            ref = chain("UV", "qb", sms=sms)(w, x, ctx).clone()
            torch.cuda.synchronize()
            a = chain("UR", "qb", sms=sms)(w, x, ctx).clone()
            torch.cuda.synchronize()
            b = chain("UR", "qb", sms=sms)(w, x, ctx).clone()
            torch.cuda.synchronize()
            check(f"R against FlashInfer's reduction + MlaValue ({ctx} tokens, {sms or 'all'} processors)",
                  rel(a, ref) < 1e-2 and torch.equal(a, b), f"{w._k31_chain.node(T)}; relative difference of o_proj's "
                  f"output {rel(a, ref):.1e}; the same bits twice {torch.equal(a, b)}")


def section_sel():
    """Part S's top-k (csrc/dsas.cu) against vLLM's: the rows and counts, value for value."""
    from k31_engine import dsas
    host = C._common()
    w = WS[2]
    c, f = w._k31_chain, w._k31_chain.f
    P = torch.arange(64, dtype=torch.int32, device=dev)

    def both(ends, table, t, q, what):
        """vLLM's select and part S's on what lies in f.logits and f.tops."""
        _, sel = f.kernels[t, q]
        out, valid = f.out[:t], f.valid[:t]
        got = []
        for mine in (False, True, True):
            out.fill_(-7)
            valid.fill_(-7)
            if mine:
                dsas.select(f.logits, f.tops, ends, table, c.block_rows, c.page, q, out, valid)
            else:
                sel(host.to_cute(f.logits), host.to_cute(f.tops), host.to_cute(ends, 4), *f._table(table)[:2],
                    up.Int32(c.block_rows), host.to_cute(out, 4), host.to_cute(valid, 4), host.to_cute(f._ids(out, t), 4),
                    host.stream(dev))
            torch.cuda.synchronize()
            got.append((out.clone(), valid.clone()))
        ok = all(torch.equal(got[0][k], got[i][k]) for k in (0, 1) for i in (1, 2))
        bad = int((got[0][0] != got[1][0]).sum())
        check(f"S, {what}", ok, f"{bad} of {out.numel()} rows differ; counts {got[1][1].tolist()}")

    def tops_of(n):
        """f.tops of the first n logits (n a multiple of 8): each 8 logits' largest order key."""
        b = f.logits[:n].to(torch.int32) & 0xFFFF
        k = torch.where(b >= 0x8000, b ^ 0xFFFF, b ^ 0x8000).view(-1, 8).amax(1)
        f.tops[:n // 8] = torch.where(k >= 0x8000, k - 0x10000, k).to(torch.int16)
    for t, q in SHAPES:
        n = t // q
        table = torch.stack([P.roll(7 * r) % 40 for r in range(n)]).contiguous()
        for length in (1500, 2048, 2049, 2300, 5000, 16384, 32767, 32768, 40000, 100001):
            if t > 5 and length > 33000:
                continue
            ends = torch.tensor([length - 7 * (r // q) - (q - 1 - r % q) for r in range(t)], dtype=torch.int32, device=dev)
            cap = sum(q * 128 * ((int(ends[(r + 1) * q - 1]) + 127) // 128) for r in range(n))
            for what, make in (("random", lambda: randn(cap)), ("a narrow range", lambda: 1 + 0.02 * randn(cap)),
                               ("mostly zeros", lambda: torch.relu(randn(cap) - 2.2)), ("all equal", lambda: torch.ones(cap, device=dev)),
                               ("negative", lambda: -randn(cap).abs()), ("wide", lambda: torch.exp(4 * randn(cap)))):
                if length < 2048 and what != "random":
                    continue
                f.logits[:cap] = make().to(bf16).view(torch.int16)
                pos = 0                                       # (the scorer's maxima leave out a row's keys past its end)
                tops_of(cap)
                for r in range(n):
                    tl = 128 * ((int(ends[(r + 1) * q - 1]) + 127) // 128)
                    for k in range(q):
                        e = int(ends[r * q + k])
                        lo = pos + k * tl + e // 8 * 8
                        if e % 8:
                            b = f.logits[lo:pos + k * tl + e].to(torch.int32) & 0xFFFF
                            v = int(torch.where(b >= 0x8000, b ^ 0xFFFF, b ^ 0x8000).max())
                            f.tops[lo // 8] = v - 0x10000 if v >= 0x8000 else v
                        f.tops[(pos + k * tl + e + 7) // 8:(pos + (k + 1) * tl) // 8] = 0
                    pos += q * tl
                both(ends, table, t, q, f"{t} rows of {n}, {length} keys, {what}")


def section_wide():
    """Part W's GEMV (csrc/i8one.cu) against dense_i8's, and each alone in a line of 24 launches."""
    from k31_engine import i8one
    c = WS[0]._k31_chain
    half = WS[0]._g8.part(0, NH * 64)
    for name, w, form in (("qkv_a's rows", c.qkvk, 0), ("qkv_a's rows, ring of 64 KB", c.qkvk, 3),
                          ("half of g_proj, 4 strips", half, 1), ("half of g_proj, 3 strips", half, 2)):
        o = i8one.One(w, form)
        for t in (1, 3, 5, 8, 10):
            x = (0.5 * randn(t, HID)).to(bf16)
            ref = w(x).clone()
            y, y2 = o(x).clone(), o(x).clone()
            torch.cuda.synchronize()
            check(f"W, {name}, {t} rows", rel(y, ref) < 2e-3 and torch.equal(y, y2),
                  f"{100 * float((y == ref).float().mean()):.3f}% equal dense_i8's, relative {rel(y, ref):.1e}; the same bits twice "
                  f"{torch.equal(y, y2)}")
        x = (0.5 * randn(5, HID)).to(bf16)
        res = []
        for fn in (lambda: w(x), lambda: o(x)):
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(CALLS):
                    fn()
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            res.append(timed(g))
        say(f"wide, {name}, 5 rows, {CALLS} in a line: {res[1]:.2f} us each, dense_i8 {res[0]:.2f}")


def section_heads():
    from k31_engine import dsar
    for t, q in SHAPES:
        shape(t, q)
        if 16 * t > torch.cuda.get_device_properties(dev).multi_processor_count:
            say(f"{t} rows: no whole chain to compare with (FlashInfer takes another kernel for 96 heads of them)")
            continue
        for form in (0, 1):
            dsar.FORM = form
            heads_one(f"{T} rows of {T // Q}, {'one block' if form else 'four blocks'} a head")
    dsar.FORM = 0
    shape(*SHAPES[0])
    ctx = 1500                                              # the two forms against each other: other orders of the same sums
    use(ctx)
    y = []
    for form in (0, 1):
        dsar.FORM = form
        y.append(chain("QXKR", "qb")(WS[5], X, ctx).clone())
    dsar.FORM = 0
    torch.cuda.synchronize()
    check("R in one block per head against four", rel(y[1], y[0]) < 1e-3, f"relative difference {rel(y[1], y[0]):.1e}")


def heads_one(tag):
    for ctx in (300, 1500, 20000):
        use(ctx)
        w = WS[5]
        x = (0.5 * randn(T, HID)).to(bf16)
        o, w.o_proj = w.o_proj, Lin(lambda v: v.clone())
        try:
            rows = chain("QXKR", "qb")(w, x, ctx).clone()               # the whole chain's, before o_proj
        finally:
            w.o_proj = o
        ref = chain("QXKR", "qb")(w, x, ctx).clone()
        for me in (0, 1):
            heads(me)(w, x, ctx)
        torch.cuda.synchronize()
        y = [heads(me)(w, x, ctx).clone() for me in (0, 1)]
        torch.cuda.synchronize()
        for me in (0, 1):
            got, want = Peer.rows(me, 5, T), rows[:, 6144 * me:6144 * (me + 1)].float().half()
            d = float((got != want).float().mean())
            check(f"by heads, {tag}, {ctx} tokens: station {me}'s rows", d < 1e-3, f"{100 * d:.4f}% differ from the whole "
                  f"chain's, relative {rel(got, want):.1e}")
        check(f"by heads, {tag}, {ctx} tokens: o_proj's output", torch.equal(y[0], y[1]) and rel(y[0], ref) < 5e-3,
              f"the same on both stations {torch.equal(y[0], y[1])}; relative to the whole chain's {rel(y[0], ref):.1e}")


def section_nic():
    import threading
    from k31_engine import kdaheads, lockstep
    addr, port = os.environ["ADDR"], int(os.environ.get("PORT", "18895"))
    box = {}

    def make_b():
        try:
            box["B"] = lockstep.LockStep(list(range(1, 93)), dev, role="B", peer=f"{addr}:{port}", split=0.5, wire=0, nch=4,
                                         core=13)
        except Exception as ex:                              # noqa: BLE001
            box["err"] = ex
    th = threading.Thread(target=make_b)
    th.start()
    time.sleep(1.0)
    A = lockstep.LockStep(list(range(1, 93)), dev, role="A", peer=f"{addr}:{port}", split=0.5, wire=0, nch=4, core=12)
    th.join()
    if "err" in box:
        raise box["err"]
    B = box["B"]
    torch.cuda._sleep(1)
    torch.cuda.synchronize()
    kdaheads._S["ls"] = A                                     # (only its station number, for a log line)
    A.start_serving()
    B.start_serving()
    LS, ST = {"A": A, "B": B}, {"A": torch.cuda.Stream(), "B": torch.cuda.Stream()}
    layers = {"A": [], "B": []}
    LAY = WS[:lockstep.KDA_SLOTS]                             # (every send comes first: a slot per layer)
    for w in LAY:                                             # (a layer's o_proj keeps its tensor map per station)
        for who in "AB":
            layers[who].append(types.SimpleNamespace(o_proj=w.o_proj, _k31_idx=w._k31_idx))

    class Send:
        send_only = True

        def __init__(self, ls):
            self.me, self.kda_rows, self.kda_send, self.kda_recv, self.cnt_kda = \
                ls.me, ls.kda_rows, ls.kda_send, ls.kda_recv, ls.cnt_kda

    def sends(who, xs, ctx):
        C.PARTS, C.GATE, C.ATTN_SMS = "QXKR", "qb", 56
        C.BY_HEADS, C._S["peer"] = True, Send(LS[who])
        try:
            for w, x in zip(LAY, xs):
                im, mm, mslot = context(ctx)
                got = C.plan(w, FC, im, mslot, T)
                C.run(w, x, im, mslot, *got)
        finally:
            C.BY_HEADS, C._S["peer"] = False, None

    def receives(who):
        return [kdaheads.receive(LS[who], l, T, dev) for l in layers[who]]

    def both(f_send, f_recv):
        """every layer's send on A, then on B; then every o_proj on both"""
        for X in (A, B):
            X.seq.add_(1)                                     # (a forward begins)
        torch.cuda.synchronize()
        for who in "AB":
            with torch.cuda.stream(ST[who]):
                f_send(who)
            torch.cuda.synchronize()
        time.sleep(0.02)                                      # (the NIC's writes)
        out = {}
        for who in "AB":
            with torch.cuda.stream(ST[who]):
                out[who] = f_recv(who)
        torch.cuda.synchronize()
        return out

    def reference(xs, ctx):
        """one process' by-heads chain without the NIC"""
        for me in (0, 1):
            for w, x in zip(LAY, xs):
                heads(me)(w, x, ctx)
        torch.cuda.synchronize()
        y = [heads(0)(w, x, ctx).clone() for w, x in zip(LAY, xs)]
        torch.cuda.synchronize()
        return y
    status = lambda: (A.status.tolist()[:4], B.status.tolist()[:4])  # noqa: E731
    for t, q in SHAPES:
        shape(t, q)
        for ctx in (1500, 20000):
            use(ctx)
            xs = [(0.5 * randn(T, HID)).to(bf16) for _ in LAY]
            ref = reference(xs, ctx)
            out = both(lambda who: sends(who, xs, ctx), receives)
            check(f"through the NIC, {T} rows of {T // Q}, {ctx} tokens: A == B == by heads in one process",
                  all(torch.equal(a, b) and torch.equal(a, r) for a, b, r in zip(out["A"], out["B"], ref)),
                  f"{sum(torch.equal(a, b) for a, b in zip(out['A'], out['B']))} of {len(LAY)} layers A == B, "
                  f"{sum(torch.equal(a, r) for a, r in zip(out['A'], ref))} == the reference; status {status()}")
    for t, q in SHAPES:
        shape(t, q)
        ctx = 6000
        use(ctx)
        xs = [(0.5 * randn(T, HID)).to(bf16) for _ in LAY]
        reference(xs, ctx)                                    # (every launch prepared before the captures)
        gs, gr, ys = {}, {}, {}
        for who in "AB":
            with torch.cuda.stream(ST[who]):
                gs[who], gr[who] = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(gs[who], stream=ST[who]):
                    sends(who, xs, ctx)
                with torch.cuda.graph(gr[who], stream=ST[who]):
                    ys[who] = receives(who)
        good, how = 0, []
        for _ in range(4):
            for x in xs:
                x.copy_(0.5 * randn(T, HID))
            ref = reference(xs, ctx)
            both(lambda who: gs[who].replay(), lambda who: gr[who].replay())
            good += all(torch.equal(a, b) and torch.equal(a, r) for a, b, r in zip(ys["A"], ys["B"], ref))
            how.append(" ".join(f"{'=' if torch.equal(a, b) else '!'}{[int(not torch.equal(a[i], r[i])) for i in range(T)]}"
                                for a, b, r in zip(ys["A"], ys["B"], ref)))
        check(f"through the NIC from CUDA graphs, {T} rows of {T // Q}: A == B == by heads in one process", good == 4,
              f"{good} of 4 replays" + ("" if good == 4 else f"; by layer, A == B or not and A's rows that differ: {how[0]}"))
    shape(*SHAPES[0])
    check("through the NIC: no timeout, mismatch or lost ring", not any(sum(s) for s in status()), str(status()))


def section_graph():
    ctx = 6000
    use(ctx)
    for name, fn in ARMS.items():
        w = WS[2]
        buf = X.clone()
        fn(w, buf, ctx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn(w, buf, ctx)
        ok = True
        for _ in range(3):
            x = (0.5 * randn(T, HID)).to(bf16)
            buf.copy_(x)
            g.replay()
            torch.cuda.synchronize()
            a = out.clone()
            b = fn(w, x, ctx)
            torch.cuda.synchronize()
            ok &= torch.equal(a, b)
        check(f"graph replays = eager, {name}", ok)


def section_rowsgraph():
    """Calls of more than 8 rows from a CUDA graph against the same launches run directly (a station's half of the chain, no
    NIC), on one layer and on four in a row: o_proj's rows that differ; on one layer also the query and the selected rows."""
    for t, q in SHAPES:
        shape(t, q)
        ctx = 6000
        use(ctx)
        fn = heads(0)
        for lay in (WS[:1], WS[:4]):
            xs = [(0.5 * randn(T, HID)).to(bf16) for _ in lay]

            def direct():
                for me in (1, 0):
                    for w, x in zip(lay, xs):
                        heads(me)(w, x, ctx)
                torch.cuda.synchronize()
                return [fn(w, x, ctx).clone() for w, x in zip(lay, xs)]

            def seen():
                c = scorer(lay[-1]._k31_chain, 56)
                return [C._S["query64"][:T].clone(), c.out[:T].clone(), c.valid[:T].clone()]
            direct()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ys = [fn(w, x, ctx) for w, x in zip(lay, xs)]
            how, good, alike = [], 0, True
            for _ in range(4):
                for x in xs:
                    x.copy_(0.5 * randn(T, HID))
                ref = direct()
                torch.cuda.synchronize()
                a = seen()
                g.replay()
                torch.cuda.synchronize()
                b = seen()
                one = [y.clone() for y in ys]
                g.replay()
                torch.cuda.synchronize()
                alike &= all(torch.equal(y, z) for y, z in zip(ys, one))
                bad = [[r for r in range(T) if not torch.equal(y[r], z[r])] for y, z in zip(one, ref)]
                good += not any(bad)
                far = max(rel(y, z) for y, z in zip(one, ref))
                how.append(f"rows {bad} (relative {far:.1e}); query's rows {[r for r in range(T) if not torch.equal(a[0][r], b[0][r])]}, "
                           f"selected {[r for r in range(T) if not torch.equal(a[1][r], b[1][r])]}, counts "
                           f"{[r for r in range(T) if not torch.equal(a[2][r], b[2][r])]}")
            check(f"from a graph, {T} rows of {T // Q}, {len(lay)} layers", good == 4, f"{good} of 4 replays; a replay twice the "
                  f"same {alike}" + ("" if good == 4 else "; what differs: " + " | ".join(how[:2])))


def capture(fn, ctx):
    use(ctx)

    def body():
        for c in range(CALLS):
            fn(WS[c % NL], X, ctx)
    body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    return g


def timed(g, reps=25):
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / CALLS)
    return statistics.median(ts)


_GR = {}


def graphs(ctx):
    if (ctx, T, Q) not in _GR:
        _GR[ctx, T, Q] = {n: capture(fn, ctx) for n, fn in ARMS.items()}
    return _GR[ctx, T, Q]


def section_speed():
    for t, q in SHAPES:
        shape(t, q)
        say(f"{T} rows of {T // Q} request(s)")
        speed_one()
    shape(*SHAPES[0])


def speed_one():
    for ctx in CTXS:
        gs = graphs(ctx)
        res = {n: [] for n in gs}
        for _ in range(3):
            for n, g in gs.items():
                res[n].append(timed(g))
        base = statistics.median(res["today"]) if "today" in res else 0.0
        for n, t in res.items():
            m = statistics.median(t)
            say(f"{ctx} tokens, {n}: {m:.2f} us per attention ({', '.join(f'{v:.2f}' for v in t)}); {m - base:+.2f}")


def section_trace():
    from torch.profiler import ProfilerActivity, profile
    for ctx in TCTX:
        trace_one(ctx, ProfilerActivity, profile)


def trace_one(ctx, ProfilerActivity, profile):
    say(f"trace at {ctx} tokens")
    for n, g in graphs(ctx).items():
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
        ev = []
        for e in prof.profiler.kineto_results.events():
            if str(e.device_type()).endswith("CUDA") and e.duration_ns() > 0:
                ev.append((e.start_ns() / 1000.0, e.duration_ns() / 1000.0, e.name()))
        ev.sort()
        # an attention ends with its o_proj: every 3rd int8 GEMV (qkv_a, q_b, o_proj; part Q has q_b in its kernel); by
        # heads a kernel of its own
        gemv = [i for i, v in enumerate(ev) if ("k_i8_rows" if "heads" in n else "dense_i8") in v[2]]
        per = 1 if "heads" in n else 2 if "Q" in n.split()[0] else 3
        ends = [ev[gemv[j]][0] + ev[gemv[j]][1] for j in range(per - 1, len(gemv), per)]
        agg, order = {}, []
        for a, b in zip(ends[:-1], ends[1:]):
            cnt = {}
            for v in ev:
                if a - 1.0 <= v[0] < b - 1.0 and v[0] + v[1] > a:
                    k = v[2].replace("void ", "").replace("(anonymous namespace)::", "")[:58]
                    c = cnt.get(k, 0)
                    cnt[k] = c + 1
                    if (k, c) not in agg:
                        agg[k, c] = []
                        order.append((k, c))
                    agg[k, c].append((v[0] - a, v[0] + v[1] - a))
        say(f"trace, {n} (us after the previous o_proj's end, medians over {len(ends) - 1} attentions):")
        line = []
        for k in order:
            if len(agg[k]) * 2 < len(ends):
                continue
            s = statistics.median(v[0] for v in agg[k])
            f = statistics.median(v[1] for v in agg[k])
            line.append((s, f, k[0]))
        for s, f, k in sorted(line):
            print(f"    {s:8.2f} -> {f:8.2f} ({f - s:5.2f})  {k}", flush=True)


use(1500)
for _n in list(ARMS):                                         # an arm that cannot run at all is dropped, the rest go on
    try:
        ARMS[_n](WS[0], X, 1500)
        torch.cuda.synchronize()
    except Exception as _e:  # noqa: BLE001
        traceback.print_exc()
        check(f"the arm '{_n}' runs", False, f"{type(_e).__name__}: {str(_e)[:300]}")
        del ARMS[_n]
for sec in SECTIONS:
    try:
        globals()[f"section_{sec}"]()
    except Exception as _e:  # noqa: BLE001
        traceback.print_exc()
        check(f"section {sec}", False, f"{type(_e).__name__}: {str(_e)[:300]}")
    print(f"-- {sec} done at {time.time() - t0:.0f} s; GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB",
          flush=True)
print("DSA CHAIN: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
sys.stdout.flush()
os._exit(1 if fails else 0)                                   # (section nic leaves the lockstep's threads running)
