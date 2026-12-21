"""K31_DSA_CHAIN=1 (docs/dsa-chain.md): the DSA layers' decode chain as two branches that meet at the sparse attention.

Today (dsa_fused._fused_forward): one line, qkv_a -> norms -> q_b -> wq -> prologue -> scores -> top-k -> its ids to
cache rows -> W_UK -> FP8 query -> attention -> W_UV -> gate -> o_proj (g_proj on a side stream).
With the flag, after qkv_a:
  index branch (its own stream)   norm -> wq -> prologue (index key, FP8 index query) -> scores -> top-k as cache rows
  query branch (the main stream)  norm -> q_b -> W_UK -> the FP8 query, the MLA cache's new rows
and the attention waits for both. vLLM's top-k kernel writes the cache rows itself, so no other kernel maps the ids.
K31_DSA_CHAIN_PARTS puts more steps into one kernel each:
  Q  the query branch (norm, q_b in int8, W_UK, FP8 query, MLA cache rows): csrc/dsaq.cu, a launch for every 8 rows
  X  the index branch up to the scores (norm, wq in int8, prologue): csrc/dsaq.cu, alike
  K  the index key projection (wkv) as 160 more rows of qkv_a's int8 GEMV
  R  (with Q or U) FlashInfer's attention without its reduction kernel, then the reduction, W_UV and the gate in one
     kernel (csrc/dsar.cu)
  W  (with K) qkv_a's rows and, by heads, g_proj's (which is int8 then: fp6.py) on a GEMV that streams its weights by
     tensor copies, csrc/i8one.cu; with K31_DSA_CHAIN_GATE=qkv, g_proj starts behind qkv_a but takes its processors after
     the two query kernels
  Y  (with K) qkv_a's rows alone on that GEMV, g_proj as it is
  S  the top-k behind vLLM's scorer in fewer steps, the same rows: csrc/dsas.cu
  U  W_UK, the FP8 query and the MLA cache rows in vLLM's MlaAbsorb (where Q does not apply)
  V  W_UV and the gate in vLLM's MlaValue (where R does not apply)
K31_DSA_CHAIN_GATE: where g_proj starts: qb (behind the query's q_b, as today), qkv (behind qkv_a) or x (at once).
K31_DSA_CHAIN_HEADS=1 (docs/dsa-chain.md; parts Q and R, K31_LS_KDA_HEADS=1): in the lockstep, station e computes heads
48e .. 48e + 47 of the query, the attention, W_UV and the gate, and sends its rows to the peer, 8 heads a message; o_proj
sums its own half first, then the peer's, as the KDA layers do (kdaheads.py). The index branch stays whole on both.
K31_DSA_CHAIN_ROWS=n (20; at most 24): the most rows of a call that takes the chain.

For a uniform decode step of a prepared (rows, q) in a full CUDA graph or eager; every other call keeps dsa_fused's
path. Every kernel adds in a fixed order and breaks ties by the lowest key, so both stations compute the same bits.
Needs K31_DSA_FUSED=1 with part A and K31_DSA_UPSTREAM=1."""
from __future__ import annotations

import os
import sys

import torch

from . import dsaq, dsar, dsas, hq, i8one

ON = os.environ.get("K31_DSA_CHAIN", "0") == "1"
PARTS = os.environ.get("K31_DSA_CHAIN_PARTS", "QXKRUV").upper()
GATE = os.environ.get("K31_DSA_CHAIN_GATE", "qb")
BY_HEADS = os.environ.get("K31_DSA_CHAIN_HEADS", "0") == "1"
MAXROWS = min(dsaq.MAXT, int(os.environ.get("K31_DSA_CHAIN_ROWS", "20")))
# K31_DSA_ATTN_SMS=n (without part R): FlashInfer's attention splits a step's keys over at most n blocks, one per processor
# (0: all of them), in steps of up to 6 rows. g_proj holds 96 of the 152 processors while it runs: an attention of at most
# 56 blocks runs beside it in one wave
ATTN_SMS, ATTN_ROWS = int(os.environ.get("K31_DSA_ATTN_SMS", "0")), 6
# K31_DSA_SCORE_SMS=n: the indexer's scorer on n blocks (0: one per processor)
SCORE_SMS = int(os.environ.get("K31_DSA_SCORE_SMS", "0"))
# K31_DSA_SELECT_THREADS=n: the top-k's threads per block (0: vLLM's 1,024, which need a processor to themselves)
SELECT_THREADS = int(os.environ.get("K31_DSA_SELECT_THREADS", "0"))
# K31_DSA_WIDE=form,trig (part W): qkv_a's rows in i8one.cu's form (0: all of a block's weights under way at once; 3: a ring of
# 64 KB, so that the query's and the index's blocks fit beside it), and where the next kernels may launch (i8one.cu Args.trig)
WIDE_FORM, WIDE_TRIG = (int(v) for v in os.environ.get("K31_DSA_WIDE", "0,0").split(","))
FP8 = torch.float8_e4m3fn
QR, KVR, PE, HEADS, PAD, QK, V = 1536, 512, 64, 96, 128, 192, 128
NH = HEADS // 2                                            # a station's heads (K31_DSA_CHAIN_HEADS)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"shapes": frozenset(), "qs": (), "streams": None, "kernels": {}, "query": None, "query64": None, "peer": None, "ones": None, "unit": None,
            "lut": None, "said": set(), "without": set(), "n": 0}
NP = QR + KVR + PE                                          # qkv_a's rows; with part K 192 more (wk 128, wv 32, 32 zero)
if GATE not in ("qb", "qkv", "x"):
    raise RuntimeError(f"K31_DSA_CHAIN_GATE={GATE!r}: qb, qkv or x")


def _say(key: str, msg: str) -> None:
    if key not in _S["said"]:
        _S["said"].add(key)
        _LOG(f"K31_DSA_CHAIN: {msg}")


def _common():
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common import host
    return host


def _shape(t) -> str:
    return f"{tuple(t.shape)} strides {tuple(t.stride())} {t.dtype}"


def _laid(layer) -> bool:
    """Whether W_UK and W_UV lie as the kernels read them: [head][output][512]."""
    uk, uv = layer.W_UK_T, layer.W_UV
    return tuple(uk.shape) == (HEADS, 128, KVR) and uk.stride(2) == 1 and uk.stride(1) == KVR and \
        tuple(uv.shape) == (HEADS, KVR, V) and uv.stride(1) == 1 and uk.dtype == uv.dtype == torch.bfloat16


def lay(layer) -> None:
    """W_UK and W_UV as views of kv_b_proj's rows, [head][256 outputs][512]. (vLLM reads them out of the FP8 kv_b_proj
    with an identity matrix, so the engine's are views of [512][head][256].) The old storage goes with its two views."""
    uk, uv = layer.W_UK_T, layer.W_UV
    if _laid(layer) or tuple(uk.shape) != (HEADS, 128, KVR) or tuple(uv.shape) != (HEADS, KVR, V) or \
            not uk.dtype == uv.dtype == torch.bfloat16:
        return
    kvb = torch.cat([uk.data, uv.data.transpose(1, 2)], 1)
    uk.data, uv.data = kvb[:, :128], kvb[:, 128:].transpose(1, 2)


def wq_bf16(ix):
    """wq_index's BF16 weight [4096, 1536] (kept at load: fp6.py), or None."""
    w = getattr(ix.wq_index, "_k31_bf16", None)
    return w if w is not None and w.dtype == torch.bfloat16 and tuple(w.shape) == (4096, QR) else None


class Chain:
    """One DSA layer's prepared operands: its indexer (the top-k as rows of the MLA cache) and its static views."""

    def __init__(self, w, shapes, rows: int, dev):
        host = _common()
        self.w, ix, layer = w, w.indexer, w.mla_attn
        kv = layer.kv_cache
        self.page, self.block_rows = kv.shape[1], kv.stride(0) // kv.shape[2]
        self.f = self.indexer_for(shapes, rows, dev)
        self.kv8 = kv.view(torch.uint8)
        to = host.to_cute
        self.kv_c = to(self.kv8)
        self.uk_c, self.uv_c = to(layer.W_UK_T), to(layer.W_UV)
        self.qn_c, self.kvn_c = to(w.q_a_layernorm.weight), to(w.kv_a_layernorm.weight)
        self.eps_q, self.eps_kv = float(w.q_a_layernorm.variance_epsilon), float(w.kv_a_layernorm.variance_epsilon)
        self.ik8 = ix.k_cache.kv_cache.view(torch.uint8)
        norm = ix.k_index_norm
        self.nw, self.nb, self.eps_k = norm.weight.data, norm.bias.data, float(norm.eps)
        self.nodes: dict = {}                              # part R: FlashInfer's attention launch by (T, heads)
        self.without: set = set()                          # ... the (T, heads) it launches another kernel for: no chain
        wq = wq_bf16(ix)
        self.qkvk = None                                   # part K's weight (build_qkvk)
        i8 = getattr(w.q_b_proj, "_k31_i8", None)
        self.qb8 = i8[0] if i8 is not None and i8[0].spw == 4 else None         # part Q: q_b's int8 rows
        g8 = getattr(w.g_proj, "_k31_i8", None)            # (K31_DENSE_FMT g_proj:w8i)
        self.g8 = g8[0] if g8 is not None and g8[0].N == HEADS * V and g8[0].spw == 4 else None
        self.g_parts: dict = {}
        self.wa, self.wg = None, {}                        # part W: qkv_a's rows, g_proj's by (first head, heads)
        self.wq8 = None                                    # part X: wq's (not with MXFP4 index keys, KV_FORMAT=fp8i4:
        # csrc/dsaq.cu writes the FP8 key and query; dsa_fused.prologue writes the MXFP4 ones, and X stands aside)
        self.mx_keys = bool(getattr(ix, "use_fp4_cache", False))
        if "X" in PARTS and wq is not None and not self.mx_keys:
            from . import w8i
            self.wq8 = w8i.I8W(wq, 4)
            ix.wq_index._k31_bf16 = None                   # (its BF16 copy has done its work)
        elif wq is not None:                               # (MXFP4 keys: X stands aside and fp6.py's copy, 12.6 MB a
            ix.wq_index._k31_bf16 = None                   # layer, has no use: 302 MB of HBM back before capture)

    def indexer_for(self, shapes, rows: int, dev):
        """vLLM's fused indexer (scores, top-k) whose top-k gives rows of the MLA cache."""
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as up
        if SELECT_THREADS:                                 # (read when a kernel is compiled: dsa_fused's are by now)
            up.SELECT_THREADS, up.SELECT_WARPS = SELECT_THREADS, SELECT_THREADS // 32
        f = up.FusedIndexer(self.w.indexer, () if SCORE_SMS else set(shapes), dev, rows, hold=set(shapes), page=self.page)
        if SCORE_SMS:
            f.ctas = SCORE_SMS
            f.kernels = {shape: f.compile(*shape) for shape in sorted(shapes)}
        return f

    def topk(self, q8, hw, dm, table, T: int, q: int):
        """The scorer and the top-k: (the rows of the MLA cache that each query row reads [T, 2048], their counts [T])."""
        f = self.f
        if "S" not in PARTS:
            return f.run(q8, hw, dm, table, self.block_rows, T, q)
        ends, out, valid = f.score(q8, hw, dm, T, q), f.out[:T], f.valid[:T]
        dsas.select(f.logits, f.tops, ends, table[:T // q], self.block_rows, self.page, q, out, valid)
        return out, valid

    def build_qkvk(self) -> None:
        """Part K: qkv_a's int8 rows and wkv's, quantized alike, as one weight; qkv_a's own become views of it."""
        from . import w8i
        a = self.w.fused_qkv_a_proj._k31_i8[0]
        k = self.w.indexer.wkv_index.weight
        assert (a.N, a.K, a.spw) == (NP, k.shape[1], 4) and k.shape[0] == 160, "part K: qkv_a's or wkv's shape"
        q, sc, spw = w8i.quantize(torch.cat([k.detach().float(), k.new_zeros(32, k.shape[1]).float()]))
        assert spw == 4
        m = object.__new__(w8i.I8W)
        m.N, m.K, m.spw = NP + 192, a.K, 4
        m.q, m.s = torch.cat([a.q, q]), torch.cat([a.s, sc])
        a.q, a.s = m.q[:a.q.numel()], m.s[:NP]
        m.y32 = torch.zeros(8 * m.N, dtype=torch.float32, device=m.q.device)
        m.ctr = torch.zeros(m.N // 16, dtype=torch.int32, device=m.q.device)
        m.shape, m.nbytes, m.rows = (m.N, m.K), m.q.numel() + 4 * m.s.numel(), a.rows
        self.qkvk = m

    def build_wide(self, gates=()) -> None:
        """Part W: part K's weight, and g_proj's rows of the heads (h0, nh) in `gates`, on csrc/i8one.cu."""
        self.wa = i8one.One(self.qkvk, WIDE_FORM)
        if self.g8 is not None:
            self.wg = {k: i8one.One(self.gate_rows(*k), i8one.HALF_GATE) for k in gates}

    def gate_rows(self, h0: int, nh: int):
        """g_proj's int8 rows of the heads h0 .. h0 + nh - 1 (a station's, by heads), as a weight of their own."""
        if (h0, nh) not in self.g_parts:
            self.g_parts[h0, nh] = self.g8.part(h0 * V, (h0 + nh) * V)
        return self.g_parts[h0, nh]

    def node(self, T: int, heads: int = PAD):
        """Part R: the launch of FlashInfer's attention kernel for T tokens of `heads` heads (128, or a station's 64), made
        outside a capture. (The shared query, rows and counts hold a step's or warm()'s values: the call below reads the
        cache at them.)"""
        key = T, heads
        if key not in self.nodes:
            import types
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"K31_DSA_CHAIN part R: no launch prepared for {T} tokens of {heads} heads")
            q, m = _S["query" if heads == PAD else "query64"][:T].view(FP8), types.SimpleNamespace(block_size=self.page)
            # (told of the processors that 8 splits of every token's keys take, FlashInfer uses them, and the kernel whose
            # blocks take whole heads, which k_dsa_value knows; with more to fill it would cut the heads' 512 columns up too)
            sms = min(torch.cuda.get_device_properties(q.device).multi_processor_count, 8 * T * (heads // 64))

            def call():
                attention(self, q, self.f.out[:T], self.f.valid[:T], m, sms)
            call()                                         # (its module loads at its first launch)
            torch.cuda.synchronize()
            self.nodes[key] = dsar.Node(call, T, _S["streams"]["key"], float(self.w.mla_attn.impl.bmm1_scale), heads)
        return self.nodes[key]

    def prepare_node(self, T: int, heads: int = PAD):
        """node(), or None where FlashInfer launches a kernel that part R does not take (such calls keep dsa_fused's path)."""
        if (T, heads) in self.without:
            return None
        try:
            return self.node(T, heads)
        except RuntimeError as ex:
            self.without.add((T, heads))
            if (T, heads) not in _S["without"]:
                _S["without"].add((T, heads))
                _LOG(f"K31_DSA_CHAIN: calls of {T} rows of {heads} heads keep dsa_fused's path ({ex})")
            return None

    def why_not(self) -> str | None:
        """Why the chain cannot run this layer, or None."""
        w, layer, kv = self.w, self.w.mla_attn, self.w.mla_attn.kv_cache
        checks = [
            (w.q_lora_rank == QR and w.kv_lora_rank == KVR and w.qk_rope_head_dim == PE and w.num_heads == HEADS
             and w.qk_head_dim == QK and w.v_head_dim == V, "other shapes"),
            (kv.dim() == 3 and kv.shape[2] == KVR + PE and kv.stride(2) == 1 and kv.stride(1) == KVR + PE
             and self.page & (self.page - 1) == 0, f"MLA cache {tuple(kv.shape)} strides {tuple(kv.stride())}"),
            (_laid(layer), f"W_UK {_shape(layer.W_UK_T)}, W_UV {_shape(layer.W_UV)}"),
            (self.eps_q == self.eps_kv, f"norm epsilons {self.eps_q}, {self.eps_kv}"),
            (all(t.weight.dtype == torch.bfloat16 for t in (w.q_a_layernorm, w.kv_a_layernorm)), "norm weights' dtype"),
            (self.nw.dtype == torch.float32 and self.nb.dtype == torch.float32, "index key norm's dtype"),
        ]
        for ok, why in checks:
            if not ok:
                return why
        return None


# ---------------------------------------------------------------------------------------------------------------------
# vLLM's fused kernels, compiled once per row count and layout
# ---------------------------------------------------------------------------------------------------------------------

def _fake(t, align=None):
    host = _common()
    return host.fake(tuple(t.shape), tuple(t.stride()), t.dtype,
                     align if align is not None else 4 if t.dtype == torch.float32 else 16)


def _key(kind, T, *ts):
    return (kind, T) + tuple((tuple(t.shape), tuple(t.stride())) for t in ts)


def absorb_kernel(c: Chain, T: int, pitch: int):
    """vLLM's MlaAbsorb: (qkv_a rows, q norm, kv norm, q_b rows, W_UK, MLA cache, slots, 1 / q_scale, k_scale, eps, the
    FP8 query's first 96 heads, stream)."""
    layer = c.w.mla_attn
    key = _key("U", T, c.kv8, layer.W_UK_T) + (pitch,)
    if key not in _S["kernels"]:
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.query_stage import compile_absorb
        with torch.accelerator.device_index(c.kv8.device.index):
            fakes = (_fake(c.w.q_a_layernorm.weight), _fake(c.w.kv_a_layernorm.weight), None, _fake(layer.W_UK_T),
                     _fake(c.kv8))
            _S["kernels"][key] = compile_absorb(T, HEADS, pitch, fakes, True, False, False)
    return _S["kernels"][key]


def value_kernel(c: Chain, T: int):
    """vLLM's MlaValue: (latent [T, 96 of 128, 512], W_UV, gate [T, 12288], lengths [1], output [T, 12288], stream)."""
    uv = c.w.mla_attn.W_UV
    key = _key("V", T, uv)
    if key not in _S["kernels"]:
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_fake_stream
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.value import MlaValue
        fake = _common().fake
        with torch.accelerator.device_index(uv.device.index):
            _S["kernels"][key] = cute.compile(
                MlaValue(HEADS, T, T), fake((T, HEADS, KVR), (PAD * KVR, KVR, 1)), _fake(uv),
                fake((T, HEADS * V), (HEADS * V, 1)), fake((1,), (1,), torch.int32, 4),
                fake((T, HEADS * V), (HEADS * V, 1)), make_fake_stream())
    return _S["kernels"][key]


def setup(dev, shapes, lut=None) -> None:
    """The streams and the buffers every layer shares."""
    if _S["streams"] is None:
        _S["streams"] = {n: torch.cuda.Stream(device=dev) for n in ("key", "index", "gate")}
        _S["query"] = torch.zeros((max(MAXROWS, max(r for r, _ in shapes)), PAD, KVR + PE), dtype=torch.uint8, device=dev)
        _S["query64"] = torch.zeros((dsaq.MAXT, 64, KVR + PE), dtype=torch.uint8, device=dev)        # (by heads)
        _S["ones"] = torch.ones(1, dtype=torch.int32, device=dev)          # (a length: > 0 = a live row)
        _S["unit"] = torch.ones(1, dtype=torch.float32, device=dev)        # (the query's and the cache's scale)
    _S["shapes"] = frozenset(shapes)
    _S["qs"] = tuple(sorted({q for _, q in shapes}, reverse=True))
    if lut is not None:
        _S["lut"] = lut


def prepare(wrappers, shapes, dev, lut, log) -> None:
    """After dsa_fused.prepare built its indexers (the KV cache exists, before graph capture): the DSA layers' chains.
    A layer whose operands are not what the kernels read keeps dsa_fused's path, and so does every layer if building
    them fails; the log says why. Under the lockstep both stations must run the same kernels: unless both have the same
    layers, neither has any."""
    import time
    t0 = time.time()
    shapes = sorted((r, q) for r, q in shapes if q > 1 and r <= MAXROWS) or sorted(shapes)
    chains, not_for = [], {}
    try:
        chains = build(wrappers, shapes, dev, lut, not_for)
    except Exception as ex:  # noqa: BLE001
        chains, not_for = [], {"every layer": f"{type(ex).__name__}: {ex}"}
    if not agreed([c.w for c in chains], log):
        chains, not_for["every layer"] = [], "the other station's layers differ"
    for c in chains:
        c.w._k31_chain = c
    _S["said"].clear()
    for who, why in not_for.items():
        log(f"K31_DSA_CHAIN: NOT BUILT for {who} ({why}): dsa_fused's path there")
    if chains:
        log(f"K31_DSA_CHAIN: {len(chains)} DSA layers, shapes (rows, q) {shapes}, parts {PARTS or '-'}, g_proj behind "
            f"{GATE}{', by heads' if BY_HEADS else ''}; MLA pages of {chains[0].page} tokens, built in "
            f"{time.time() - t0:.1f} s")


def _n_ranks() -> int:
    """Active lockstep rank count (checks test stand-in _S['peer'], hook._LS[0], then lockstep.RANKS)."""
    if _S["peer"] is not None:
        return int(getattr(_S["peer"], "n_ranks", 2))
    hook = sys.modules.get(__package__ + ".hook")
    ls = getattr(hook, "_LS", [None])[0]
    if ls is not None:
        return int(getattr(ls, "n_ranks", 2))
    from . import lockstep
    return lockstep.RANKS


def agreed(wrappers, log) -> bool:
    """Under the lockstep: whether all stations prepared the same layers with the same settings (one exchange on
    the control connection(s), whatever happened here: every peer waits for it)."""
    hook = sys.modules.get(__package__ + ".hook")
    ls = getattr(hook, "_LS", [None])[0]
    if ls is None:
        return True
    import zlib
    text = repr(([w.mla_attn.layer_name for w in wrappers], PARTS, GATE, BY_HEADS, MAXROWS, ATTN_SMS, SCORE_SMS))
    mine = b"dsac" + zlib.crc32(text.encode()).to_bytes(4, "little")
    if getattr(ls, "n_ranks", 2) > 2:
        all_theirs = ls._swap_all([mine] * ls.n_peers)
        for p, theirs in enumerate(all_theirs):
            if theirs[:4] != mine[:4]:
                raise RuntimeError(f"K31_DSA_CHAIN: peer {p} sent {theirs!r} on the control connection")
        return all(th == mine for th in all_theirs)
    theirs = ls._swap(mine) if hasattr(ls, "_swap") else ls.lnk.swap(ls.sock, mine)
    if theirs[:4] != mine[:4]:
        raise RuntimeError(f"K31_DSA_CHAIN: the other station sent {theirs!r} on the control connection")
    return theirs == mine


def build(wrappers, shapes, dev, lut, not_for) -> list:
    """The chains of the layers that can have one, their kernels warm; not_for: the other layers -> why not."""
    setup(dev, shapes, lut)
    rows = max(r for r, _ in shapes)
    chains = []
    for w in wrappers:
        lay(w.mla_attn)
        c = Chain(w, shapes, rows, dev)
        why = c.why_not()
        for part, name, what in (("Q", "qb8", "q_b in int8"), ("X", "wq8", "a BF16 copy of wq's weights (fp6.py)")):
            # (part X stands aside with MXFP4 index keys, KV_FORMAT=fp8i4: from 1.3 to 1.5 its absence refused the whole
            # chain there, and fp8i4 ran every DSA layer on dsa_fused's path; window W1M4K 12-12, 24 layers refused)
            if why is None and part in PARTS and getattr(c, name) is None and not (part == "X" and c.mx_keys):
                why = f"part {part} needs {what}"
        if why is None:
            chains.append(c)
        else:
            not_for[w.mla_attn.layer_name] = why
    if BY_HEADS and not ("Q" in PARTS and "R" in PARTS and os.environ.get("K31_LS_KDA_HEADS") == "1"):
        raise RuntimeError("K31_DSA_CHAIN_HEADS=1 needs parts Q and R and K31_LS_KDA_HEADS=1")
    if "R" in PARTS and not ("Q" in PARTS or "U" in PARTS):
        raise RuntimeError("part R reads the query that part Q or U writes")
    if not chains:
        return chains
    head_ranges = ()
    if BY_HEADS:
        from . import kdaheads
        nr = _n_ranks()
        head_ranges = tuple(kdaheads.head_range(r, nr) for r in range(nr))
    if "K" in PARTS:
        for c in chains:
            c.build_qkvk()
            if "W" in PARTS or "Y" in PARTS:
                c.build_wide(head_ranges if BY_HEADS and "W" in PARTS else ())
    warm(chains[0], shapes)
    if "R" in PARTS:
        for c in chains:
            for T, _ in shapes:
                for heads in ((PAD, 64) if BY_HEADS else (PAD,)) if T <= dsaq.MAXT else ():
                    c.prepare_node(T, heads)
    if BY_HEADS:                                           # (allocations, outside a capture)
        for c in chains:
            for h0, nh in head_ranges:
                if c.g8 is not None:
                    c.gate_rows(h0, nh)
    return chains


def warm(c: Chain, shapes) -> None:
    """Every kernel once, eagerly, on dummy rows that touch no cache slot (a kernel's first launch loads its module,
    which a CUDA graph capture does not allow)."""
    import types
    dev = c.kv8.device
    for T, q in shapes:
        qd = torch.zeros((T, 32, 128), dtype=torch.uint8, device=dev).view(FP8)
        wd = torch.zeros((T, 32), dtype=torch.bfloat16, device=dev)
        dm = types.SimpleNamespace(seq_lens=torch.ones((T, 1), dtype=torch.int32, device=dev),
                                   block_table=torch.zeros((T, 1), dtype=torch.int32, device=dev))
        c.f.run(qd, wd, dm, torch.zeros((T // q, 1), dtype=torch.int32, device=dev), c.block_rows, T, q)
        if "S" in PARTS:
            c.topk(qd, wd, dm, torch.zeros((T // q, 1), dtype=torch.int32, device=dev), T, q)
        y = torch.ones((T, NP + 192), dtype=torch.bfloat16, device=dev)     # (rows as part K lays them out, or apart)
        p, kk = (y[:, :NP], y[:, NP:NP + 160]) if "K" in PARTS else (y[:, :NP].contiguous(), y[:, :160].contiguous())
        none = torch.full((T,), -1, dtype=torch.int64, device=dev)
        few = T <= dsaq.MAXT                               # (parts Q, X and R run; the others where they do not)
        if c.wa is not None:
            x0 = torch.zeros((T, c.wa.K), dtype=torch.bfloat16, device=dev)
            c.wa(x0)
            for wg in c.wg.values():
                wg(x0)
        if "U" in PARTS and not (few and "Q" in PARTS):
            absorb(c, p, torch.ones((T, HEADS * QK), dtype=torch.bfloat16, device=dev), none)
        if "V" in PARTS and not (few and "R" in PARTS):
            value(c, torch.ones((T, PAD, KVR), dtype=torch.bfloat16, device=dev),
                  torch.ones((T, HEADS * V), dtype=torch.bfloat16, device=dev))
        if "Q" in PARTS and few:
            query(c, p, none)
        if "X" in PARTS and few and c.wq8 is not None:
            dsaq.index(c.wq8, p, kk, c.w.q_a_layernorm.weight, c.nw, c.nb, c.ik8, none, c.eps_q, c.eps_k)
        nd = c.prepare_node(T) if "R" in PARTS and few else None
        if nd is not None:
            nd.attention()
            nd.value(c.w.mla_attn.W_UV, torch.ones((T, HEADS * V), dtype=torch.bfloat16, device=dev))
    torch.cuda.synchronize()
    _S["query"].zero_()


# ---------------------------------------------------------------------------------------------------------------------
# the calls
# ---------------------------------------------------------------------------------------------------------------------

def absorb(c: Chain, p, qrows, slots) -> torch.Tensor:
    """MlaAbsorb: the FP8 query [T, 128, 576] (heads 96-127 stay zero) and the MLA cache insert at ``slots``."""
    import cutlass
    host = _common()
    T, to = p.shape[0], host.to_cute
    q = _S["query"][:T]
    u = to(_S["unit"], 4)
    absorb_kernel(c, T, p.stride(0))(to(p), c.qn_c, c.kvn_c, to(qrows), c.uk_c, c.kv_c, to(slots[:T], 8), u, u,
                        cutlass.Float32(c.eps_kv), to(q[:, :HEADS]), host.stream(p.device))
    return q.view(FP8)


def query(c: Chain, p, slots, h0: int = 0, nh: int = HEADS) -> torch.Tensor:
    """Part Q: the FP8 query of the heads h0 .. h0 + nh - 1 [T, 128 (64 by heads), 576] (the heads past nh stay zero) and
    the MLA cache insert at ``slots``."""
    w, out = c.w, _S["query" if nh == HEADS else "query64"]
    dsaq.query(c.qb8, p, w.q_a_layernorm.weight, w.kv_a_layernorm.weight, w.mla_attn.W_UK_T, out, c.kv8, slots, c.eps_q,
               h0, nh)
    return out[:p.shape[0]].view(FP8)


def peer_of(w, T: int):
    """The lockstep (or a test's stand-in for it) when this call runs by heads, else None."""
    if not BY_HEADS or T > dsaq.MAXT:
        return None
    if _S["peer"] is not None:
        return _S["peer"]
    from . import kdaheads, lockstep
    ls = kdaheads.lockstep_live()
    if ls is None or T > lockstep.KDA_ROWS:
        return None
    if getattr(w, "_k31_idx", None) is None:
        import re
        w._k31_idx = int(re.search(r"layers\.(\d+)\.", w.mla_attn.layer_name).group(1))
    return ls


def value(c: Chain, latent, g) -> torch.Tensor:
    """MlaValue: the gated values [T, 12288]."""
    host = _common()
    T, to = latent.shape[0], host.to_cute
    out = torch.empty((T, HEADS * V), dtype=torch.bfloat16, device=latent.device)
    value_kernel(c, T)(to(latent[:, :HEADS]), c.uv_c, to(g), to(_S["ones"], 4), to(out), host.stream(latent.device))
    return out


def attention(c: Chain, query, rows, valid, m, sms: int = None):
    """FlashInfer's sparse attention, told of `sms` processors (None: K31_DSA_ATTN_SMS; 0: what there are)."""
    layer = c.w.mla_attn
    if sms is None:
        sms = ATTN_SMS if query.shape[0] <= ATTN_ROWS else 0

    def call():
        return layer.impl._forward_mqa_kernel(query, layer.kv_cache.view(FP8), rows, valid, layer=layer,
                                              block_size=m.block_size, is_decode=True)[0]
    if not sms:
        return call()
    import flashinfer.mla._core as fd                      # (where vLLM's trtllm_batch_decode_with_kv_cache_mla lives)
    had = fd.get_device_sm_count
    fd.get_device_sm_count = lambda _dev: sms
    try:
        return call()
    finally:
        fd.get_device_sm_count = had


def plan(w, fc, imeta, mslot, T: int):
    """(chain, the MLA metadata, the indexer's decode metadata, q) when this call is a uniform decode step of a
    prepared shape; else None."""
    c = getattr(w, "_k31_chain", None)
    dm = getattr(imeta, "decode", None)
    if c is None or dm is None or imeta.num_prefills or imeta.num_decode_tokens != T:
        return None
    if getattr(dm, "global_seq_lens", None) is not None or not getattr(dm, "decode_is_uniform", True):
        return None
    q = next((q for q in _S["qs"] if imeta.num_decodes * q == T), 0)
    if (T, q) not in _S["shapes"] or dm.seq_lens.numel() != T:
        return None
    m = fc.attn_metadata.get(w.mla_attn.layer_name)
    if m is None or m.num_decode_tokens != T or m.num_actual_tokens != T or m.num_prefills or \
            m.block_size != c.page or getattr(m, "shardq", None) is not None:
        return None
    bt = m.block_table
    if bt.dtype != torch.int32 or bt.dim() != 2 or bt.stride(1) != 1 or bt.shape[0] < T // q:
        return None
    s = mslot.flatten()
    if s.dtype != torch.int64 or s.numel() < T or imeta.slot_mapping.dtype != torch.int64 or \
            imeta.slot_mapping.numel() < T:
        return None
    return c, m, dm, q


def forward(w, x, ready):
    """The attention of one DSA layer for this call, or None (dsa_fused's path)."""
    from . import dsa_fused
    fc, imeta, mslot = ready
    if dsa_fused._breakable():
        return None
    got = plan(w, fc, imeta, mslot, x.shape[0])
    if got is None:
        if getattr(w, "_k31_chain", None) is not None and not imeta.num_prefills:
            _say(f"shape {x.shape[0]}/{imeta.num_decodes}",
                 f"a decode step of {x.shape[0]} rows of {imeta.num_decodes} requests keeps dsa_fused's path")
        return None
    if got[0].without and (x.shape[0], PAD if peer_of(w, x.shape[0]) is None else 64) in got[0].without:
        return None
    _S["n"] += 1
    return run(w, x, imeta, mslot, *got)


def run(w, x, imeta, mslot, c: Chain, m, dm, q: int):
    from . import dsa_fused
    ix, layer = w.indexer, w.mla_attn
    T = x.shape[0]
    main = torch.cuda.current_stream()
    st = _S["streams"]
    g_fwd = getattr(w.g_proj, "_k31_orig_fwd", None) or w.g_proj.forward        # (hook's K31_GATE_SIDE wraps it)
    qb_fwd = getattr(w.q_b_proj, "_k31_orig_fwd", None) or w.q_b_proj.forward
    slots, islots = mslot.flatten(), imeta.slot_mapping
    use_q = "Q" in PARTS and c.qb8 is not None and T <= dsaq.MAXT
    use_x = "X" in PARTS and c.wq8 is not None and T <= dsaq.MAXT
    use_u, use_v = "U" in PARTS and not use_q, "V" in PARTS
    use_r = "R" in PARTS and (use_u or use_q) and T <= dsaq.MAXT
    ins = use_u or use_q                                   # (the query branch writes the MLA cache's rows)
    c8 = getattr(w.g_proj, "_k31_c8", None)                # (fp6.py's fp8c: its input's quantization at x already)
    g8 = c.g8                                              # (or g_proj in int8, whose blocks leave the SMs room)
    ls = peer_of(w, T) if use_q and use_r and (c8 is not None or g8 is not None) else None
    if ls is None:
        h0, nh = 0, HEADS
    else:
        from . import kdaheads
        h0, nh = kdaheads.head_range(ls.me, getattr(ls, "n_ranks", 2))       # the heads computed here
    keep = [x]                                             # every tensor two streams touch lives to the last join

    def fork(name, *after, main_=True):
        s = st[name]
        if main_:
            s.wait_stream(main)
        for e in after:
            s.wait_event(e)
        return s

    def mark(s):
        e = torch.cuda.Event()
        e.record(s)
        return e

    xq = None
    if c8 is not None and g8 is None and (GATE != "x" or ls is not None):
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        with torch.cuda.stream(fork("gate")):
            xq = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
        keep += list(xq)

    def gate_fork(after=None):
        """g_proj of the heads computed here, on its own stream -> (its rows, the event after them). after: the event it
        waits for (None: everything on the main stream so far)."""
        s = fork("gate") if after is None else fork("gate", after, main_=False)
        with torch.cuda.stream(s):
            if wg is not None:
                g = wg(x)
            elif g8 is not None:
                g = c.gate_rows(h0, nh)(x)
            elif xq is not None:
                g = torch.empty((T, nh * V), dtype=torch.bfloat16, device=x.device)
                torch.ops._C.cutlass_scaled_mm(g, xq[0], c8[0][h0 * V:(h0 + nh) * V].t(), xq[1], c8[1][h0:h0 + nh].t(),
                                               None)
            else:
                g = g_fwd(x)[0]
            e = mark(s)
        g.record_stream(main)
        keep.append(g)
        return g, e

    use_k = "K" in PARTS and c.qkvk is not None
    use_w = ("W" in PARTS or "Y" in PARTS) and use_k and c.wa is not None
    wg = c.wg.get((h0, nh)) if "W" in PARTS and use_w else None
    ev_k = ev_a = None
    if not use_k:
        s = fork("key")                                    # the index key and head weights beside qkv_a
        with torch.cuda.stream(s):
            wkv = ix.wkv_index(x)[0]
            ev_k = mark(s)
        wkv.record_stream(st["index"])
    gate = gate_fork() if GATE == "x" else None
    if use_k:
        y = c.wa(x, trig=WIDE_TRIG) if use_w else c.qkvk(x)   # [T, q_a 1536 | kv_a 512 | k_pe 64 | wk 128 | wv 32 | 32]
        p, wkv = y[:, :NP], y[:, NP:NP + 160]
        keep.append(y)
    else:
        p = w.fused_qkv_a_proj(x)[0]                       # [T, q_a 1536 | kv_a 512 | k_pe 64]
    keep += [wkv, p]
    if GATE == "qkv":
        if wg is not None:
            ev_a = mark(main)                              # (launched behind the query, below)
        else:
            gate = gate_fork()
    if use_x:
        isx = fork("index", *([ev_k] if ev_k is not None else []))
    qc = None if use_q else w.q_a_layernorm(p[:, :QR])
    if not use_x:
        isx = fork("index")
    # the index branch: to the rows of the MLA cache each query row reads, and their counts
    with torch.cuda.stream(isx):
        kv_n = None
        if use_x:
            q8, hw = dsaq.index(c.wq8, p, wkv, w.q_a_layernorm.weight, c.nw, c.nb, c.ik8, islots, c.eps_q, c.eps_k)
        else:
            if qc is None:
                qc = w.q_a_layernorm(p[:, :QR])
            index_q = ix.wq_index(qc)[0].view(-1, 32, 128)
            kv_n = None if ins else w.kv_a_layernorm(p[:, QR:QR + KVR])
            if ev_k is not None:
                isx.wait_event(ev_k)
            index_k, index_w = wkv.split([128, 32], dim=-1)
            keep += [index_q, index_k, index_w]
            norm = ix.k_index_norm
            q8, hw = dsa_fused.prologue(
                index_k, norm.weight, norm.bias, norm.eps, islots, ix.k_cache.kv_cache, ix.topk_indices_buffer,
                index_q, index_w, ix.index_softmax_scale * ix.indexer_weight_scale, ix.padded_index_num_heads,
                dsa_fused._STATE["mx"], kv_n, None if ins else p[:, QR + KVR:], None if ins else slots,
                None if ins else layer.kv_cache)
        rows, valid = c.topk(q8, hw, dm, m.block_table, T, q)
        ev_i = mark(isx)
    for t in (p, qc, q8, hw):
        if t is not None:
            t.record_stream(isx)
    keep += [qc, q8, hw, kv_n]
    # the query branch: the FP8 query of the 96 heads (and, with U, the MLA cache's new rows)
    if use_q:
        query_ = query(c, p, slots, h0, nh)
    else:
        qrows = qb_fwd(qc)[0]
    if GATE == "qb" or ev_a is not None:
        gate = gate_fork(ev_a)
    if use_u:
        query_ = absorb(c, p, qrows, slots)
    elif not use_q:
        qh = qrows.view(T, HEADS, QK)
        nope, pe = qh.split([128, PE], dim=-1)
        cat = qrows.new_empty((T, HEADS, KVR + PE))
        torch.bmm(nope.transpose(0, 1), layer.W_UK_T, out=cat[..., :KVR].transpose(0, 1))
        query_ = dsa_fused.qpad(cat, pe, KVR, PAD)
        keep.append(cat)
    main.wait_event(ev_i)
    g, ev_g = gate
    if use_r:
        nd = c.node(T, PAD if ls is None else 64)
        if (query_.data_ptr(), rows.data_ptr(), valid.data_ptr()) != \
                (_S["query" if ls is None else "query64"].data_ptr(), c.f.out.data_ptr(), nd.valid):
            raise RuntimeError("K31_DSA_CHAIN part R: the attention's inputs moved")
        nd.attention()
        main.wait_event(ev_g)
        if ls is not None:                                 # by heads: this station's rows into its send slot, from where
            from . import kdaheads                         # the kernel sends them; o_proj takes the peer's too
            idx = kdaheads.index(w)                        # (kdaheads.py)
            nd.value(layer.W_UV, g, h0, nh, ls.kda_rows(idx), ls.kda_send(idx, T))
            if hq.EARLY_DSA:                               # (K31_HQ_EARLY_DSA: the layer's routing front may start, as
                hq.mark(idx)                               #  kdaheads.forward marks after its send: on main)
            return None if getattr(ls, "send_only", False) else kdaheads.receive(ls, w, T, x.device)      # (tests)
        out = nd.value(layer.W_UV, g)
    else:
        latent = attention(c, query_, rows, valid, m)
        if use_v:
            main.wait_event(ev_g)
            out = value(c, latent, g)
        else:
            out = torch.empty((T, HEADS * V), dtype=torch.bfloat16, device=x.device)
            layer._v_up_proj(latent[:, :HEADS], out=out)
            main.wait_event(ev_g)
            lut = _S["lut"] if _S["lut"] is not None else dsa_fused._STATE["lut"]
            out = dsa_fused.gate(out, g, lut) if lut is not None else out * g.sigmoid()
    if hq.EARLY_DSA and getattr(w, "prefix", None):     # (K31_HQ_EARLY_DSA: the routing front may start beside o_proj,
        from . import kdaheads                             #  as dsa_fused marks before its o_proj: on main)
        hq.mark(kdaheads.index(w))
    y = w.o_proj(out)[0]
    del keep
    return y
