"""A prompt piece's attention by rows between the two stations (K31_PROMPT_ROWS_SPLIT, docs/prompt-rows.md; a design review
round 15 section 3.2). Today both stations compute a piece's attention for all of its rows; only the routed experts are
split. Here each station computes the attention of its own rows [a, b) of the piece with all heads, and its finished
rows land in place in the peer's buffer (the Y exchange, duo/ycx.cu). The key side stays replicated: both stations
project and insert every row's keys into both caches (the sparse layers' latent and index keys; a KDA layer's state is
handed over), so the state at the end of a piece is today's, and decode, HOME and K31_DUO_FAILOVER_KEEP do not change.

This module holds what both stations must decide alike (pure functions of the step both see) and a layer's forward on
a station's own rows; rowsx.py moves the bytes (duo/ycx.cu). The units (tests/test_rows_dsa_gpu.py,
test_rows_kda_gpu.py, duo/test_ycx.py) run the pieces, tests/test_prows_cpu.py checks the bookkeeping and the rule.

  K31_PROMPT_ROWS_SPLIT=0     (start-up, both stations alike: the lockstep's handshake compares it) 1: the sparse and the
                              KDA layers; dsa / kda: those layers only; 0 (default): today's forwards, nothing allocated
  K31_PROMPT_ROWS_MIN=2048    the fewest rows of a split piece
  K31_PROMPT_ROWS_BLOCKS=4    Y blocks a station's rows go in (each posted as o_proj has written it; at least 512 rows)
  K31_PROMPT_ROWS_CKSUM=1     the receiver sums the landed rows and messages and compares them with the sender's sums
  K31_PROMPT_ROWS_DSA_CUT=half  the sparse layers' cut: T / 2 on 64 rows (half), or the indexer plan's boundary nearest it
  K31_PROMPT_ROWS_KDA_ALIGN=64  the KDA layers' cut: on this many rows (64 or 128) nearest T / 2
  K31_PROMPT_ROWS_KDA_LEAD=64   B's KDA recurrence starts this many rows before the cut (A's FlashKDA checkpoint there)
  K31_PROMPT_ROWS_KDA_SIZES=    piece sizes whose KDA layers split (a comma list; empty: every multiple of 64 rows), as
                                unit U5c's sweep found them equal to the whole call for the cut and lead above

The rule. A step is split when it is one prompt request's piece of at least K31_PROMPT_ROWS_MIN (2,048) rows and
nothing else (no decode rows, no second prompt: lsadmit.py runs a prompt piece alone while other conversations decode),
in the lockstep (not HOME), and, for the sparse layers, the piece takes the sparse attention's all-MQA path (contexts
of 2,048 keys or less run dense MHA: not split).

The cuts.
  sparse layers: T / 2 on whole groups of 64 rows (since window RS; U2: a sub-chunk's scorer call split anywhere gives the
    same logits, DeepSelect the same picks in their order). K31_PROMPT_ROWS_DSA_CUT=boundary keeps Phase 1's rule:
    at a boundary of the indexer's sub-chunk plan (vLLM cuts a piece's rows into sub-chunks of
    floor(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB x 2^20 / 4 / C) rows, C the request's keys at the piece's end): each
    station then scores and selects exactly the calls of today's plan that fall in its rows, so the scorer's and
    DeepSelect's calls are today's calls. The boundary nearest T / 2 (ties: the lower one). A plan of one sub-chunk
    (short contexts) has no inner boundary: the cut is T / 2 rounded to whole groups of 64 rows, and today's one call
    becomes two (exact only if the scorer and DeepSelect give each row the same result in a call of fewer rows: unit
    U2 measures it; dsa_cut(..., inner_only=True) returns None there instead).
  KDA layers: a multiple of K31_PROMPT_ROWS_KDA_CHUNK (64, FlashKDA's chunk) nearest T / 2. The second station's
    recurrence starts K31_PROMPT_ROWS_KDA_LEAD (64) rows before the cut, from the first station's FlashKDA checkpoint
    there (M1), its convolution window from 3 rows of its own in_proj before that (no message): FlashKDA started at
    the cut itself gives B's first chunk other output bits (UR3); started a chunk earlier, every row from the cut on and
    the final state are the whole call's.
Station A computes [0, m), station B [m, T).

Wrong landings. Every block and message carries the sender's checksum words of its bytes in its flag record; the
receiver sums what landed and compares (K31_PROMPT_ROWS_CKSUM, on by default): a mismatch counts as an input checksum
mismatch of the lockstep (status [1]), which takes both stations out of the lockstep at the next batch, and every running
request is read again (duomode.py), as for a desync of the MoE inputs. Without it the layer's MoE exchange would still
catch it: its trailer carries the checksum of the MoE layer's input, which is computed from these rows.
"""
from __future__ import annotations

import copy
import dataclasses
import os

MIN_ROWS = int(os.environ.get("K31_PROMPT_ROWS_MIN", "2048") or 2048)
KDA_CHUNK = int(os.environ.get("K31_PROMPT_ROWS_KDA_CHUNK", "64") or 64)
GROUP = 64                       # a cut that no plan fixes falls on whole groups of this many rows
HID = 7168                       # a row of Y (o_proj's output), BF16
ROW_BYTES = HID * 2
CONV_ROWS = 3                    # the KDA short convolution's window (kernel width 4)
SPLIT = (os.environ.get("K31_PROMPT_ROWS_SPLIT", "0") or "0").strip().lower()
_KINDS = {"0": (), "off": (), "1": ("dsa", "kda"), "on": ("dsa", "kda"), "dsa": ("dsa",), "kda": ("kda",)}
if SPLIT not in _KINDS:
    raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT={SPLIT}: 0, 1 (both kinds of layers), dsa or kda")
KINDS = _KINDS[SPLIT]
BLOCKS = max(1, min(16, int(os.environ.get("K31_PROMPT_ROWS_BLOCKS", "4") or 4)))
CKSUM = os.environ.get("K31_PROMPT_ROWS_CKSUM", "1") != "0"
MIN_PART = 1024                  # the fewest rows of a station's part (both parts on the same GEMM kernels as the whole)
MIN_BLOCK = 512                  # the fewest rows of a Y block (bigm.py's table starts there)
# B's KDA recurrence starts this many rows before the cut, from A's FlashKDA checkpoint there (UR3 12-13: started at the
# cut, FlashKDA's output rows of B's first chunk differ from the whole call's by up to 6e-5; 64 rows before: equal)
KDA_LEAD = int(os.environ.get("K31_PROMPT_ROWS_KDA_LEAD", "64") or 64)
# the sparse layers' cut: "half" (default since window RS): T / 2 on groups of 64 rows, which may fall inside one of the
# indexer's sub-chunks (U2: that sub-chunk's scorer call in two gives the same logits, DeepSelect the same picks in their
# order); "boundary": the plan's sub-chunk boundary nearest T / 2 (Phase 1's rule: lopsided where the boundaries are far
# apart, and a part under 2,048 rows then takes another q_b_proj kernel: RS refused 7 pieces of 2,112-7,104 rows so)
DSA_CUT = os.environ.get("K31_PROMPT_ROWS_DSA_CUT", "half") or "half"
KDA_ALIGN = int(os.environ.get("K31_PROMPT_ROWS_KDA_ALIGN", "64") or 64)
if KDA_ALIGN % 64 or KDA_ALIGN <= 0:
    raise RuntimeError(f"K31_PROMPT_ROWS_KDA_ALIGN={KDA_ALIGN}: a multiple of 64")
# UR5b (12-13 10:54): B's rows right after a 64-row lead differ from the whole call's at some piece sizes and cuts (4,032 /
# 6,080 / 7,104 / 5,000 rows) and not at others (8,192 / 16,384 / 2,112 / 2,304 / 4,996): FlashKDA's own source is not in
# the image, so unit U5c sweeps sizes x cuts x leads and these settings take what it found equal
KDA_SIZES = frozenset(int(v) for v in (os.environ.get("K31_PROMPT_ROWS_KDA_SIZES", "") or "").replace(",", " ").split()) \
    or None
KDA_STATE_BYTES = 96 * 128 * 128 * 4      # one recurrent state, all heads, FP32 (the M1 / M2 areas' size)
KDA_CONV_BYTES = CONV_ROWS * 3 * 96 * 128 * 4


# ------------------------------------------------------------------------------------------------ the step's rule
def takes(num_prefills: int, num_decode_tokens: int, T: int, lock: bool = True, min_rows: int = None) -> bool:
    """Whether a step's attention is split by rows: one prompt request of at least min_rows rows and nothing else,
    in the lockstep. Both stations call it with the step's own numbers, which they share."""
    lim = MIN_ROWS if min_rows is None else min_rows
    return bool(lock) and num_prefills == 1 and num_decode_tokens == 0 and T >= lim


# ------------------------------------------------------------------------------------------- the indexer's plan
def logits_budget_bytes(budget_mb: int = None) -> int:
    """vLLM's prefill logits budget (envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, default 512), in bytes."""
    if budget_mb is None:
        budget_mb = int(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512") or 512)
    return int(budget_mb) * 1024 * 1024


def subchunk_rows(C: int, budget_mb: int = None) -> int:
    """Rows of one indexer sub-chunk of a request with C keys: vLLM's _split_indexer_prefill_chunks for one request,
    max(1, (budget / 4) // C)."""
    elems = logits_budget_bytes(budget_mb) // 4
    return max(1, elems // C) if C > 0 else 1


def subchunks(T: int, C: int, budget_mb: int = None) -> list:
    """The piece's sub-chunk plan [(q0, q1), ...] over its rows [0, T) (one request, C keys at its end): as vLLM
    builds it when the request alone fits the workspace (one request-level chunk, then sub-chunks along the rows)."""
    if T <= 0:
        return []
    if C <= 0:
        return [(0, T)]
    R = subchunk_rows(C, budget_mb)
    return [(q, min(T, q + R)) for q in range(0, T, R)]


def _round_group(x: float, T: int, g: int) -> int:
    m = int(round(x / g)) * g
    return max(g, min(T - g, m)) if T >= 2 * g else T // 2


def dsa_cut(T: int, starts, inner_only: bool = False):
    """The sparse layers' cut m for a piece of T rows whose indexer sub-chunks start at `starts` (each chunk's
    token_start, the first 0). The inner boundary nearest T / 2 (ties: the lower); with one sub-chunk, T / 2 on whole
    groups of GROUP rows, or None when inner_only."""
    inner = sorted({int(s) for s in starts if 0 < int(s) < T})
    if inner:
        return min(inner, key=lambda s: (abs(2 * s - T), s))
    if inner_only:
        return None
    return _round_group(T / 2, T, GROUP)


def kda_cut(T: int, chunk: int = None) -> int:
    """The KDA layers' cut: a multiple of the recurrence's chunk nearest T / 2 (ties: the lower), inside (0, T)."""
    c = KDA_CHUNK if chunk is None else chunk
    if T < 2 * c:
        raise ValueError(f"a KDA cut needs at least {2 * c} rows (T = {T})")
    lo = (T // 2) // c * c
    hi = lo + c
    m = lo if (T - 2 * lo) <= (2 * hi - T) else hi
    return max(c, min(T - c, m))


def kda_split_cut(T: int) -> int:
    """The build's KDA cut: on K31_PROMPT_ROWS_KDA_ALIGN rows nearest T / 2."""
    return kda_cut(T, KDA_ALIGN)


def rules_word() -> int:
    """A checksum of the settings both stations must share for their decisions to agree (the rows region's handshake)."""
    import zlib
    txt = (f"{SPLIT}|{MIN_ROWS}|{BLOCKS}|{int(CKSUM)}|{DSA_CUT}|{KDA_CHUNK}|{KDA_ALIGN}|{KDA_LEAD}|"
           f"{','.join(map(str, sorted(KDA_SIZES))) if KDA_SIZES else ''}")
    return zlib.crc32(txt.encode()) & 0xFFFFFFFF


def part(me: int, T: int, m: int) -> tuple:
    """Station me's rows (0 = A: [0, m), 1 = B: [m, T))."""
    if not 0 < m < T:
        raise ValueError(f"cut {m} outside (0, {T})")
    return (0, m) if me == 0 else (m, T)


def split_parts(T: int, n_ranks: int = 2, starts=None, cut_mode: str = None) -> list[tuple[int, int]] | None:
    """Partition [0, T) across N = 2..8 ranks into contiguous 64-aligned row ranges [(a_0, b_0), ..., (a_{N-1}, b_{N-1})].
    For N = 2, matches the legacy cut rule identically (dsa_cut on boundary mode, else T / 2 rounded to GROUP = 64).
    Returns None (fallback to unsplit) whenever any rank's part would have fewer than MIN_PART (1,024) rows."""
    nr, t = int(n_ranks), int(T)
    if not 2 <= nr <= 8:
        raise ValueError(f"prows.split_parts: n_ranks={nr} out of range 2..8")
    if t < nr * MIN_PART:
        return None
    if nr == 2:
        mode = DSA_CUT if cut_mode is None else cut_mode
        m = dsa_cut(t, starts) if (starts is not None and mode == "boundary") else _round_group(t / 2, t, GROUP)
        if m is None or m < MIN_PART or t - m < MIN_PART:
            return None
        return [(0, m), (m, t)]
    groups = t // GROUP
    q, rem = divmod(groups, nr)
    parts, cur = [], 0
    for r in range(nr):
        nxt = cur + GROUP * (q + (1 if r < rem else 0)) if r < nr - 1 else t
        parts.append((cur, nxt))
        cur = nxt
    if min(b - a for a, b in parts) < MIN_PART:
        return None
    return parts


def n_blocks_parts(parts: list[tuple[int, int]]) -> int:
    """Y blocks per station for N-way row parts: K31_PROMPT_ROWS_BLOCKS, fewer if any block would have < MIN_BLOCK rows."""
    return max(1, min(BLOCKS, min(b - a for a, b in parts) // MIN_BLOCK))


def own_chunks(spans, a: int, b: int) -> list:
    """The station's share of the whole piece's sub-chunks [(q0, q1), ...] (absolute rows): each intersected with
    [a, b), empty ones dropped -> [(lo, hi, gather)]: gather True for the station's first one (vLLM gathers a request's
    keys into the indexer's workspace in its first sub-chunk only, skip_kv_gather for the rest; a station whose rows
    start inside the piece must gather in its own first one)."""
    out = []
    for q0, q1 in spans:
        lo, hi = max(int(q0), a), min(int(q1), b)
        if lo < hi:
            out.append((lo, hi, not out))
    return out


# ---------------------------------------------------------------------------------------------------- the Y blocks
def y_blocks(a: int, b: int, n: int) -> list:
    """A station's rows [a, b) as n balanced blocks [(r0, r1), ...] (fewer when there are fewer rows), each posted
    to the peer as soon as o_proj has written it."""
    rows = b - a
    n = max(1, min(int(n), rows))
    base, extra = divmod(rows, n)
    out, r = [], a
    for i in range(n):
        r1 = r + base + (1 if i < extra else 0)
        out.append((r, r1))
        r = r1
    return out


def y_tag(layer: int, kda: bool) -> int:
    """The byte that names a layer in the Y exchange's flags (one per layer index, as the lockstep's message tags)."""
    if not 0 <= layer < 127:
        raise ValueError(f"layer index {layer}")
    return layer + 1 + (128 if kda else 0)


def y_flag(forward: int, layer_tag: int, block: int) -> int:
    """A block's flag word: (forward << 16) | (tag << 8) | block, never 0 (the slots start zeroed)."""
    return ((int(forward) & 0xFFFFFFFFFFFF) << 16) | ((layer_tag & 0xFF) << 8) | (block & 0xFF)


# ------------------------------------------------------------------------------------------- the KDA hand-overs
@dataclasses.dataclass
class KdaPlan:
    """What crosses for one KDA layer cut at m (one request, T rows; ckpt: the checkpoint's offset into the piece,
    0 = none). Bytes per message; who sends which."""
    T: int
    m: int
    ckpt: int
    state_bytes: int            # one recurrent state, all heads (96 x 128 x 128 FP32 = 6,291,456)
    conv_bytes: int             # one convolution window (3 rows x 36,864 channels FP32 = 442,368)

    @property
    def ckpt_side(self) -> int:
        """-1: no checkpoint; 0: it falls in A's rows (A's recurrence writes it, M1 carries it to B; at the cut itself
        it is S_m, which M1 carries anyway, and its window is B's own 3 extra rows); 1: in B's rows (B's recurrence
        writes it at offset - m, M2 carries it to A)."""
        if self.ckpt <= 0:
            return -1
        return 0 if self.ckpt <= self.m else 1

    def m1(self) -> int:
        """A -> B, after A's recurrence: the state after row m - 1 (B's initial state), and A's checkpoint."""
        inside = 0 < self.ckpt < self.m
        return self.state_bytes + (self.state_bytes + self.conv_bytes if inside else 0)

    def m2(self) -> int:
        """B -> A, after B's recurrence: the piece's final state and convolution window, and B's checkpoint."""
        return self.state_bytes + self.conv_bytes + (self.state_bytes + self.conv_bytes if self.ckpt_side == 1 else 0)


def kda_plan(T: int, m: int, ckpt: int = 0, heads: int = 96, dk: int = 128, channels: int = 3 * 96 * 128) -> KdaPlan:
    return KdaPlan(T, m, int(ckpt), heads * dk * dk * 4, CONV_ROWS * channels * 4)


# -------------------------------------------------------------------------------- vLLM metadata for a station's rows
def indexer_rows_meta(imeta, a: int, b: int):
    """The sparse indexer's metadata (DeepseekV32IndexerMetadata of a prompt step with one request and no decode rows)
    for the station's query rows [a, b): every prefill sub-chunk of the whole plan intersected with [a, b), its row
    bounds (cu_seqlen_ks / ke) sliced to those rows, its rows renumbered from the station's first row (the station's
    query and top-k rows are compact: row a is row 0), the station's first one gathering the keys. The keys (block
    table, the gathered extent) are the whole request's: each row scores the same keys as in the whole call."""
    pf = imeta.prefill
    if pf is None or imeta.num_decode_tokens or imeta.num_decodes:
        raise ValueError("indexer_rows_meta: a prompt step without decode rows")
    chunks, first = [], True
    for c in pf.chunks:
        lo, hi = max(int(c.token_start), a), min(int(c.token_end), b)
        if lo >= hi:
            continue
        i0, i1 = lo - int(c.token_start), hi - int(c.token_start)
        chunks.append(dataclasses.replace(c, cu_seqlen_ks=c.cu_seqlen_ks[i0:i1], cu_seqlen_ke=c.cu_seqlen_ke[i0:i1],
                                          token_start=lo - a, token_end=hi - a, skip_kv_gather=not first))
        first = False
    return dataclasses.replace(imeta, prefill=dataclasses.replace(pf, chunks=chunks), num_prefill_tokens=b - a)


def mla_rows_meta(md, a: int, b: int):
    """The sparse MLA layer's metadata for the station's query rows [a, b) (as rowslice.run_slices makes a slice's):
    num_actual_tokens b - a, no decode rows, req_id_per_token of those rows. The impl reads top-k row t of the model's
    buffer for query row t: the station's rows are compact there (indexer_rows_meta)."""
    m = copy.copy(md)
    m.num_actual_tokens = b - a
    m.num_decode_tokens = 0
    m.req_id_per_token = md.req_id_per_token[a:b]
    return m


class _Swap:
    """A forward-context dict entry replaced for the duration of a call (the indexer op reads its metadata there)."""

    def __init__(self, d: dict, key, value):
        self.d, self.key, self.value = d, key, value

    def __enter__(self):
        self.old = self.d[self.key]
        self.d[self.key] = self.value
        return self

    def __exit__(self, *exc):
        self.d[self.key] = self.old


# -------------------------------------------------------------------------- a sparse layer on a station's own rows
def dsa_rows(w, positions, hidden_states, a: int, b: int, out=None):
    """dsa_attn's rows through o_proj -> [b - a, 7168] (into `out` when given: a view of the Y buffer)."""
    attn = dsa_attn(w, positions, hidden_states, a, b)
    if out is None:
        return w.o_proj(attn)[0]
    out.copy_(w.o_proj(attn)[0])
    return out


def dsa_attn(w, positions, hidden_states, a: int, b: int):
    """vLLM's MultiHeadLatentAttentionWrapper.forward (unpacked, q LoRA, NoPE, sparse, output gate: what a prompt
    piece runs) with the query side on the station's rows [a, b) and the key side on every row -> the gated attention
    rows [b - a, heads x 128], o_proj's input. Line for line against mla.py's forward:
      every row: fused_qkv_a_proj, kv_a_layernorm, the indexer's key projection (wkv_index), its key insert (and the -1
                 fill of the top-k rows), the MLA cache insert
      own rows:  q_a_layernorm, q_b_proj, wq_index, the index query's quantization and the scoring and top-k of the
                 own rows (their sub-chunks of the whole plan), the sparse attention (forward_impl: W_UK, FP8 query,
                 the kernel, W_UV; K31_DSA_ROW_SLICE slices it as usual), g_proj, the gate, o_proj
    Every own-row kernel runs as in the whole call, on fewer rows; the units say which give the same bits."""
    from vllm.forward_context import get_forward_context
    fc = get_forward_context()
    am = fc.attn_metadata
    ix, layer = w.indexer, w.mla_attn
    T = hidden_states.shape[0]
    qkv_lora = w.fused_qkv_a_proj(hidden_states)[0]
    q_c, kv_lora = qkv_lora.split([w.q_lora_rank, w.kv_lora_rank + w.qk_rope_head_dim], dim=-1)
    kv_c, k_pe = kv_lora.split([w.kv_lora_rank, w.qk_rope_head_dim], dim=-1)
    q_c = w.q_a_layernorm(q_c[a:b])
    kv_c_normed = w.kv_a_layernorm(kv_c)
    k_pe = k_pe.unsqueeze(1)
    q = w.q_b_proj(q_c)[0].view(-1, w.num_heads, w.qk_head_dim)
    # KimiK3DSAIndexer.forward (fused key insert, no rope, no ShardQ): the query of the own rows, every row's key
    index_q = ix.wq_index(q_c)[0].view(-1, ix.index_num_heads, ix.index_head_dim)
    index_k, index_weights = ix.wkv_index(hidden_states)[0].split([ix.index_head_dim, ix.index_num_heads], dim=-1)
    ix._fused_k_insert(index_k, T)
    with _Swap(am, ix.k_cache.prefix, indexer_rows_meta(am[ix.k_cache.prefix], a, b)):
        ix.score(hidden_states[a:b], index_q, index_weights[a:b], None)
    layer.impl.record_logical_topk_ready()
    # MLAAttention.forward: the cache insert of every row, then forward_impl on the own rows
    md = am[layer.layer_name]
    layer.update_kv_cache(kv_c_normed, k_pe, layer.kv_cache, fc.slot_mapping.get(layer.layer_name), md,
                          layer.kv_cache_dtype, layer._k_scale)
    attn = q.new_empty((b - a, w.num_heads * w.v_head_dim))
    layer.forward_impl(q, kv_c_normed[a:b], k_pe[a:b], layer.kv_cache, mla_rows_meta(md, a, b), output=attn)
    return attn * w.g_proj(hidden_states[a:b])[0].sigmoid()


# =================================================================================================== the engine
# bind() (hook.py, after load_model and dsa_fused.bind) gives every target DSA wrapper an instance forward and every
# KDA layer its index; patch_kda() (hook.py's _patch_kda) wraps KimiK3DeltaAttention.forward. A split step's layers
# then run dsa_layer / kda_layer: the station's rows, o_proj into Y block by block (each block posted as written), the
# peer's blocks awaited and checked, Y returned (a copy for the AttnRes block-write layers, whose output the later
# layers update in place as their prefix sum). Everything else takes the previous forward.
_E: dict = {"ls": None, "log": None, "first_moe": None, "fwd": 0, "n": {"dsa": 0, "kda": 0, "pieces": 0},
            "said": set(), "const": {}, "refused": {}, "conv": {}}
_C: dict = {"key": None, "am": None}          # this forward's decisions (dsa / kda / begun), see _forward_state
_UNSET = object()


def _say(key, msg: str) -> None:
    if key not in _E["said"] and _E["log"] is not None:
        _E["said"].add(key)
        _E["log"](f"K31_PROMPT_ROWS_SPLIT: {msg}")


def _no(kind: str, why: str, msg: str = None):
    """A prompt-size forward's kind of layers keeps today's forward: counted by reason (the lockstep's line shows the
    counts), the first of each reason logged."""
    k = f"{kind}: {why}"
    _E["refused"][k] = _E["refused"].get(k, 0) + 1
    if msg is not None:
        _say(k, msg)
    return None


def new_forward() -> None:
    """hook.py, before every forward (execute_model): this forward's decisions are made afresh."""
    _E["fwd"] += 1


def _capturing() -> bool:
    import torch
    if not torch.cuda.is_available():                    # (CPU tests)
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        return BreakableCUDAGraphCapture.current() is not None
    except Exception:                                    # noqa: BLE001
        return False


def _lockstep():
    """The LockStep when this forward runs the lockstep with the rows region, else None."""
    get = _E["ls"]
    ls = get() if get is not None else None
    if ls is None or getattr(ls, "rows", None) is None or not ls.serving:
        return None
    return ls


def _forward_state(am) -> dict:
    """This forward's decisions: kept while the forward counter (new_forward) and the forward context's metadata
    object are the same (the cached dict holds the metadata, so its identity cannot be reused meanwhile)."""
    if _C["key"] != _E["fwd"] or _C["am"] is not am:
        _C.clear()
        _C.update(key=_E["fwd"], am=am, dsa=_UNSET, kda=_UNSET, begun=False)
    return _C


def _begin(ls, idx: int) -> None:
    """A forward's first split layer: if it comes before the forward's first MoE exchange, the lockstep's forward
    counter advances here (LockStep.begin_rows), so this layer's messages carry the forward's own number."""
    st = _C
    if st.get("begun"):
        return
    st["begun"] = True
    first = _E["first_moe"] if _E["first_moe"] is not None else (ls.layers[0] if ls.layers else None)
    if first is None or idx <= first:
        ls.begin_rows()
    _E["n"]["pieces"] += 1


def _const(values, dtype):
    """A small device tensor of these values, made with fill kernels (no host copy, no wait) and kept."""
    import torch
    key = (tuple(values), dtype)
    t = _E["const"].get(key)
    if t is None:
        if len(_E["const"]) > 512:
            _E["const"].clear()
        t = torch.empty(len(values), dtype=dtype, device="cuda")
        for i, v in enumerate(values):
            t[i].fill_(v)
        _E["const"][key] = t
    return t


def _mtag(ls, idx: int, tag: int) -> int:
    """The tag a mismatch in this layer's rows reports in status [7]: its MoE layer's prompt tag (the one its MoE
    exchange would report), else the rows' own."""
    j = ls.j.get(idx) if hasattr(ls, "j") else None
    return 128 + j + 1 if j is not None and j < 127 else tag


# ------------------------------------------------------------------------------------------- the kernels' keys
def i8_key(iw, M: int) -> tuple:
    """What w8i.I8W.__call__ runs for an eager call of M rows (no out dtype change): the GEMV launches, big_m, or
    bigm.py's (impl, config) by its table."""
    from . import flags
    big = flags.num("K31_I8_BIG_M", 16) or 1 << 30
    if M <= big:
        return ("gemv",)
    impl = flags.get("K31_I8_BIG_M_KERNEL", "0")
    if impl in ("", "0", "off"):
        return ("big_m",)
    from . import bigm
    i, cfg = bigm.choice("i8", iw.N, iw.K, M, impl)
    return ("bigm", i, tuple(cfg) if cfg else None)


def lin_key(lin, M: int):
    """The kernel (and config) the engine runs for a prompt-size call of M rows of the linear `lin`; one key for
    formats whose kernels compute a row the same way at any row count (the units: CUTLASS FP8 blocks, DeepGEMM FP8 x
    FP4, vLLM's FP8 block linear)."""
    i8 = getattr(lin, "_k31_i8", None)
    if i8 is not None:
        return ("i8",) + i8_key(i8[0], M)
    w8 = getattr(lin, "_k31_w8", None)
    if w8 is not None:
        from . import w8a16
        q = w8[0]
        if not isinstance(q, w8a16.MarlinW) and hasattr(q, "shape"):
            impl = w8a16._big_m(M, int(q.shape[1]))
            if not impl:
                return ("w8", "tiles")                           # 64-row tiles, no split: any row count alike
            from . import bigm
            i, cfg = bigm.choice("w8", int(q.shape[0]), int(q.shape[1]), M, impl)
            return ("w8", i, tuple(cfg) if cfg else None)
        return ("w8", "marlin", M)                               # (not reasoned about: never alike across counts)
    return ("same",)


def _same_kernels(lins, T: int, sizes) -> str | None:
    """None if every linear runs the whole call's kernel at each of the sizes, else which one does not."""
    for name, lin in lins:
        if lin is None:
            continue
        want = lin_key(lin, T)
        for n in sizes:
            k = lin_key(lin, n)
            if k != want:
                return f"{name}: {k} at {n} rows, {want} at {T}"
    return None


# ----------------------------------------------------------------------------------------------- the decisions
def _plan_dsa(w, hidden_states, am):
    """(T, m, Y blocks a station) if this forward's sparse layers are split, else None (reasons logged once)."""
    from vllm.v1.attention.backends.mla import indexer as v32_indexer
    if "dsa" not in KINDS:
        return None
    ls = _lockstep()
    if ls is None:
        return _no("dsa", "not in the lockstep")
    if _capturing() or not isinstance(am, dict):
        return _no("dsa", "a graph capture")
    T = int(hidden_states.shape[0])
    if T < MIN_ROWS or T > ls.rows.cap or hidden_states.dim() != 2:
        return _no("dsa", "rows", f"a piece of {T} rows keeps today's forward (from {MIN_ROWS} to {ls.rows.cap} rows split)")
    ix, layer = w.indexer, w.mla_attn
    why = None
    if w.q_lora_rank is None or getattr(w, "fuse_qkv_rmsnorm", False) or w.rotary_emb is not None or \
            not w.is_sparse or ix is None or getattr(w, "skip_topk", False) or getattr(w, "dcp_q_replicate", False) or \
            w.g_proj is None:
        why = "a sparse layer of another form (q LoRA, NoPE, the output gate, the indexer)"
    elif not getattr(ix, "use_fused_k_insert", False) or getattr(ix, "shardq_layer_name", "") or \
            getattr(ix, "use_pcp", False) or getattr(ix, "dcp_world_size", 1) != 1:
        why = "an indexer without the fused key insert, or with ShardQ / PCP / DCP"
    if why:
        return _no("dsa", "form", f"the sparse layers keep today's forward: {why}")
    md, imeta = am.get(layer.layer_name), am.get(ix.k_cache.prefix)
    if md is None or not isinstance(imeta, v32_indexer.DeepseekV32IndexerMetadata) or imeta.prefill is None:
        return _no("dsa", "no prompt metadata")
    if int(getattr(md, "num_actual_tokens", -1)) != T or int(getattr(md, "num_decode_tokens", -1)) != 0 or \
            int(getattr(md, "num_prefills", -1)) != 1 or imeta.num_decode_tokens or imeta.num_decodes:
        return _no("dsa", "not one prompt alone", f"a {T}-row step with decode rows or several prompts keeps today's "
                                                  f"forward (num_prefills {getattr(md, 'num_prefills', '?')}, decode "
                                                  f"rows {getattr(md, 'num_decode_tokens', '?')})")
    impl = layer.impl
    use_mha = getattr(layer, "_use_sparse_mha", None)
    if not getattr(impl, "is_sparse", False) or getattr(impl, "dcp_world_size", 1) != 1 or \
            getattr(layer, "use_pcp", False) or getattr(layer, "use_shardq", False) or \
            getattr(layer, "hisparse_cache", None) is not None or getattr(md, "shardq", None) is not None or \
            use_mha is None or use_mha(md) or getattr(getattr(md, "prefill", None), "use_dense_mha", False):
        return _no("dsa", "dense MHA")                   # (dense or masked MHA: short contexts)
    chunks = imeta.prefill.chunks
    if not chunks or int(chunks[0].token_start) != 0 or int(chunks[-1].token_end) != T:
        return _no("dsa", "the indexer's plan", f"a {T}-row piece's indexer plan does not cover its rows from 0: "
                                                f"today's forward")
    nr = int(getattr(ls, "n_ranks", 2))
    starts = [int(c.token_start) for c in chunks] if (nr == 2 and DSA_CUT == "boundary") else None
    parts = split_parts(T, nr, starts=starts)
    if parts is None:
        return _no("dsa", "parts", f"a {T}-row piece across {nr} ranks: a part under {MIN_PART} rows, today's forward")
    nb = n_blocks_parts(parts)
    part_sizes = [b - a for a, b in parts]
    blocks = [b - a for pa, pb in parts for a, b in y_blocks(pa, pb, nb)]
    bad = _same_kernels([("q_b_proj", w.q_b_proj)], T, part_sizes) or _same_kernels([("o_proj", w.o_proj)], T, blocks)
    if bad:
        return _no("dsa", "a GEMM's kernel at a part's rows", f"a {T}-row piece's sparse layers keep today's forward: "
                                                               f"{bad} (logged once)")
    return (T, parts[0][1], nb) if nr == 2 else (T, parts, nb)


def _kda_md(layer, am, T):
    md = am.get(layer.prefix) if isinstance(am, dict) else None
    if md is None or not hasattr(md, "non_spec_state_indices_tensor"):
        return None
    if int(getattr(md, "num_prefills", -1)) != 1 or int(getattr(md, "num_decodes", -1)) != 0 or \
            int(getattr(md, "num_spec_decodes", -1)) != 0 or int(getattr(md, "num_actual_tokens", -1)) != T or \
            getattr(md, "checkpoint", None) is not None or md.has_initial_state is None or \
            md.non_spec_query_start_loc is None or md.non_spec_state_indices_tensor is None:
        return None
    return md


def _plan_kda(layer, hidden_states, am):
    """(T, m, Y blocks a station) if this forward's KDA layers are split, else None. Not with a prefix-cache
    checkpoint inside the piece (vLLM's FlashKDA exporter: one checkpoint a call; A's call carries the one at m - 64)."""
    if "kda" not in KINDS:
        return None
    ls = _lockstep()
    if ls is None:
        return _no("kda", "not in the lockstep")
    if _capturing() or not isinstance(am, dict):
        return _no("kda", "a graph capture")
    T = int(hidden_states.shape[0])
    if T < MIN_ROWS or T > ls.rows.cap or hidden_states.dim() != 2:
        return _no("kda", "rows", f"a piece of {T} rows keeps today's forward (from {MIN_ROWS} to {ls.rows.cap} rows split)")
    if getattr(layer, "kda_prefill_backend", "") != "flashkda" or getattr(layer, "_flashkda_buffer_specs", None) is None \
            or getattr(layer, "tp_size", 1) != 1 or getattr(layer, "gemm_rs_ar", None) is not None:
        return _no("kda", "form", "the KDA layers keep today's forward: not FlashKDA's prefill on one GPU")
    md = am.get(layer.prefix)
    if md is not None and getattr(md, "checkpoint", None) is not None:
        return _no("kda", "a prefix-cache checkpoint inside the piece", f"a {T}-row piece with a prefix-cache "
                                                                         f"checkpoint inside it: its KDA layers keep "
                                                                         f"today's forward (logged once)")
    if _kda_md(layer, am, T) is None:
        return _no("kda", "not one prompt alone")
    sb, cb = _kda_bytes(layer)
    if sb > KDA_STATE_BYTES or cb > KDA_CONV_BYTES:
        return _no("kda", "state size", f"the KDA layers keep today's forward: a state of {sb} B / window of {cb} B "
                                         f"(the messages hold {KDA_STATE_BYTES} / {KDA_CONV_BYTES})")
    if KDA_SIZES is not None and T not in KDA_SIZES:
        return _no("kda", "a piece size the sweep did not pass", f"a {T}-row piece is not among "
                                                                   f"K31_PROMPT_ROWS_KDA_SIZES: its KDA layers keep "
                                                                   f"today's forward (logged once)")
    if T % KDA_CHUNK:                                    # (UR5 12-13: equal at 8,192 / 16,384 rows, but at 5,000 two of
        return _no("kda", "a piece not on 64 rows",      # B's rows differ, with either convolution: FlashKDA's last,
                   f"a {T}-row piece is not a multiple of {KDA_CHUNK} rows: its KDA layers keep today's forward (UR5: "
                   f"a partial last chunk gives two of B's rows other bits; every prompt piece of 2,048+ rows in window "
                   f"RS was a multiple of 64)")       # partial chunk; vLLM's prompt pieces end on 64 but the last tail)
    try:
        m = kda_split_cut(T)
    except ValueError:
        return _no("kda", "parts")
    if m < MIN_PART or T - m < MIN_PART or m - KDA_LEAD - CONV_ROWS < 0:
        return _no("kda", "parts", f"a {T}-row piece cut at {m}: a part under {MIN_PART} rows, today's forward")
    nb = n_blocks(T, m)
    blocks = [b - a for a, b in y_blocks(0, m, nb) + y_blocks(m, T, nb)]
    bad = _same_kernels([("in_proj", layer.in_proj_qkvgfab), ("f_b_proj", layer.f_b_proj)], T,
                        [m, T - m + KDA_LEAD + CONV_ROWS, T - m + KDA_LEAD]) or \
        _same_kernels([("o_proj", layer.o_proj)], T, blocks)
    if bad:
        return _no("kda", "a GEMM's kernel at a part's rows", f"a {T}-row piece's KDA layers keep today's forward: "
                                                               f"{bad} (logged once)")
    if _conv_mode(layer) is None:
        return _no("kda", "convolution", "the KDA layers keep today's forward: neither of vLLM's prefill convolutions")
    return T, m, nb


def _conv_mode(layer):
    """Which of vLLM's prefill convolutions the layer's whole call runs (_forward: the packed one where
    packed_causal_conv1d_supported takes the rows, the conv state and the taps; else _prefill_conv's three calls of
    causal_conv1d_fn): "packed" or "three" (kept per layer; its state's dtype and strides do not change)."""
    mode = getattr(layer, "_k31_rows_conv", None)
    if mode is None:
        import torch
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        from vllm.models.kimi_k3.nvidia.ops.kda_conv import packed_causal_conv1d_supported
        conv_state = layer.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        w = layer.conv1d.weight
        conv_w = w.view(w.size(0), w.size(2))
        P = layer.local_projection_size
        x = torch.empty((1, 3 * P), dtype=torch.bfloat16, device=w.device)       # (the rows' dtype and layout)
        mode = layer._k31_rows_conv = "packed" if packed_causal_conv1d_supported(x, conv_w, conv_state, P) else "three"
        _say(("conv", mode), f"the KDA layers' convolution: {'the packed one' if mode == 'packed' else 'causal_conv1d_fn x 3'}"
                             f" ({str(conv_state.dtype).replace('torch.', '')} states), as vLLM's prefill runs it")
    return mode


def _conv_meta(n: int):
    """causal_conv1d_fn's metadata for one request of n rows (vLLM's builder's, from a host query_start_loc: the
    kernel's program map without a wait for the GPU), kept per n."""
    meta = _E["conv"].get(n)
    if meta is None:
        import types
        import torch
        from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
        if len(_E["conv"]) > 64:
            _E["conv"].clear()
        nd, bp, tp = compute_causal_conv1d_metadata(torch.tensor([0, n], dtype=torch.int32),
                                                    device=torch.device("cuda", torch.cuda.current_device()))
        meta = _E["conv"][n] = types.SimpleNamespace(nums_dict=nd, batch_ptr=bp, token_chunk_offset_ptr=tp)
    return meta


def _kda_bytes(layer) -> tuple:
    """(a recurrent state's bytes as FlashKDA writes it, the convolution window's bytes that cross). The window is the
    slot's first CONV_ROWS columns, the only ones vLLM's prefill convolution reads and writes: a slot keeps 3 + the
    drafts' columns (MambaStateShapeCalculator.kda_state_shape's num_spec: 7 with 4 drafts), and the speculative ones
    stay as each station has them, as the whole call leaves them (window RS3 refused every KDA split over the whole
    slot's 516,096 B)."""
    spec = layer._flashkda_buffer_specs[1]                # ((N, H, D, D), the state dtype): FlashKDA's final state
    import torch
    n = 1
    for s in spec[0][1:]:
        n *= int(s)
    conv = layer.kv_cache[0]
    return (n * torch.empty((), dtype=spec[1]).element_size(),
            3 * layer.local_projection_size * CONV_ROWS * conv.element_size())


def _decide(kind: str, mod, hidden_states, am):
    st = _forward_state(am)
    if st[kind] is _UNSET:
        st[kind] = _plan_dsa(mod, hidden_states, am) if kind == "dsa" else _plan_kda(mod, hidden_states, am)
    p = st[kind]
    if p is not None and p[0] != int(hidden_states.shape[0]):
        return None
    return p


# ------------------------------------------------------------------------------------------------ o_proj into Y
def o_into(lin, x, Y, r0: int, blocks, send) -> None:
    """lin(x) [n, 7168] into Y's rows [r0, r0 + n), block by block (blocks: absolute rows [(b0, b1), ...]), send(i)
    right after block i's rows are enqueued. An int8 o_proj on bigm.py's "unpack" path for every block unpacks its
    codes once (bigm.i8_rows_into: each block's rows get the bits of its own call); else each block is its own call
    (the plan checked that each takes the whole call's kernel)."""
    spans = [(b0 - r0, b1 - r0) for b0, b1 in blocks]
    i8 = getattr(lin, "_k31_i8", None)
    if i8 is not None and getattr(lin, "bias", None) is None and getattr(lin, "_k31_v65", None) is None:
        iw = i8[0]
        keys = {i8_key(iw, hi - lo) for lo, hi in spans}
        if len(keys) == 1 and next(iter(keys))[:2] == ("bigm", "unpack"):
            from . import bigm
            bigm.i8_rows_into(x, iw, Y[r0:r0 + x.shape[0]], spans, after=send)
            return
        for i, (lo, hi) in enumerate(spans):
            iw(x[lo:hi], out=Y[r0 + lo:r0 + hi])
            send(i)
        return
    for i, (lo, hi) in enumerate(spans):
        Y[r0 + lo:r0 + hi].copy_(lin(x[lo:hi])[0])
        send(i)


def n_blocks(T: int, m: int) -> int:
    """Y blocks per station for a piece of T rows cut at m: K31_PROMPT_ROWS_BLOCKS, fewer where a block would have
    fewer than 512 rows (both stations alike)."""
    return max(1, min(BLOCKS, min(m, T - m) // MIN_BLOCK))


def _exchange(ls, idx: int, kda: bool, T: int, m_or_parts, nb: int, fill) -> "torch.Tensor":  # noqa: F821
    """A split layer's Y: fill(Y, a, b, blocks, send) computes this station's rows [a, b) into Y and calls send(i)
    after each of its blocks; then all peers' blocks are awaited (and checked). -> Y [T, 7168]."""
    from . import lockstep
    rx = ls.rows
    me = ls.me
    parity = idx & 1
    tag = y_tag(idx, kda)
    bound = lockstep._bound()
    Y = rx.y(parity, T)
    if isinstance(m_or_parts, int):
        a, b = part(me, T, m_or_parts)
        pa, pb = part(1 - me, T, m_or_parts)
        mine = y_blocks(a, b, nb)
        fill(Y, a, b, mine, lambda i: rx.send_rows(parity, i, mine[i][0], mine[i][1], tag, bound))
        rx.wait_rows(parity, y_blocks(pa, pb, nb), tag, _mtag(ls, idx, tag), bound, CKSUM)
        return Y
    parts = m_or_parts
    blocks_by_rank = {r: y_blocks(pa, pb, nb) for r, (pa, pb) in enumerate(parts)}
    a, b = parts[me]
    mine = blocks_by_rank[me]
    fill(Y, a, b, mine, lambda i: rx.send_rows(parity, i, mine[i][0], mine[i][1], tag, bound))
    rx.wait_and_check(parity, blocks_by_rank, tag, _mtag(ls, idx, tag), bound, CKSUM)
    return Y


# ----------------------------------------------------------------------------------------------- sparse layers
def dsa_layer(w, positions, hidden_states, T: int, m_or_parts, nb: int, idx: int, fresh: bool):
    """A split sparse layer: this station's rows of the wrapper's forward, peers' rows from Y -> [T, 7168]."""
    ls = _lockstep()
    _begin(ls, idx)

    def fill(Y, a, b, blocks, send):
        o_into(w.o_proj, dsa_attn(w, positions, hidden_states, a, b), Y, a, blocks, send)
    Y = _exchange(ls, idx, False, T, m_or_parts, nb, fill)
    _E["n"]["dsa"] += 1
    return Y.clone() if fresh else Y


def _dsa_forward(w, prev):
    def forward(positions, hidden_states, llama_4_scaling=None, skip_o_proj=False):
        meta = getattr(w, "_k31_rows", None)            # (decode calls: one comparison, then the previous forward)
        if meta is not None and hidden_states.shape[0] >= MIN_ROWS and llama_4_scaling is None and not skip_o_proj:
            from vllm.forward_context import get_forward_context
            p = _decide("dsa", w, hidden_states, get_forward_context().attn_metadata)
            if p is not None:
                return dsa_layer(w, positions, hidden_states, p[0], p[1], p[2], meta[0], meta[1])
        return prev(positions, hidden_states, llama_4_scaling, skip_o_proj)
    forward._k31_rows = True
    return forward


# --------------------------------------------------------------------------------------------------- KDA layers
def kda_layer(layer, hidden_states, T: int, m: int, nb: int, idx: int, fresh: bool):
    """A split KDA layer (vLLM's KimiK3DeltaAttention.forward and _forward's prefill branch for one request, FlashKDA,
    the packed convolution), this station's rows:
      A [0, m):  in_proj, f_b_proj, the convolution from the request's window, FlashKDA from its state with a
                 checkpoint at m - 64 into M1 (sent), the gated norm, o_proj into Y; then the peer's rows, and M2: the
                 piece's last state and window into the request's slots
      B [m, T):  in_proj of rows [m - 67, T), f_b_proj and the convolution of rows [m - 64, T) from the window of rows
                 m - 67 .. m - 65 (its own rows, in the state's dtype), FlashKDA from M1 (A's state at m - 64) with its last
                 state into M2, the slots, M2 sent (the state and the window the convolution left), the gated norm of
                 rows [m, T), o_proj into Y; then the peer's rows
    Both stations end the piece with the whole call's slots; the rows from the cut on are the whole call's (UR3)."""
    import torch
    from einops import rearrange
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states
    from vllm.models.kimi_k3.nvidia.kda import _flashkda_prefill
    from vllm.models.kimi_k3.nvidia.ops.kda_conv import packed_causal_conv1d_fn
    from vllm.v1.worker.workspace import current_workspace_manager
    from . import lockstep, rowsx
    ls = _lockstep()
    _begin(ls, idx)
    rx = ls.rows
    me = ls.me
    md = _kda_md(layer, get_forward_context().attn_metadata, T)
    tag = y_tag(idx, True)
    mtag = _mtag(ls, idx, tag)
    bound = lockstep._bound()
    P, D, H = layer.local_projection_size, layer.head_dim, layer.local_num_heads
    conv_raw, rec = layer.kv_cache[:2]
    conv = conv_raw if is_conv_state_dim_first() else conv_raw.transpose(-1, -2)
    win = conv[..., :CONV_ROWS]                          # (the window the prefill reads and writes; [lines, channels, 3])
    channels = 3 * layer.local_projection_size
    cw = layer.conv1d.weight.view(layer.conv1d.weight.size(0), layer.conv1d.weight.size(2))
    slot = md.non_spec_state_indices_tensor[:1]
    slot64 = slot.long()
    sdt = layer._flashkda_buffer_specs[1][1]
    sb, cb = _kda_bytes(layer)
    lead = KDA_LEAD
    r0 = 0 if me == 0 else m - lead - CONV_ROWS
    r1 = m if me == 0 else T
    proj = layer.in_proj_qkvgfab(hidden_states[r0:r1])[0]
    sizes = [3 * P, P, D, H] + ([layer.in_proj_padding] if layer.in_proj_padding else [])
    mixed, g_st, f_a, beta = proj.split(sizes, dim=-1)[:4]
    if me == 1:                                          # the window: the rows before B's start, its own, in the state's
        win[slot64] = mixed[:CONV_ROWS].to(conv.dtype).t().unsqueeze(0)            # dtype (the other columns untouched)
        mixed, g_st, f_a, beta = mixed[CONV_ROWS:], g_st[CONV_ROWS:], f_a[CONV_ROWS:], beta[CONV_ROWS:]
    n = mixed.shape[0]                                   # A: m rows; B: T - m + 64
    g1 = rearrange(layer.f_b_proj(f_a)[0], "n (h d) -> 1 n h d", d=D)
    qsl = _const([0, n], torch.int32)
    hs = md.has_initial_state if me == 0 else _const([True], torch.bool)
    if _conv_mode(layer) == "packed":                    # (vLLM's two prefill convolutions, as its _forward picks)
        q, k, v = packed_causal_conv1d_fn(mixed, cw, None, conv, qsl, slot, hs, P).unbind(0)
    else:                                                # _prefill_conv: q, k, v apart, with this call's metadata
        meta = _conv_meta(n)
        q, k, v = (causal_conv1d_fn(x_.transpose(0, 1), w_, None, activation="silu", conv_states=s_,
                                    has_initial_state=hs, cache_indices=slot, query_start_loc=qsl,
                                    metadata=meta).transpose(0, 1)
                   for x_, w_, s_ in zip(mixed.split(P, dim=-1), cw.split(P, dim=0), conv.split(P, dim=-2)))
    q, k, v = (rearrange(t, "n (h d) -> 1 n h d", d=D) for t in (q, k, v))
    _, fin_ws, _, ws = current_workspace_manager().get_simultaneous(*layer._flashkda_buffer_specs)
    out = torch.empty((1, n, H, D), dtype=hidden_states.dtype, device=hidden_states.device)
    beta = beta.unsqueeze(0)
    if me == 0:
        init = gather_initial_states(rec, slot, hs)
        ck = rx.msg_view(rowsx.M1, False, 0, (1, H, D, D), sdt)
        _flashkda_prefill(q, k, v, g1, beta, layer.A_log, layer.dt_bias, layer.gate_lower_bound, init, qsl, out,
                          fin_ws[:1], ws, checkpoint_state=ck, checkpoint_offsets=_const([m - lead], torch.int32))
        rx.send_msg(rowsx.M1, sb, tag, bound)
        o_rows, g2 = out, g_st
    else:
        rx.wait_msg(rowsx.M1, sb, tag, mtag, bound, CKSUM)
        init = rx.msg_view(rowsx.M1, True, 0, (1, H, D, D), sdt)
        fin = rx.msg_view(rowsx.M2, False, 0, (1, H, D, D), sdt)
        _flashkda_prefill(q, k, v, g1, beta, layer.A_log, layer.dt_bias, layer.gate_lower_bound, init, qsl, out, fin,
                          ws)
        rec[slot] = fin.to(rec.dtype)                    # (vLLM: recurrent_state[indices] = last.to(its dtype))
        rx.msg_view(rowsx.M2, False, sb, (channels, CONV_ROWS), conv.dtype).copy_(win[slot64][0])
        rx.send_msg(rowsx.M2, sb + cb, tag, bound)
        o_rows, g2 = out[:, lead:], g_st[lead:]
    rows = o_rows.shape[1]
    normed = layer.o_norm(o_rows, rearrange(g2, "... (h d) -> ... h d", d=D))
    x = normed.reshape(rows, H * D)

    def fill(Y, a, b, blocks, send):
        o_into(layer.o_proj, x, Y, a, blocks, send)
    Y = _exchange(ls, idx, True, T, m, nb, fill)
    if me == 0:                                          # the piece's last state and window (M2) into the slots
        rx.wait_msg(rowsx.M2, sb + cb, tag, mtag, bound, CKSUM)
        rec[slot] = rx.msg_view(rowsx.M2, True, 0, (1, H, D, D), sdt).to(rec.dtype)
        win[slot64] = rx.msg_view(rowsx.M2, True, sb, (1, channels, CONV_ROWS), conv.dtype)
    _E["n"]["kda"] += 1
    return Y.clone() if fresh else Y


def patch_kda(module) -> None:
    """vllm.models.kimi_k3.nvidia.kda: KimiK3DeltaAttention.forward, outermost (after kdacore's): a split step's
    bound layers run kda_layer, everything else the previous forward."""
    if not KINDS or "kda" not in KINDS:
        return
    cls = module.KimiK3DeltaAttention
    prev = cls.forward
    if getattr(prev, "_k31_rows", False):
        return

    def forward(self, hidden_states, positions):
        meta = getattr(self, "_k31_rows", None)         # (decode calls: one comparison, then the previous forward)
        if meta is not None and hidden_states.shape[0] >= MIN_ROWS:
            from vllm.forward_context import get_forward_context
            p = _decide("kda", self, hidden_states, get_forward_context().attn_metadata)
            if p is not None:
                return kda_layer(self, hidden_states, p[0], p[1], p[2], meta[0], meta[1])
        return prev(self, hidden_states, positions)
    forward._k31_rows = True
    cls.forward = forward


# --------------------------------------------------------------------------------------------------------- bind
def bind(model, get_ls, log) -> int:
    """After load_model (and dsa_fused.bind): the target's decoder layers' attention gets its index and whether its
    output must be a copy (AttnRes block-write layers, or no AttnRes); every DSA wrapper an instance forward. get_ls:
    the forward's LockStep or None (hook._ls). -> the layers bound."""
    import types  # noqa: F401
    if not KINDS:
        return 0
    _E["ls"], _E["log"] = get_ls, log
    n = {"dsa": 0, "kda": 0}
    for _, dl in model.named_modules():
        if type(dl).__name__ != "KimiDecoderLayer":
            continue
        idx = getattr(dl, "layer_idx", None)
        att = getattr(dl, "self_attn", None)
        if idx is None or att is None:
            continue
        fresh = not getattr(dl, "use_attn_res", False) or bool(getattr(dl, "is_block_write_layer", False))
        kind = type(att).__name__
        if kind == "KimiK3DSAAttention" and "dsa" in KINDS and getattr(att, "mla_attn", None) is not None \
                and getattr(att, "_packed", None) is None:
            w = att.mla_attn
            w._k31_rows = (int(idx), fresh)
            if not getattr(w.forward, "_k31_rows", False):
                w.forward = _dsa_forward(w, w.forward)
            n["dsa"] += 1
        elif kind == "KimiK3DeltaAttention" and "kda" in KINDS:
            att._k31_rows = (int(idx), fresh)
            n["kda"] += 1
    log(f"K31_PROMPT_ROWS_SPLIT={SPLIT}: a prompt piece's attention by rows (docs/prompt-rows.md) in {n['dsa']} sparse "
        f"and {n['kda']} KDA layers: pieces of {MIN_ROWS}+ rows of one request alone, in the lockstep; {BLOCKS} Y "
        f"blocks a station, checksums {'on' if CKSUM else 'off'}, B's KDA recurrence from {KDA_LEAD} rows before the cut")
    return n["dsa"] + n["kda"]


def set_first_moe(idx) -> None:
    """The model's first MoE layer (the lockstep's forward counter advances at its exchange)."""
    _E["first_moe"] = None if idx is None else int(idx)


def line() -> str:
    c = _E["n"]
    r = _E["refused"]
    return (f"split pieces {c['pieces']}, sparse layers {c['dsa']}, KDA layers {c['kda']}"
            + (f"; prompt-size forwards not split: {', '.join(f'{k} {v}' for k, v in sorted(r.items()))}" if r else ""))


def counts() -> tuple:
    """What the lockstep's monitor compares to log a fresh line (LockStep._monitor)."""
    return (_E["n"]["pieces"], _E["n"]["dsa"], _E["n"]["kda"], sum(_E["refused"].values()))
