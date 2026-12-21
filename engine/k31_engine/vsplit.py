"""K31_LS_VSPLIT=1: the sampling step's LM head by vocabulary halves in the sharded lockstep (docs/between-lockstep.md,
section 2). Station A computes the logits of tokens [0, V/2), B those of [V/2, V), each from its own copy of the BF16
head, and then one of two paths gives both stations the same sampled tokens:

  G (gather)  the two halves cross whole (T x 160 KB each way) and both stations assemble the same full logits; vLLM's
              sampler then runs unchanged. Every sampling feature works (top-k, top-p, min-p, logprobs, grammar, logits
              processors, the plain sampler of steps without drafts).
  S (stats)   a verify step whose sampling needs no information across the row (no top-k / top-p / min-p, logprobs,
              custom logits processors, thinking budget, grammar...): vLLM's rejection sampler already works per
              vocabulary block (8,192 tokens for the target statistics and block verification's residual masses, 1,024
              for the resampling's Gumbel-max) and the halves fall on block boundaries, so each station computes its own
              blocks with the stock kernels and the blocks' results cross instead of the logits: exchange 1 after the
              statistics (argmax, max, sum of exponentials, and the target logit at each row's next draft token where the
              sender owns that column; the rejection kernels read only those columns), 1b after the residual masses
              (block verification), 2 after the resampling. A few KB each way.

Both stations decide the path from the same replicated state (the batch, the requests' sampling parameters), so they
take it together. Logits rows of one (a prompt's first token) and more than K31_LS_VSPLIT_ROWS keep the full head on
both stations, as before. VS1 (12-10): the half-width head gives the full head's bits for T 2-40 (cuBLAS keeps the
reduction order; at T 1 the full head splits K), so the split's logits are one station's at those T.

  K31_LS_VSPLIT=1           on (needs K31_LS). With K31_HEAD_W8=1 (and K31_W8I_DRAFT's int8 copy of the head): this
                            station's half through the int8 GEMV on its half of that copy, for up to 24 rows, with the
                            whole int8 head's bits (docs/between-streams.md 4)
  K31_LS_VSPLIT_DRAFT=1     the DSpark drafter's base logits by int8 halves too, inside its captured graph: a message of
                            their own per draft step; both stations hold the whole rows before the Markov steps
  K31_LS_VSPLIT_MODE=auto   S where it applies, else G; gather: always G
  K31_LS_VSPLIT_ROWS=64     most logits rows per step through the split
  K31_LS_VSPLIT_CORE=53     the doorbell proxy's core (the lockstep's is K31_LS_CORE); every other thread moves off it
  K31_LS_VSPLIT_FUSED=1     each of S's exchanges in one kernel (vsx.cu's k_vsx_exch: pack, ring, wait, unpack) instead
                            of two, its spans averaged in the log line (docs/between-lockstep.md 8)
  K31_LS_VSPLIT_RING=1      path G's and the drafter's messages over ring-mode channels (duolink.h): a ring reads nothing of
                            the host's and fences once, a wait leaves its fence to the kernel after it (vsx.cu's fast forms)
  K31_LS_VSPLIT_DEV         the RDMA device of its own queue pair (unset: the lockstep's, on the first cable)
  rendezvous: the lockstep's peer address, port + 1

The kernels: duo/vsx.cu (send slot, trailer and doorbell as libduolink's; the receiver spins on the trailer). The step
counter that tags the messages is the lockstep's (read only). Tests: tests/test_vsplit_cpu.py (Triton's interpreter,
two stations in two threads over TorchWire), tests/test_vsplit_gpu.py (one GB300: the protocol on the stock kernels, the
vsx kernels through the NIC's loopback, times).
"""
import ctypes
import os
import queue
import struct
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

ON = os.environ.get("K31_LS_VSPLIT", "0") == "1"
MODE = os.environ.get("K31_LS_VSPLIT_MODE", "auto")
ROWS = int(os.environ.get("K31_LS_VSPLIT_ROWS", "64") or 64)
MIN_ROWS = int(os.environ.get("K31_LS_VSPLIT_MIN_ROWS", "2") or 2)
CORE = int(os.environ.get("K31_LS_VSPLIT_CORE", "53") or 53)
DEVNAME = os.environ.get("K31_LS_VSPLIT_DEV", "")
FUSED = os.environ.get("K31_LS_VSPLIT_FUSED", "0") == "1"
DRAFT = os.environ.get("K31_LS_VSPLIT_DRAFT", "0") == "1"
VERIFY = os.environ.get("K31_VERIFY1", "0") == "3"  # the sampler's kernel sends for itself (verify1.py)
RINGS = os.environ.get("K31_LS_VSPLIT_RING", "0") == "1"
DRAFT_MLP = os.environ.get("K31_LS_DRAFT_MLP", "0") == "1"   # the drafter's MLPs by halves (mlp0.py), a tag a layer
RING = 8 if RINGS or VERIFY or DRAFT_MLP else 0    # descriptors of the ring-mode channels (0: none)
DRAFT_ROWS = 32                                    # most rows of the drafter's head through the split
I8_ROWS = 24                                       # most rows of the verify head's int8 half (more: BF16, as fast from 25 on)
GID = int(os.environ.get("K31_DUO_GID", "") or -1)               # (unset: found as the lockstep finds its own)
TIMEOUT_NS = int(float(os.environ.get("K31_LS_TIMEOUT_MS", "180000")) * 1e6)
TAG_G, TAG_S1, TAG_S1B, TAG_S2, TAG_D, TAG_M = 240, 241, 242, 243, 244, 245
MLP0 = os.environ.get("K31_LS_MLP0", "0") == "1"   # the dense layer's MLP by halves (mlp0.py)
TAG_L = (246, 247, 248, 249, 250)
TAG_V = (251, 252)                                 # K31_VERIFY1=3's two messages
# 2.0 (B, the head's last unchecked messages): between two stations path G's message carries the payload's digests
# and the sender's head input checksums by chunk, and a tail with its invalid flag (vsx.cu ring_chunks / gather_chunks:
# compared chunk by chunk where the receiver copies them), and a step whose head neither station splits (one logits
# row, more than K31_LS_VSPLIT_ROWS) exchanges a verdict word of its own (TAG_W, vsx.cu ring_chk / verdict_check, with
# verify1.cu's 48-byte trailer): a torn last message of a step is counted before its tokens are taken.
# K31_LS_VSPLIT_CHECK=0: 1.9.1's forms (no verdict, path G's 16-byte trailer); the handshake's magic says which, so
# both stations run the same
CHECK = os.environ.get("K31_LS_VSPLIT_CHECK", "1") != "0"
TAG_W = 253
TAGS = (TAG_G, TAG_S1, TAG_S1B, TAG_S2) + ((TAG_D,) if DRAFT else ()) + ((TAG_M,) if MLP0 else ()) + \
    (TAG_L if DRAFT_MLP else ()) + (TAG_V if VERIFY else ()) + ((TAG_W,) if CHECK else ())
RING_TAGS = ((TAG_G, TAG_D, TAG_M) if RINGS else ()) + TAG_L + TAG_V + ((TAG_W,) if RING else ())
TR_BYTES = 48                                      # (2.0) the verdict's trailer, K31_VERIFY1=2's path G's (vsx.cu VSX_TR)
W_BYTES = 16                                       # the verdict's payload: {rows, 0, 0, 0}
# (2.0, B192U2's +11 us) path G's checked message by chunks (vsx.cu k_vsx_ring_chunks / k_vsx_assemble_chunks): the
# payload's and the head input's sums by chunks of VSX_CH 16-byte units, carried after the payload and compared by
# chunk where the receiver copies them; the slots are sized for head inputs up to HEAD_K_MAX wide, and a station keeps
# its own head checksums for up to HCKS_CHUNKS chunks
VSX_CH = 1024
HEAD_K_MAX = 8192
HCKS_CHUNKS = 1024


def nch(units: int) -> int:
    """Chunks of VSX_CH units (vsx.cu vsx_nch)."""
    return (units + VSX_CH - 1) // VSX_CH


def trc_bytes(n: int, hunits: int) -> int:
    """Path G's checked trailer by chunks after an n-byte payload (vsx.cu vsx_trc_bytes): the payload's chunk digests,
    the head input's chunk checksums (hunits 16-byte units of its BF16 rows), then meta, mcheck, 0, seq."""
    return 16 * (nch(n // 16) + nch(hunits)) + 32


def _fault(spec: str) -> dict:
    """2.0 (B), tests only: K31_VSX_FAULT=KIND[@FORWARD][,KIND...] -> {tag: (kind, forward)}. gflip / wflip: a word of
    this station's path G message / verdict word flipped after its digest; gcks / wcks: its head checksum sent off by
    one; ginvalid / winvalid: its invalid flag set; at the lockstep forward FORWARD (every forward without @). vsx.cu
    VSX_FAULT_*; TorchWire applies them to every message of the tag."""
    kinds = {"flip": 1, "cks": 2, "invalid": 3}
    out = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        k, _, fwd = part.partition("@")
        if len(k) < 2 or k[0] not in "gw" or k[1:] not in kinds or (fwd and not fwd.lstrip("-").isdigit()):
            raise RuntimeError(f"K31_VSX_FAULT={spec!r}: KIND[@FORWARD] with KIND one of gflip, gcks, ginvalid, wflip, "
                               "wcks, winvalid (tests only)")
        out[TAG_G if k[0] == "g" else TAG_W] = (kinds[k[1:]], int(fwd) if fwd else -1)
    return out


VSX_FAULT = _fault(os.environ.get("K31_VSX_FAULT", ""))
M_BYTES = 8 * 7168 * 2                             # K31_LS_MLP0's largest message
L_BYTES = 8 * 7168 * 4 + 32                        # K31_LS_DRAFT_MLP's (FP32 rows, shi8.cu's trailer)
STATS_BLOCK, RESAMPLE_BLOCK = 8192, 1024          # rejection_sampler_utils's VOCAB_BLOCK_SIZE, RESAMPLE_BLOCK_SIZE
MAX_RANKS = 8
# "VSP1" (N = 2 wire-compatible handshake); 1.9.1 (H6) changed the sampling messages' trailer (verify1.cu TR_BYTES), so a
# station of 1.9.1 with K31_VERIFY1=3 and one before it do not connect ("VST1"); 2.0 (B) path G's checked message by
# chunks and the verdict word ("VST3", "VSP4"; "VST2" / "VSP3" were the single digest's, units only;
# K31_LS_VSPLIT_CHECK=0 keeps 1.9.1's magic and forms)
MAGIC = (0x56535433 if os.environ.get("K31_VERIFY1", "0") == "3" else 0x56535034) if CHECK else \
    (0x56535431 if os.environ.get("K31_VERIFY1", "0") == "3" else 0x56535031)
# the wire's status words (16, mapped host memory; vsx.cu ST_*, verify1.cu WS_*): [0] receive timeouts, [1] rings that
# waited, [2] rings that gave up, [3] sent, [4] received, [5] / [6] the last timeout's expected / found seq, and since 1.9.1
# (H6) [7] head input mismatches, [8] payload or meta mismatches, [9] messages marked invalid by their sender, [12] / [13]
# the first failure's seq (low 32) / kind
WS_TIMEOUT, WS_LOST, WS_HEAD, WS_PAYLOAD, WS_PEER, WS_FIRST_SEQ, WS_FIRST_KIND = 0, 2, 7, 8, 9, 12, 13
WS_WORDS = 16
MAGIC_N = 0x56535032                               # "VSP2" (N > 2 rank-permutation handshake)
_HS_N_FMT = "<IIIIIIIQ"                            # magic, rows, max_w, V, me, n_ranks, expected_peer_rank, region
AFTER_HEAD: list = []       # called with a split step's half head launched, before its exchange (ctxearly.py)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")    # noqa: E731
_TL = threading.local()                            # the calling thread's VSplit while it samples (tests: one per thread)


def vocab_range(rank: int, n_ranks: int, V: int = 163840) -> tuple[int, int]:
    """Partition V (a multiple of STATS_BLOCK = 8192) across N = 2..8 ranks on 8192-token boundaries.
    b_r = (V // 8192) // N + (1 if r < (V // 8192) % N else 0), w_r = 8192 * b_r, lo_r = 8192 * sum_{i < r} b_i.
    Returns (lo_r, lo_r + w_r). N=2 -> [(0, 81920), (81920, 163840)]; N=3 -> [(0, 57344), (57344, 114688), (114688, 163840)]."""
    r, nr, v = int(rank), int(n_ranks), int(V)
    if not 2 <= nr <= MAX_RANKS:
        raise ValueError(f"vsplit.vocab_range: n_ranks={nr} out of range 2..{MAX_RANKS}")
    if not 0 <= r < nr:
        raise ValueError(f"vsplit.vocab_range: rank={r} out of range 0..{nr - 1}")
    if v <= 0 or v % STATS_BLOCK != 0:
        raise ValueError(f"vsplit.vocab_range: V={v} must be a positive multiple of {STATS_BLOCK}")
    blocks = v // STATS_BLOCK
    q, rem = divmod(blocks, nr)
    b_r = q + (1 if r < rem else 0)
    if b_r == 0:
        raise ValueError(f"vsplit.vocab_range: V={v} has fewer than {nr} blocks of {STATS_BLOCK}")
    b0 = r * q + min(r, rem)
    lo = STATS_BLOCK * b0
    return lo, lo + STATS_BLOCK * b_r


def max_vocab_shard(n_ranks: int, V: int = 163840) -> int:
    """Maximum shard width across all ranks for uniform slot stride in 1 -> P fan-out."""
    lo, hi = vocab_range(0, n_ranks, V)
    return hi - lo


def _pack_vsp_handshake_n(rows: int, max_w: int, V: int, me: int, n_ranks: int, expected_peer_rank: int,
                          region: int) -> bytes:
    return struct.pack(_HS_N_FMT, MAGIC_N, int(rows), int(max_w), int(V), int(me), int(n_ranks),
                       int(expected_peer_rank), int(region))


def _validate_vsp_handshakes_n(me: int, n_ranks: int, expected_cfg: tuple, peer_ranks: list, raw_by_peer: list,
                               loop: bool = False) -> None:
    """Validate all P = n_ranks - 1 VSP2 handshakes: exact config match (magic, rows, max_w, V, n_ranks, region),
    pairwise rank agreement (th_me == exp_peer and th_exp == me), and full rank permutation."""
    if len(peer_ranks) != n_ranks - 1 or len(raw_by_peer) != n_ranks - 1:
        raise RuntimeError(f"K31_LS_VSPLIT: expected {n_ranks - 1} handshakes, got {len(raw_by_peer)}")
    seen_me = []
    need_len = struct.calcsize(_HS_N_FMT)
    for p, (exp_peer, raw) in enumerate(zip(peer_ranks, raw_by_peer)):
        if len(raw) != need_len:
            raise RuntimeError(f"K31_LS_VSPLIT: peer rank {exp_peer} sent {len(raw)} handshake bytes "
                               f"(expected {need_len})")
        th_magic, th_rows, th_max_w, th_v, th_me, th_nr, th_exp, th_region = struct.unpack(_HS_N_FMT, raw)
        got_cfg = (th_magic, th_rows, th_max_w, th_v, th_nr, th_region)
        if got_cfg != expected_cfg:
            raise RuntimeError(f"K31_LS_VSPLIT: peer rank {exp_peer} configuration {got_cfg} != ours {expected_cfg} "
                               f"(magic, rows, max_w, V, n_ranks, region)")
        if not loop:
            if th_me != exp_peer:
                raise RuntimeError(f"K31_LS_VSPLIT: rank mismatch on peer slot {p}: expected peer rank {exp_peer}, "
                                   f"peer identified as rank {th_me}")
            if th_exp != me:
                raise RuntimeError(f"K31_LS_VSPLIT: peer rank {exp_peer} expected rank {th_exp}, "
                                   f"but this station is rank {me}")
        seen_me.append(th_me)
    if not loop:
        want_set = set(range(n_ranks)) - {me}
        if len(set(seen_me)) != len(seen_me) or set(seen_me) != want_set:
            raise RuntimeError(f"K31_LS_VSPLIT: invalid peer rank permutation {seen_me} for rank {me} "
                               f"(expected {sorted(want_set)})")


def _cur():
    return getattr(_TL, "vs", None)


OUTSIDE: dict = {}          # tag -> messages launched while this station ran alone (K31_DUO_MODES HOME): should stay 0


def _outside(tag: int) -> None:
    """A message of the wire about to be launched or captured: while this station runs alone (K31_DUO_MODES HOME, or the
    capture of the HOME graphs) it would wait for a peer that is not in step (window LC3b: the drafter's candidates,
    a second's wait every HOME step and a stale slot read as the peer's half). Counted and said once; refused in a
    HOME graph's capture, which would replay it in every HOME step."""
    from . import duomode
    if not duomode.ON or duomode.lock_now():
        return
    OUTSIDE[tag] = OUTSIDE.get(tag, 0) + 1
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"K31_LS_VSPLIT: a message (tag {tag}) in a graph of the mode in which this station runs alone")
    if sum(OUTSIDE.values()) == 1:
        _LOG(f"K31_LS_VSPLIT: a message (tag {tag}) launched while this station runs alone (HOME): it waits for a peer "
             f"that is not in step; counted in the wire's line")


# ------------------------------------------------------------------------------------------ messages (reference forms)
def payload_bytes(parts, rows, with_tok) -> int:
    """A path-S message's size: each part's rows x columns of this station's blocks, then 4 bytes per row for the
    draft-token logits; rounded up to 16 (vsx.cu's vsx_payload_bytes)."""
    b = sum(rows * n * t.element_size() for t, _c0, _pc0, n in parts) + (4 * rows if with_tok else 0)
    return (b + 15) // 16 * 16


def _int_view(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def ref_pack(parts, rows, tok, lo, hi) -> torch.Tensor:
    """The message as bytes (vsx.cu's k_vsx_pack): parts are (array [rows, *], my first column, the peer's first column,
    columns), tok (logits [rows, V], draft ids [rows]) or None: row r's value is logits[r, draft[r + 1]] where this
    station owns that column ([lo, hi)), else 0; the last row has none."""
    out = []
    for t, c0, _pc0, n in parts:
        out.append(t[:rows, c0:c0 + n].contiguous().view(torch.uint8).reshape(-1))
    if tok is not None:
        logits, draft = tok
        dev = logits.device
        v = torch.zeros(rows, dtype=torch.int32, device=dev)
        if rows > 1:
            c = draft[1:rows].to(torch.int64)
            own = (c >= lo) & (c < hi)
            raw = _int_view(logits)[torch.arange(rows - 1, device=dev), c.clamp(0, logits.shape[1] - 1)].to(torch.int32)
            if logits.element_size() == 2:
                raw = raw & 0xFFFF
            v[:rows - 1] = torch.where(own, raw, torch.zeros_like(raw))
        out.append(v.view(torch.uint8))
    n = payload_bytes(parts, rows, tok is not None)
    dev = parts[0][0].device if parts else tok[0].device
    buf = torch.zeros(n, dtype=torch.uint8, device=dev)
    if out:
        cat = torch.cat(out)
        buf[:cat.numel()] = cat
    return buf


def ref_unpack(buf, parts, rows, tok, lo, hi) -> None:
    """The peer's message into this station's arrays (vsx.cu's k_vsx_unpack): each part's peer columns, and the logit at
    every row's next draft token that the peer owns."""
    off = 0
    for t, _c0, pc0, n in parts:
        nb = rows * n * t.element_size()
        t[:rows, pc0:pc0 + n] = buf[off:off + nb].clone().view(t.dtype).view(rows, n)
        off += nb
    if tok is not None and rows > 1:
        logits, draft = tok
        dev = logits.device
        v = buf[off:off + 4 * rows].clone().view(torch.int32)[:rows - 1]
        c = draft[1:rows].to(torch.int64)
        theirs = (c >= 0) & ~((c >= lo) & (c < hi))
        r = torch.arange(rows - 1, device=dev)[theirs]
        vals = v[theirs]
        iv = _int_view(logits)
        iv[r, c[theirs]] = vals.to(iv.dtype)


def ref_unpack_peer(buf, parts, rows, tok, peer_lo: int, peer_hi: int) -> None:
    """Unpack one peer's Path-S message in an N-way mesh: each part's peer columns, and the draft-token logit ONLY
    where peer_lo <= draft[r + 1] < peer_hi (prevents another peer's 0 from clobbering the owner's logit)."""
    off = 0
    for t, _c0, pc0, n in parts:
        nb = rows * n * t.element_size()
        t[:rows, pc0:pc0 + n] = buf[off:off + nb].clone().view(t.dtype).view(rows, n)
        off += nb
    if tok is not None and rows > 1:
        logits, draft = tok
        dev = logits.device
        v = buf[off:off + 4 * rows].clone().view(torch.int32)[:rows - 1]
        c = draft[1:rows].to(torch.int64)
        owned = (c >= peer_lo) & (c < peer_hi)
        r = torch.arange(rows - 1, device=dev)[owned]
        vals = v[owned]
        iv = _int_view(logits)
        iv[r, c[owned]] = vals.to(iv.dtype)


# --------------------------------------------------------------------------------------------------------- the wires
def ref_words(t) -> np.ndarray:
    """A message's payload as vsx.cu digests it: its 32-bit words (little-endian), uint32."""
    return t.detach().contiguous().view(-1).view(torch.int32).cpu().numpy().view(np.uint32).copy()


def ref_digest_words(w: np.ndarray, meta: int) -> tuple:
    """vsx.cu's (and verify1.cu's) digest of a payload's 32-bit words w_i: (sum w_i, sum (i + 1) w_i) mod 2^64, then the
    meta word added in (dig0 += meta, dig1 += (n + 1) meta)."""
    u = w.astype(np.uint64)
    i1 = np.arange(1, u.size + 1, dtype=np.uint64)
    d0 = int(u.sum(dtype=np.uint64))
    d1 = int((u * i1).sum(dtype=np.uint64))                  # (uint64 arrays wrap: mod 2^64, as the kernels' sums)
    return (d0 + meta) % 2**64, (d1 + (u.size + 1) * meta) % 2**64


def ref_cks(h) -> tuple:
    """k_cksum's two sums (duok.cu; vsx.cu ring_chk's head input checksum) over the BF16 words of rows h: (sum w_i,
    sum (i + 1) w_i) mod 2^64."""
    u = h.detach().contiguous().view(-1).view(torch.int16).cpu().numpy().view(np.uint16).astype(np.uint64)
    i1 = np.arange(1, u.size + 1, dtype=np.uint64)
    return int(u.sum(dtype=np.uint64)), int((u * i1).sum(dtype=np.uint64))


def ref_meta(n: int, tag: int, flags: int = 0) -> int:
    """A checked message's meta word: len | tag << 32 | flags << 48."""
    return n | tag << 32 | flags << 48


def _by_chunks(u: np.ndarray, per: int) -> list:
    """(sum u_i, sum (i + 1) u_i) mod 2^64 for every `per` values of u (uint64), i the index in the whole of u."""
    i1 = np.arange(1, u.size + 1, dtype=np.uint64)
    return [(int(u[s:s + per].sum(dtype=np.uint64)), int((u[s:s + per] * i1[s:s + per]).sum(dtype=np.uint64)))
            for s in range(0, u.size, per)]


def ref_chunk_digests(w: np.ndarray) -> list:
    """Path G's digests by chunk (vsx.cu k_vsx_ring_chunks): for every VSX_CH 16-byte units of the payload's 32-bit
    words w_i, the chunk's share of ref_digest_words' sums (before the meta): its words at their index in the payload."""
    return _by_chunks(w.astype(np.uint64), 4 * VSX_CH)


def ref_chunk_cks(h) -> list:
    """The head input checksum by chunk (k_vsx_ring_chunks' head items): for every VSX_CH 16-byte units of rows h, the
    chunk's share of ref_cks' sums (its BF16 words at their index in the whole rows)."""
    return _by_chunks(h.detach().contiguous().view(-1).view(torch.int16).cpu().numpy().view(np.uint16).astype(np.uint64),
                      8 * VSX_CH)


def ref_mcheck(meta: int, seq: int) -> int:
    """The tail's tie of meta to the message's seq (vsx.cu vsx_mcheck), mod 2^64."""
    return ((meta ^ 0x9E3779B97F4A7C15) * (seq | 1) + seq) % 2**64


def _rows16(h):
    """h contiguous and 16-byte aligned (vsx.cu's ring_chk reads the head's rows in 16-byte units)."""
    h = h.contiguous()
    return h if h.data_ptr() % 16 == 0 else h.clone()


def _tail(s) -> str:
    """The head's checks in a wire's line (s: its 16 status words): since 1.9.1 the sampling messages', since 2.0 path
    G's and the verdict words' too."""
    if not (s[WS_HEAD] or s[WS_PAYLOAD] or s[WS_PEER]):
        return ""
    q = s[WS_FIRST_SEQ] & 0xFFFFFFFF
    return (f"; the head's checks (sampling messages, path G, verdict words): head inputs differed {s[WS_HEAD]}, "
            f"payloads differed {s[WS_PAYLOAD]}, marked invalid by the other station {s[WS_PEER]} (the first: step "
            f"{q >> 8} tag {q & 255}, kind {s[WS_FIRST_KIND]})")


class TorchWire:
    """Two or more stations in one process (tests): each exchange hands this station's message to the peer's thread
    through a queue per tag and takes the peer's; GPU tensors carry an event, so the receiving stream waits for the
    sender's. Two stations' path G and verdict words take vsx.cu's checks in their reference form (2.0, B:
    _checked_chunks, _checked), counted into status words as CudaWire's; K31_VSX_FAULT's faults apply to every message
    of their tag."""

    def __init__(self, n_ranks: int = 2, me: int = 0, V: int = 163840):
        self.n_ranks = int(n_ranks)
        self.me = int(me)
        self.V = int(V)
        self.peer_ranks = [r for r in range(self.n_ranks) if r != self.me]
        self.ranges = [vocab_range(r, self.n_ranks, self.V) for r in range(self.n_ranks)]
        self.inbox = {t: queue.Queue() for t in TAGS}
        self.inboxes = [{t: queue.Queue() for t in TAGS} for _ in range(self.n_ranks - 1)]
        self.peer = None
        self.peers = []
        self.sent = self.received = 0
        self.meta = {t: queue.Queue() for t in TAGS}      # (2.0, B) a checked message's trailer fields
        self.status = [0] * WS_WORDS                       # (... and its checks, counted as CudaWire's status words)
        self.seen = (0, 0, 0, 0, 0)
        self.fault = dict(VSX_FAULT)
        self.nchk = 0                                      # checked messages so far (their "seq" in the first failure)

    @staticmethod
    def pair():
        a, b = TorchWire(), TorchWire()
        a.peer, b.peer = b, a
        a.peers, b.peers = [b], [a]
        return a, b

    @staticmethod
    def mesh(n_ranks: int, V: int = 163840) -> list:
        wires = [TorchWire(n_ranks=n_ranks, me=r, V=V) for r in range(n_ranks)]
        for r in range(n_ranks):
            wires[r].peers = [wires[u] for u in range(n_ranks) if u != r]
            if n_ranks == 2:
                wires[r].peer = wires[1 - r]
        return wires

    def _put(self, tag, t):
        ev = None
        if t.is_cuda:
            ev = torch.cuda.Event()
            ev.record()
        self.peer.inbox[tag].put((t, ev))
        self.sent += 1

    def _get(self, tag, timeout=600):
        t, ev = self.inbox[tag].get(timeout=timeout)
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
            t.record_stream(torch.cuda.current_stream())
        self.received += 1
        return t

    def _put_all(self, tag, t):
        ev = None
        if t.is_cuda:
            ev = torch.cuda.Event()
            ev.record()
        for dst in self.peers:
            p_at_dst = self.me if self.me < dst.me else self.me - 1
            dst.inboxes[p_at_dst][tag].put((t, ev))
        self.sent += 1

    def _get_all(self, tag, timeout=600) -> list:
        out = []
        for p in range(self.n_ranks - 1):
            t, ev = self.inboxes[p][tag].get(timeout=timeout)
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)
                t.record_stream(torch.cuda.current_stream())
            self.received += 1
            out.append(t)
        return out

    def s_exchange(self, tag, parts, rows, tok, lo, hi) -> None:
        self._put(tag, ref_pack(parts, rows, tok, lo, hi))
        ref_unpack(self._get(tag), parts, rows, tok, lo, hi)

    def s_exchange_n(self, tag, tensors, blk: int, rows: int, tok, ranges: list) -> None:
        lo, hi = ranges[self.me]
        b0, nb = lo // blk, (hi - lo) // blk
        own_parts = [(t, b0, 0, nb) for t in tensors]
        self._put_all(tag, ref_pack(own_parts, rows, tok, lo, hi))
        bufs = self._get_all(tag)
        for p, r in enumerate(self.peer_ranks):
            plo, phi = ranges[r]
            pb0, pnb = plo // blk, (phi - plo) // blk
            ref_unpack_peer(bufs[p], [(t, 0, pb0, pnb) for t in tensors], rows, tok, plo, phi)

    def g_slot(self, T, H2, device):
        return torch.empty(T, H2, dtype=torch.bfloat16, device=device)

    def _checked(self, tag, payload, head, rows: int):
        """2.0 (B): vsx.cu's checked message with the single digest (k_vsx_ring_chk) in reference form: the verdict
        word's (payload None: its 16 bytes {rows, 0, 0, 0}); a payload tensor gives the single digest's path G, which
        only K31_VERIFY1=2's g_post sends now (path G's own: _checked_chunks); head: the rows this station's head reads
        (its checksum crosses), or None. The peer's fields are checked as the kernels check them, a failure counted into
        the status words;
        returns the peer's payload as it arrived (None for the verdict). A fault of the tag (K31_VSX_FAULT) changes
        what the peer receives, not this station's own copy (a torn landing's shape)."""
        kind = self.fault.get(tag, (0, -1))[0]
        words = ref_words(payload) if payload is not None else np.array([rows, 0, 0, 0], dtype=np.uint32)
        c = ref_cks(head) if head is not None else (0, 0)
        flags = 1 if kind == 3 else 0
        meta = ref_meta(4 * words.size, tag, flags)
        d = ref_digest_words(words, meta)
        send, sent_rows = payload, rows
        if kind == 1:                                      # a word of what the peer receives changed after the digest
            if payload is not None:
                send = payload.clone()
                send.view(-1).view(torch.int16)[1] ^= 1    # (bit 16 of word 0, as the kernel's flip)
            else:
                sent_rows = rows ^ 0x10000
        sent_c = ((c[0] + 1) % 2**64, c[1]) if kind == 2 and head is not None else c
        self.peer.meta[tag].put((sent_rows, sent_c, d, meta))
        if payload is not None:
            self._put(tag, send)
        else:
            self.sent += 1
        rows_p, c_p, d_p, meta_p = self.meta[tag].get(timeout=600)
        theirs = self._get(tag) if payload is not None else None
        if theirs is None:
            self.received += 1
        w_p = ref_words(theirs) if theirs is not None else np.array([rows_p & 0xFFFFFFFF, 0, 0, 0], dtype=np.uint32)
        n_p = 4 * w_p.size
        bad = 0
        if (meta_p & 0xFFFFFFFF) != n_p or (meta_p >> 32 & 0xFFFF) != tag or ref_digest_words(w_p, meta_p) != d_p or \
                (theirs is None and rows_p != rows):
            bad = WS_PAYLOAD
        elif head is not None and c_p[0] != 0 and c_p != c:
            bad = WS_HEAD
        elif meta_p >> 48 & 1:
            bad = WS_PEER
        self.nchk += 1
        if bad:
            self.status[bad] += 1
            if self.status[WS_FIRST_SEQ] == 0:
                self.status[WS_FIRST_SEQ], self.status[WS_FIRST_KIND] = self.nchk * 256 + tag, bad
        return theirs

    def _checked_chunks(self, payload, head):
        """2.0 (B): path G's message by chunks (vsx.cu k_vsx_ring_chunks / k_vsx_assemble_chunks) in reference form:
        the payload's sums and the head input's by chunk cross with it, the receiver compares each chunk, the tail's
        len, tag and invalid flag (its tie to seq, mcheck, guards a torn landing, which cannot happen here). A failure
        is counted once a message, the payload's first, then the head input's, then the flag. Faults as _checked's,
        the head checksum's on its first chunk."""
        kind = self.fault.get(TAG_G, (0, -1))[0]
        dg = ref_chunk_digests(ref_words(payload))
        hc = ref_chunk_cks(head) if head is not None else []
        meta = ref_meta(4 * ref_words(payload).size, TAG_G, 1 if kind == 3 else 0)
        send = payload
        if kind == 1:                                      # a word of what the peer receives changed after the digests
            send = payload.clone()
            send.view(-1).view(torch.int16)[1] ^= 1        # (bit 16 of word 0, as the kernel's flip)
        sent_hc = [((hc[0][0] + 1) % 2**64, hc[0][1])] + hc[1:] if kind == 2 and hc else hc
        self.peer.meta[TAG_G].put((dg, sent_hc, meta))
        self._put(TAG_G, send)
        dg_p, hc_p, meta_p = self.meta[TAG_G].get(timeout=600)
        theirs = self._get(TAG_G)
        w_p = ref_words(theirs)
        bad = 0
        if (meta_p & 0xFFFFFFFFFFFF) != (4 * w_p.size | TAG_G << 32) or ref_chunk_digests(w_p) != dg_p:
            bad = WS_PAYLOAD
        elif head is not None and hc_p and hc_p != hc:
            bad = WS_HEAD
        elif meta_p >> 48 & 1:
            bad = WS_PEER
        self.nchk += 1
        if bad:
            self.status[bad] += 1
            if self.status[WS_FIRST_SEQ] == 0:
                self.status[WS_FIRST_SEQ], self.status[WS_FIRST_KIND] = self.nchk * 256 + TAG_G, bad
        return theirs

    def g_exchange(self, T, mine, out, lo, plo=None, head=None) -> None:
        if self.n_ranks == 2:
            if CHECK:                                      # 2.0 (B): the checked form, by chunks
                theirs = self._checked_chunks(mine, head)
            else:
                self._put(TAG_G, mine)
                theirs = self._get(TAG_G)
            H2 = mine.shape[1]
            out[:, lo:lo + H2] = mine
            out[:, plo:plo + H2] = theirs
            return
        self._put_all(TAG_G, mine)
        theirs = self._get_all(TAG_G)
        lo_me, hi_me = self.ranges[self.me]
        out[:, lo_me:hi_me] = mine
        for p, r in enumerate(self.peer_ranks):
            plo_r, phi_r = self.ranges[r]
            out[:, plo_r:phi_r] = theirs[p]

    d_slot = g_slot

    def d_exchange(self, T, mine, out, lo, plo=None) -> None:
        if self.n_ranks == 2:
            self._put(TAG_D, mine)
            theirs = self._get(TAG_D)
            H2 = mine.shape[1]
            out[:, lo:lo + H2] = mine
            out[:, plo:plo + H2] = theirs
            return
        self._put_all(TAG_D, mine)
        theirs = self._get_all(TAG_D)
        lo_me, hi_me = self.ranges[self.me]
        out[:, lo_me:hi_me] = mine
        for p, r in enumerate(self.peer_ranks):
            plo_r, phi_r = self.ranges[r]
            out[:, plo_r:phi_r] = theirs[p]

    # 2.0 (B): the verdict word of a step whose head is not split (CudaWire's: posted before the full head, checked
    # after it; here the exchange and its checks happen at w_check)
    def w_post(self, T, head=None) -> None:
        pass

    def w_check(self, T, head=None) -> None:
        self._checked(TAG_W, None, head, int(T))

    def line(self) -> str:
        return f"{self.sent} sent, {self.received} received" + _tail(self.status)

    def failure(self):
        """As CudaWire's: the head's checks counted since the last call (a message), else None."""
        s = self.status
        cur = (s[WS_TIMEOUT], s[WS_LOST], s[WS_HEAD], s[WS_PAYLOAD], s[WS_PEER])
        if cur == self.seen:
            return None
        self.seen = cur
        return self.line()


class _Dev:
    """A torch view of device memory allocated outside torch (CUDA array interface; zero copy)."""

    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (ptr, False), "version": 2}


_VSX = []


def vsx_module(src_dir="/duo-src"):
    """duo/vsx.cu through torch's load_inline (once per process)."""
    if not _VSX:
        from torch.utils.cpp_extension import load_inline
        arch = os.environ.get("K31_CUDA_ARCH", "103a")
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{arch[:-2]}.{arch[-2:]}")
        with open(os.path.join(src_dir, "vsx.cu")) as f:
            src = f.read()
        _VSX.append(load_inline(name=f"k31_vsx_{arch}", cpp_sources="", cuda_sources=src,
                                extra_include_paths=[src_dir],
                                extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                                verbose=False))
        if torch.cuda.is_available() and _VSX[0].preload() != 0:
            raise RuntimeError("K31_LS_VSPLIT: vsx's kernels did not load")
    return _VSX[0]


class CudaWire:
    """duo/vsx.cu's kernels over libduolink (as lockstep.py's exchange): this station's send region and the peer's
    landing region hold one slot per tag at the same offsets; a message rings the tag's doorbell, the proxy posts one
    RDMA write of payload + trailer. Built by connect() (the two stations; its own queue pair, doorbells and proxy) or
    loopback_pair() (tests: two stations in one process through the NIC's loopback)."""

    @staticmethod
    def layout(rows: int, H2: int):
        """Each tag's two slots (offsets; capacity in bytes; 64 KiB granules) and the region's size. A tag's messages
        alternate between its slots (parity of the tag's message count, the same on both stations): a sender rewrites
        a slot only two messages later, after the peer has answered the message in between, so the NIC has long read
        the slot's last message (one slot let a station that ran ahead rewrite a payload and trailer the NIC was still
        sending)."""
        cap = {TAG_G: rows * H2 * 2 + max(TR_BYTES, trc_bytes(rows * H2 * 2, rows * HEAD_K_MAX // 8)),   # (2.0:
               # the checked trailer by chunks, K31_VERIFY1=2's 48 bytes; 16 bytes in 1.9.1's form)
               TAG_S1: rows * ((H2 // STATS_BLOCK) * 16 + 4) + 16,
               TAG_S1B: rows * (H2 // STATS_BLOCK) * 4 + 16,
               TAG_S2: rows * (H2 // RESAMPLE_BLOCK) * 16 + 16,
               TAG_D: DRAFT_ROWS * H2 * 2 + 16,
               TAG_M: M_BYTES + 16, **{t: L_BYTES for t in TAG_L}, **{t: rows * 24 + 64 for t in TAG_V},
               TAG_W: W_BYTES + TR_BYTES}
        off, o = {}, 0
        for tag in TAGS:
            a = (cap[tag] + (1 << 16) - 1) >> 16 << 16
            off[tag] = (o, o + a)
            o += 2 * a
        return off, cap, o

    def __init__(self, lnk, mod, send_base, land_base, src_off0, region, off, cap, bell, status, seq_ptr, proxy,
                 device, n_ranks: int = 2, me: int = 0, land_bases: list = None, ranges: list = None, V: int = 163840,
                 loop: bool = False):
        self.lnk, self.mod = lnk, mod
        self.send_base, self.land_base, self.src_off0, self.region = send_base, land_base, src_off0, region
        self.n_ranks = int(n_ranks)
        self.n_peers = self.n_ranks - 1
        self.me = int(me)
        self.peer_ranks = [r for r in range(self.n_ranks) if r != self.me]
        self.land_bases = list(land_bases) if land_bases is not None else [land_base]
        self.V = int(V)
        self.ranges = list(ranges) if ranges is not None else [vocab_range(r, self.n_ranks, self.V)
                                                               for r in range(self.n_ranks)]
        self.loop = bool(loop)
        self.off, self.cap, self.bell = off, cap, bell
        self.status_h, self.status_d = status
        self.status = torch.frombuffer((ctypes.c_int32 * WS_WORDS).from_address(self.status_h), dtype=torch.int32)
        self.seq_ptr, self.proxy = seq_ptr, proxy
        self.send_t = torch.as_tensor(_Dev(send_base, region), device=device)
        self.moved, self.connect_s, self.core = 0, 0.0, -1
        self.n = {tag: 0 for tag in TAGS}                 # messages per tag so far (the slot parity)
        self.desc = torch.zeros((4, 5), dtype=torch.int64)  # path S's descriptor rows, rewritten per message (the
        self.desc_np = self.desc.numpy()                    # launcher copies them into the kernel's parameters)
        self.desc_n = torch.zeros((4, 4 + 2 * self.n_peers), dtype=torch.int64)
        self.desc_n_np = self.desc_n.numpy()
        self.ok = torch.zeros(1, dtype=torch.int32, device=device)    # path G's wait: 1 (N=2) or peer bitmask (N>2)
        self.ok_d = torch.zeros(1, dtype=torch.int32, device=device)  # the drafter's head's
        self.ok_m = torch.zeros(1, dtype=torch.int32, device=device)  # the dense layer's MLP's
        self.seen = (0, 0, 0, 0, 0)                        # (timeouts, lost rings, the tail's three checks) reported
        # K31_LS_VSPLIT_RING: per tag, the channel's rings so far and the proxy's ack as last read
        self.ringst = torch.zeros((len(TAGS), 2), dtype=torch.int64, device=device)
        # K31_LS_DRAFT_MLP: per tag, the down's blocks that are done (0 between calls); a plan word (none)
        self.cnt_l = torch.zeros(len(TAGS), dtype=torch.int32, device=device)
        self.plan0 = torch.zeros(1, dtype=torch.int64, device=device)
        # K31_LS_VSPLIT_FUSED: per tag, ns summed over its exchanges (start to ring, to the peer's trailer, to the end)
        # and their number, in mapped host memory
        self.spans_h, self.spans_d = lnk.host_alloc(len(TAGS) * 32) if FUSED else (0, 0)
        # 2.0 (B): the checked messages' sums ([0:5] the sender's, [8:11] the receiver's; zero between messages), this
        # station's own head input checksum, the lockstep's status words (the invalid flag), the tests' faults
        self.acc = torch.zeros(16, dtype=torch.int64, device=device)
        self.hcks = torch.zeros(2, dtype=torch.int64, device=device)
        self.ls_status = None
        self.fault = dict(VSX_FAULT)
        # path G by chunks: the sender's blocks done, the invalid flag, the doorbell's last ring and whether the proxy
        # had read it (ctl); this station's own head checksums by chunk (hcks_c); the receiver's count-once word (rflag)
        self.ctl = torch.zeros(4, dtype=torch.int64, device=device)
        self.hcks_c = torch.zeros(2 * HCKS_CHUNKS, dtype=torch.int64, device=device)
        self.rflag = torch.zeros(1, dtype=torch.int64, device=device)

    @classmethod
    def connect(cls, ls, rows: int, H2: int, device, core: int = CORE, devname: str = DEVNAME, port_off: int = 1,
                V: int = 163840):
        import duolink                                     # (lockstep.py put /duo-src on the path)
        if core >= 0 and core not in os.sched_getaffinity(0):
            raise RuntimeError(f"K31_LS_VSPLIT: the proxy's core {core} (K31_LS_VSPLIT_CORE) is not among this "
                               f"container's cores {sorted(os.sched_getaffinity(0))}: give it one more (e.g. CPUS=0-47,52,53)")
        lnk = duolink.Link("/duo")                         # its own Link: Link.proxy keeps its channels on the object
        mod = vsx_module()
        off, cap, region = cls.layout(rows, H2)
        cls.H2 = H2
        nr = int(getattr(ls, "n_ranks", 2))
        if nr == 2:
            arena = lnk.device_alloc(2 * region)           # [send | landing]
            BB = duolink.BELL_BYTES + RING * duolink.DESC_BYTES
            bells_h, bells_d = lnk.host_alloc(len(TAGS) * BB)
            d = lnk.dev(devname or ls.devname, GID if GID >= 0 or devname else ls.gid)
            mr = lnk.reg_gpu(d, arena, 2 * region)
            t0 = time.time()
            host, port = ls.peer.rsplit(":", 1)
            port = int(port) + port_off
            if ls.me == 0:
                sock = lnk.check(lnk.lk.duo_tcp_connect(host.encode(), port, 1800), f"connect to B at {host}:{port}")
            else:
                sock = lnk.check(lnk.lk.duo_tcp_accept(None, port, 1800), f"accept A on port {port}")
            mine = struct.pack("<IIIIQ", MAGIC, rows, H2, ls.me, region)
            th = struct.unpack("<IIIIQ", lnk.swap(sock, mine))
            want = (MAGIC, rows, H2, 1 - ls.me, region)
            if th != want:
                raise RuntimeError(f"K31_LS_VSPLIT: the peer's configuration {th} is not this station's {want} (version, "
                                   f"rows, half width, role, region)")
            q, rem = lnk.qp(d, sock, mr)
            from .lockstep import _order_check             # (2.0: every queue pair's answer, this one's too)
            from . import owner as _owner
            _order_check(lnk, [q], [_owner.rank_name(1 - ls.me)], _owner.rank_name(ls.me), "the head's queue pair",
                         devname or ls.devname)
            P = duolink.ctypes.pointer(mr)
            chans = [duolink.Chan(q, P, rem.addr + region, rem.rkey, bells_h + i * BB, RING if tag in RING_TAGS else 0)
                     for i, tag in enumerate(TAGS)]
            from .lockstep import _keep_off
            moved = _keep_off(core) if core >= 0 else 0
            proxy = lnk.proxy(chans, core)
            if struct.unpack("<i", lnk.swap(sock, struct.pack("<i", 1)))[0] != 1:
                raise RuntimeError("K31_LS_VSPLIT: the peer is not ready")
            status = lnk.host_alloc(64)
            w = cls(lnk, mod, arena, arena + region, 0, region, off, cap,
                    {tag: bells_d + i * BB for i, tag in enumerate(TAGS)}, status, ls.seq.data_ptr(),
                    proxy, device, n_ranks=2, me=ls.me, V=V)
            w.ls_status = getattr(ls, "status_d", None)    # (2.0: path G's and the verdict's invalid flag)
            w.keep = (d, mr, q, rem, sock, chans)
            w.moved, w.connect_s, w.core = moved, time.time() - t0, core
            return w
        # N > 2: reuse ls.socks, ls._swap_all, ls._run_peers (do NOT open port + 1)
        n_peers = nr - 1
        t0 = time.time()
        arena = lnk.device_alloc((1 + n_peers) * region)   # [send | land_0 | ... | land_{P-1}]
        BB = duolink.BELL_BYTES + RING * duolink.DESC_BYTES
        bells_h, bells_d = lnk.host_alloc(len(TAGS) * BB)
        if devname:
            dev_keys = [duolink.port_for("" if ls.loop else sp["host"], devname, GID) for sp in ls.peer_specs]
        else:
            dev_keys = list(ls.peer_dev_keys)
        devs = {}
        for key in dev_keys:
            if key not in devs:
                devs[key] = lnk.dev(key[0], key[1])
        mrs = {key: lnk.reg_gpu(d_, arena, (1 + n_peers) * region) for key, d_ in devs.items()}
        mines = [_pack_vsp_handshake_n(rows, H2, V, ls.me, nr, ls.peer_ranks[p], region) for p in range(n_peers)]
        raws = ls._swap_all(mines)
        expected_cfg = (MAGIC_N, rows, H2, V, nr, region)
        _validate_vsp_handshakes_n(ls.me, nr, expected_cfg, ls.peer_ranks, raws, loop=ls.loop)
        qs, rems = [], []
        if ls.loop:
            for p, key in enumerate(dev_keys):
                mr_p = mrs[key]
                qs.append(lnk.qp_loopback(devs[key]))
                rem_p = duolink.Remote()
                rem_p.addr = arena + (1 + p) * region
                rem_p.len = region
                rem_p.rkey = mr_p.rkey
                rems.append(rem_p)
        else:
            for key in dev_keys:
                qs.append(lnk.check(lnk.lk.duo_qp_create(devs[key], 256), "create vsplit queue pair"))
            rems = [duolink.Remote() for _ in range(n_peers)]
            land_views = []
            for p, key in enumerate(dev_keys):
                mr_p = mrs[key]
                land_views.append(duolink.MR(addr=arena + (1 + p) * region, len=region, lkey=mr_p.lkey,
                                             rkey=mr_p.rkey, ibv_mr=mr_p.ibv_mr))
            ls._run_peers(lambda p: lnk.check(
                lnk.lk.duo_qp_connect(qs[p], ls.socks[p], ctypes.byref(land_views[p]), ctypes.byref(rems[p])),
                f"connect vsplit queue pair to peer rank {ls.peer_ranks[p]}"))
            from .lockstep import _order_check             # (2.0: every queue pair's answer)
            from . import owner as _owner
            _order_check(lnk, qs, [_owner.rank_name(r) for r in ls.peer_ranks], _owner.rank_name(ls.me),
                         "the head's queue pair")
        mr_ptrs = {key: ctypes.pointer(mr_) for key, mr_ in mrs.items()}
        dests = [duolink.Dest(qs[p], mr_ptrs[dev_keys[p]], rems[p].addr, rems[p].rkey) for p in range(n_peers)]
        chans2 = [duolink.make_chan2(dests, bells_h + i * BB, RING if tag in RING_TAGS else 0)
                  for i, tag in enumerate(TAGS)]
        from .lockstep import _keep_off
        moved = _keep_off(core) if core >= 0 else 0
        proxy = lnk.proxy_fanout(chans2, core)
        ready = [struct.unpack("<i", raw)[0] for raw in ls._swap_all([struct.pack("<i", 1)] * n_peers)]
        if any(r != 1 for r in ready):
            raise RuntimeError(f"K31_LS_VSPLIT: not all peers ready ({ready})")
        status = lnk.host_alloc(64)
        land_bases = [arena + (1 + p) * region for p in range(n_peers)]
        w = cls(lnk, mod, arena, land_bases[0], 0, region, off, cap,
                {tag: bells_d + i * BB for i, tag in enumerate(TAGS)}, status, ls.seq.data_ptr(),
                proxy, device, n_ranks=nr, me=ls.me, land_bases=land_bases,
                ranges=[vocab_range(r, nr, V) for r in range(nr)], V=V, loop=ls.loop)
        w.keep = (devs, mrs, mr_ptrs, qs, rems, chans2)
        w.moved, w.connect_s, w.core = moved, time.time() - t0, core
        return w

    @classmethod
    def loopback_mesh(cls, n_ranks: int, rows: int, max_w: int, device, seqs: list, cores=None, devname=DEVNAME,
                      V: int = 163840) -> list:
        """N stations in one process over NIC loopback (single-GPU N-way tests): one arena of N x (1 + P) regions
        registered once, P loopback QPs and one fan-out proxy per station."""
        import duolink
        nr = int(n_ranks)
        if not 2 <= nr <= MAX_RANKS or len(seqs) != nr:
            raise ValueError(f"CudaWire.loopback_mesh: n_ranks={nr}, len(seqs)={len(seqs)}")
        if cores is None:
            cores = tuple(12 + i for i in range(nr))
        n_peers = nr - 1
        lnk = duolink.Link("/duo")
        mod = vsx_module()
        off, cap, region = cls.layout(rows, max_w)
        cls.H2 = max_w
        stride_rank = (1 + n_peers) * region
        arena = lnk.device_alloc(nr * stride_rank)
        BB = duolink.BELL_BYTES + RING * duolink.DESC_BYTES
        bells_h, bells_d = lnk.host_alloc(nr * len(TAGS) * BB)
        d = lnk.dev(devname, GID)
        mr = lnk.reg_gpu(d, arena, nr * stride_rank)
        mr_ptr = ctypes.pointer(mr)
        ranges = [vocab_range(r, nr, V) for r in range(nr)]
        wires = []
        for s in range(nr):
            lk_s = duolink.Link("/duo") if s else lnk
            peer_ranks_s = [r for r in range(nr) if r != s]
            qs_s = [lk_s.qp_loopback(d) for _ in range(n_peers)]
            dests_s = []
            for p, dst_r in enumerate(peer_ranks_s):
                p_at_dst = s if s < dst_r else s - 1
                land_dst = arena + dst_r * stride_rank + (1 + p_at_dst) * region
                dests_s.append(duolink.Dest(qs_s[p], mr_ptr, land_dst, mr.rkey))
            b0 = bells_h + s * len(TAGS) * BB
            chans2 = [duolink.make_chan2(dests_s, b0 + i * BB, RING if tag in RING_TAGS else 0)
                      for i, tag in enumerate(TAGS)]
            proxy = lk_s.proxy_fanout(chans2, cores[s])
            bd = bells_d + s * len(TAGS) * BB
            send_s = arena + s * stride_rank
            lands_s = [send_s + (1 + p) * region for p in range(n_peers)]
            w = cls(lk_s, mod, send_s, lands_s[0], s * stride_rank, region, off, cap,
                    {tag: bd + i * BB for i, tag in enumerate(TAGS)}, lk_s.host_alloc(64), seqs[s], proxy, device,
                    n_ranks=nr, me=s, land_bases=lands_s, ranges=ranges, V=V, loop=False)
            w.keep = (d, mr, mr_ptr, qs_s, chans2)
            w.core = cores[s]
            wires.append(w)
        return wires

    @classmethod
    def loopback_pair(cls, rows: int, H2: int, device, seq_a: int, seq_b: int, cores=(12, 13), devname=DEVNAME):
        """Stations A and B in one process (tests): one arena [A send | A landing | B send | B landing] registered once,
        a loopback queue pair and a proxy per station; A writes into B's landing region and B into A's."""
        import duolink
        lnk = duolink.Link("/duo")
        mod = vsx_module()
        off, cap, region = cls.layout(rows, H2)
        cls.H2 = H2
        arena = lnk.device_alloc(4 * region)
        BB = duolink.BELL_BYTES + RING * duolink.DESC_BYTES
        bells_h, bells_d = lnk.host_alloc(2 * len(TAGS) * BB)
        d = lnk.dev(devname, GID)
        mr = lnk.reg_gpu(d, arena, 4 * region)
        P = duolink.ctypes.pointer(mr)
        wires = []
        for s, (land_peer, core, seq) in enumerate(((arena + 3 * region, cores[0], seq_a),
                                                     (arena + region, cores[1], seq_b))):
            lk2 = duolink.Link("/duo") if s else lnk       # (a Link per proxy: Link.proxy keeps its channels)
            q = lk2.qp_loopback(d)
            b0 = bells_h + s * len(TAGS) * BB
            chans = [duolink.Chan(q, P, land_peer, mr.rkey, b0 + i * BB, RING if tag in RING_TAGS else 0)
                     for i, tag in enumerate(TAGS)]
            proxy = lk2.proxy(chans, core)
            bd = bells_d + s * len(TAGS) * BB
            w = cls(lk2, mod, arena + 2 * s * region, arena + (2 * s + 1) * region, 2 * s * region, region, off, cap,
                    {tag: bd + i * BB for i, tag in enumerate(TAGS)}, lk2.host_alloc(64), seq, proxy,
                    device)
            w.keep = (d, mr, q, chans)
            w.core = core
            wires.append(w)
        return wires[0], wires[1]

    def s_exchange(self, tag, parts, rows, tok, lo, hi) -> None:
        _outside(tag)
        n = payload_bytes(parts, rows, tok is not None)
        if n + 16 > self.cap[tag]:
            raise RuntimeError(f"K31_LS_VSPLIT: a message of {n} B for tag {tag} (slot {self.cap[tag]} B)")
        for i, (t, c0, pc0, n_) in enumerate(parts):
            es = t.element_size()
            self.desc_np[i] = (t.data_ptr(), t.stride(0) * es, c0 * es, pc0 * es, n_ * es)
        desc = self.desc[:len(parts)]
        lg, dr = tok if tok is not None else (None, None)
        lp = lg.data_ptr() if lg is not None else 0
        lrb = lg.stride(0) * lg.element_size() if lg is not None else 0
        les = lg.element_size() if lg is not None else 2
        dp = dr.data_ptr() if dr is not None else 0
        des = dr.element_size() if dr is not None else 4
        off = self.off[tag][self.n[tag] & 1]
        self.n[tag] += 1
        if FUSED:
            rc = self.mod.exch(desc, rows, lp, lrb, dp, les, des, lo, hi, self.send_base + off, self.land_base + off, n,
                               tag, self.seq_ptr, self.bell[tag], self.src_off0 + off, off, TIMEOUT_NS, self.status_d,
                               self.spans_d + 32 * TAGS.index(tag) if self.spans_d else 0)
            if rc:
                raise RuntimeError(f"K31_LS_VSPLIT: exchange {tag} failed to launch ({rc})")
            return
        rc = self.mod.pack(desc, rows, lp, lrb, dp, les, des, lo, hi, self.send_base + off, n, tag, self.seq_ptr,
                           self.bell[tag], self.src_off0 + off, off, TIMEOUT_NS, self.status_d)
        rc |= self.mod.unpack(desc, rows, lp, lrb, dp, les, des, lo, hi, self.land_base + off, n, tag, self.seq_ptr,
                              TIMEOUT_NS, self.status_d)
        if rc:
            raise RuntimeError(f"K31_LS_VSPLIT: exchange {tag} failed to launch ({rc})")

    def s_exchange_n(self, tag, tensors, blk: int, rows: int, tok, ranges: list) -> None:
        """Path-S N-way exchange across all P peers with per-peer block widths and exact lo_p <= c < hi_p ownership."""
        _outside(tag)
        lo, hi = ranges[self.me]
        b0_me, nb_me = lo // blk, (hi - lo) // blk
        my_n = payload_bytes([(t, b0_me, 0, nb_me) for t in tensors], rows, tok is not None)
        peer_len, peer_lo, peer_hi = [], [], []
        for r in self.peer_ranks:
            plo, phi = ranges[r]
            pb0, pnb = plo // blk, (phi - plo) // blk
            peer_len.append(payload_bytes([(t, 0, pb0, pnb) for t in tensors], rows, tok is not None))
            peer_lo.append(plo)
            peer_hi.append(phi)
        if max([my_n] + peer_len) + 16 > self.cap[tag]:
            raise RuntimeError(f"K31_LS_VSPLIT: a message of {max([my_n] + peer_len)} B for tag {tag} "
                               f"(slot {self.cap[tag]} B)")
        for i, t in enumerate(tensors):
            es = t.element_size()
            self.desc_np[i] = (t.data_ptr(), t.stride(0) * es, b0_me * es, 0, nb_me * es)
            row_n = [t.data_ptr(), t.stride(0) * es, b0_me * es, nb_me * es]
            for r in self.peer_ranks:
                plo, phi = ranges[r]
                row_n.extend([(plo // blk) * es, ((phi - plo) // blk) * es])
            self.desc_n_np[i] = row_n
        desc = self.desc[:len(tensors)]
        desc_n = self.desc_n[:len(tensors)]
        lg, dr = tok if tok is not None else (None, None)
        lp = lg.data_ptr() if lg is not None else 0
        lrb = lg.stride(0) * lg.element_size() if lg is not None else 0
        les = lg.element_size() if lg is not None else 2
        dp = dr.data_ptr() if dr is not None else 0
        des = dr.element_size() if dr is not None else 4
        off = self.off[tag][self.n[tag] & 1]
        self.n[tag] += 1
        peers = [b + off for b in self.land_bases]
        if FUSED:
            rc = self.mod.exch_n(desc_n, peers, peer_len, peer_lo, peer_hi, rows, lp, lrb, dp, les, des, lo, hi,
                                 self.send_base + off, my_n, tag, self.seq_ptr, self.bell[tag], self.src_off0 + off,
                                 off, TIMEOUT_NS, self.status_d,
                                 self.spans_d + 32 * TAGS.index(tag) if self.spans_d else 0)
            if rc:
                raise RuntimeError(f"K31_LS_VSPLIT: N-way exchange {tag} failed to launch ({rc})")
            return
        rc = self.mod.pack(desc, rows, lp, lrb, dp, les, des, lo, hi, self.send_base + off, my_n, tag, self.seq_ptr,
                           self.bell[tag], self.src_off0 + off, off, TIMEOUT_NS, self.status_d)
        rc |= self.mod.unpack_n(desc_n, peers, peer_len, peer_lo, peer_hi, rows, lp, lrb, dp, les, des, lo, hi, tag,
                                self.seq_ptr, TIMEOUT_NS, self.status_d)
        if rc:
            raise RuntimeError(f"K31_LS_VSPLIT: N-way exchange {tag} failed to launch ({rc})")

    def g_slot(self, T, H2, device):
        off = self.off[TAG_G][self.n[TAG_G] & 1]           # (g_exchange sends from this slot and counts the message)
        return self.send_t[off:off + T * H2 * 2].view(torch.bfloat16).view(T, H2)

    def _ring(self, tag, off, n) -> int:
        """The message of n bytes in the send slot at `off` on its way."""
        _outside(tag)
        if tag in RING_TAGS:
            return self.mod.ring_fast(self.send_base + off, n, tag, self.seq_ptr, self.bell[tag], RING,
                                      self.ringst.data_ptr() + 16 * TAGS.index(tag), self.src_off0 + off, off, TIMEOUT_NS,
                                      self.status_d)
        return self.mod.ring(self.send_base + off, n, tag, self.seq_ptr, self.bell[tag], self.src_off0 + off, off,
                             TIMEOUT_NS, self.status_d)

    def _gather(self, tag, off, out, T, half_bytes, first, ok) -> int:
        """The wait for the peer's half and the whole rows."""
        a = (self.send_base + off, self.land_base + off, out.data_ptr(), T, half_bytes, first, tag, self.seq_ptr,
             TIMEOUT_NS, self.status_d, ok.data_ptr())
        return self.mod.gather_fast(*a) if tag in RING_TAGS else self.mod.gather(*a, 0)

    def _gather_n(self, tag, off, out, T, ok) -> int:
        """N-way wait for all P peers' variable-width vocab shards and canonical assembly into out [T, V]."""
        w_me = self.ranges[self.me][1] - self.ranges[self.me][0]
        peers = [b + off for b in self.land_bases]
        peer_bytes = [T * w_me * 2] * self.n_peers if self.loop else [
            T * (self.ranges[r][1] - self.ranges[r][0]) * 2 for r in self.peer_ranks]
        col0_bytes = [lo * 2 for lo, _ in self.ranges]
        cols_bytes = [(hi - lo) * 2 for lo, hi in self.ranges]
        a = (self.send_base + off, peers, peer_bytes, col0_bytes, cols_bytes, out.data_ptr(), T, self.V * 2,
             self.n_ranks, self.me, tag, self.seq_ptr, TIMEOUT_NS, self.status_d, ok.data_ptr())
        return self.mod.gather_fast_n(*a) if tag in RING_TAGS else self.mod.gather_n(*a, 0)

    def _kring(self, tag) -> int:
        return RING if tag in RING_TAGS else 0

    def _ring_chk(self, tag, off, n, head=None, verdict=-1) -> int:
        """2.0 (B): the checked message of n bytes in the send slot at `off` (verdict >= 0: the verdict word of that
        many rows, its 16 bytes written by the kernel), with the 48-byte trailer: the payload's digest, the head input
        checksum of `head` (the rows this station's head reads, BF16, 16-byte aligned; None: none) and the invalid flag.
        The same kernel keeps this station's own checksum (hcks) for its receive."""
        _outside(tag)
        hin, hw = (0, 0) if head is None else (head.data_ptr(), head.numel())
        kind, fwd = self.fault.get(tag, (0, -1))
        return self.mod.ring_chk(self.send_base + off, n, verdict, tag, self.seq_ptr, self.bell[tag], self._kring(tag),
                                 self.ringst.data_ptr() + 16 * TAGS.index(tag), self.src_off0 + off, off, TIMEOUT_NS,
                                 self.status_d, hin, hw, self.hcks.data_ptr(), self.ls_status or 0, self.acc.data_ptr(),
                                 kind, fwd)

    def _gather_chk(self, tag, off, out, T, half_bytes, first, head) -> int:
        """2.0 (B): the wait for the peer's checked half, the whole rows and the checks (the head input checksum
        compared with this station's own when `head` was given)."""
        return self.mod.gather_chk(self.send_base + off, self.land_base + off, out.data_ptr(), T, half_bytes, first, tag,
                                   self.seq_ptr, TIMEOUT_NS, self.status_d, self.ok.data_ptr(),
                                   self.hcks.data_ptr() if head is not None else 0, self.acc.data_ptr() + 64)

    def _ring_chunks(self, tag, off, n, head=None) -> int:
        """2.0 (B): path G's checked message of n bytes in the send slot at `off`, by chunks (vsx.cu
        k_vsx_ring_chunks): the payload's and the head input's (`head`: the rows this station's head reads, BF16,
        16-byte aligned; None: none) sums by chunk after the payload, then the tail; this station's own head sums kept
        (hcks_c) for its receive."""
        _outside(tag)
        hin, hw = (0, 0) if head is None else (head.data_ptr(), head.numel())
        if n + trc_bytes(n, hw // 8) > self.cap[tag] or nch(hw // 8) > HCKS_CHUNKS:
            raise RuntimeError(f"K31_LS_VSPLIT: a checked message of {n} B and a head of {hw} words for tag {tag} "
                               f"(slot {self.cap[tag]} B, own head sums for {HCKS_CHUNKS} chunks)")
        kind, fwd = self.fault.get(tag, (0, -1))
        return self.mod.ring_chunks(self.send_base + off, n, tag, self.seq_ptr, self.bell[tag], self._kring(tag),
                                    self.ringst.data_ptr() + 16 * TAGS.index(tag), self.src_off0 + off, off, TIMEOUT_NS,
                                    self.status_d, hin, hw, self.hcks_c.data_ptr(), HCKS_CHUNKS, self.ls_status or 0,
                                    self.ctl.data_ptr(), kind, fwd)

    def _gather_chunks(self, tag, off, out, T, half_bytes, first, head) -> int:
        """2.0 (B): the wait for the peer's message by chunks, the whole rows and the checks by chunk (the head input
        compared with this station's own sums when `head` was given; its shape gives the message's layout, as the
        sender's)."""
        return self.mod.gather_chunks(self.send_base + off, self.land_base + off, out.data_ptr(), T, half_bytes, first,
                                      tag, self.seq_ptr, TIMEOUT_NS, self.status_d, self.ok.data_ptr(),
                                      self.hcks_c.data_ptr() if head is not None else 0,
                                      head.numel() if head is not None else 0, self.rflag.data_ptr())

    def g_exchange(self, T, mine, out, lo, plo=None, head=None) -> None:
        H2 = mine.shape[1]
        n = T * H2 * 2
        off = self.off[TAG_G][self.n[TAG_G] & 1]
        self.n[TAG_G] += 1
        if self.n_ranks == 2 and CHECK:                    # 2.0 (B): the checked form, by chunks
            rc = self._ring_chunks(TAG_G, off, n, head)
            rc |= self._gather_chunks(TAG_G, off, out, T, H2 * 2, 1 if lo < plo else 0, head)
        elif self.n_ranks == 2:
            rc = self._ring(TAG_G, off, n)
            rc |= self._gather(TAG_G, off, out, T, H2 * 2, 1 if lo < plo else 0, self.ok)
        else:
            rc = self._ring(TAG_G, off, n)
            rc |= self._gather_n(TAG_G, off, out, T, self.ok)
        if rc:
            raise RuntimeError(f"K31_LS_VSPLIT: the logits exchange failed to launch ({rc})")

    # 2.0 (B): the verdict word of a step whose head neither station splits: posted before the full head (it crosses
    # beside the head's GEMM), checked after it, before the sampler takes the logits
    def w_post(self, T, head=None) -> None:
        off = self.off[TAG_W][self.n[TAG_W] & 1]
        if self._ring_chk(TAG_W, off, W_BYTES, head, verdict=int(T)):
            raise RuntimeError("K31_LS_VSPLIT: the verdict word failed to launch")

    def w_check(self, T, head=None) -> None:
        off = self.off[TAG_W][self.n[TAG_W] & 1]
        self.n[TAG_W] += 1
        if self.mod.verdict_check(self.land_base + off, int(T), TAG_W, self.seq_ptr, TIMEOUT_NS,
                                  self.hcks.data_ptr() if head is not None else 0, self.status_d):
            raise RuntimeError("K31_LS_VSPLIT: the verdict word's check failed to launch")

    def g_post(self, T, lo, plo=None) -> dict:
        """g_exchange without the wait and the whole rows (K31_VERIFY1=2): this station's shard on its way; where the
        shards are and what to await, and `finish`, which puts the rows together after all."""
        if self.n_ranks == 2:
            n = T * self.H2 * 2
            off = self.off[TAG_G][self.n[TAG_G] & 1]
            self.n[TAG_G] += 1
            if (self._ring_chk(TAG_G, off, n) if CHECK else self._ring(TAG_G, off, n)):
                raise RuntimeError("K31_LS_VSPLIT: the logits' message failed to launch")
            mine, theirs = self.send_base + off, self.land_base + off

            def finish(out):
                if (self._gather_chk(TAG_G, off, out, T, self.H2 * 2, 1 if lo < plo else 0, None) if CHECK else
                        self._gather(TAG_G, off, out, T, self.H2 * 2, 1 if lo < plo else 0, self.ok)):
                    raise RuntimeError("K31_LS_VSPLIT: the logits exchange failed to launch")
            # (the kernel polls the seq: 2.0's checked trailer holds it at +40, 1.9.1's at +0)
            return {"half": (mine, theirs) if lo < plo else (theirs, mine), "trailer": theirs + n + (40 if CHECK else 0),
                    "seq_ptr": self.seq_ptr, "status": self.status_d, "timeout_ns": TIMEOUT_NS, "tag": TAG_G,
                    "finish": finish}
        w_me = self.ranges[self.me][1] - self.ranges[self.me][0]
        n = T * w_me * 2
        off = self.off[TAG_G][self.n[TAG_G] & 1]
        self.n[TAG_G] += 1
        if self._ring(TAG_G, off, n):
            raise RuntimeError("K31_LS_VSPLIT: the logits' message failed to launch")
        shards = [0] * self.n_ranks
        shards[self.me] = self.send_base + off
        peer_trailers = []
        for p, r in enumerate(self.peer_ranks):
            shards[r] = self.land_bases[p] + off
            p_bytes = n if self.loop else T * (self.ranges[r][1] - self.ranges[r][0]) * 2
            peer_trailers.append(self.land_bases[p] + off + p_bytes)

        def finish_n(out):
            if self._gather_n(TAG_G, off, out, T, self.ok):
                raise RuntimeError("K31_LS_VSPLIT: the N-way logits exchange failed to launch")
        return {"n_ranks": self.n_ranks, "me": self.me, "shards": shards, "ranges": list(self.ranges),
                "peer_trailers": peer_trailers, "seq_ptr": self.seq_ptr, "status": self.status_d,
                "timeout_ns": TIMEOUT_NS, "tag": TAG_G, "finish": finish_n}

    def v_slots(self, T, lo, plo=None) -> dict:
        """K31_VERIFY1=3: this station's shard stays in its slot and no logits cross, unless `finish` is called after
        all: what the sampler's kernel needs to work on it and to send its two messages."""
        _outside(TAG_G)
        off = self.off[TAG_G][self.n[TAG_G] & 1]
        if self.n_ranks == 2:
            mine, me = self.send_base + off, 0 if lo < plo else 1
            msgs = []
            for tag in TAG_V:
                o = self.off[tag][self.n[tag] & 1]
                self.n[tag] += 1
                msgs.append(dict(slot=self.send_base + o, land=self.land_base + o, bell=self.bell[tag],
                                 ringst=self.ringst.data_ptr() + 16 * TAGS.index(tag), dst=o, src=self.src_off0 + o,
                                 tag=tag))

            fin = {"half": (mine, mine), "me": me, "msg": msgs, "ring_k": RING, "seq_ptr": self.seq_ptr,
                   "status": self.status_d, "timeout_ns": TIMEOUT_NS}

            def finish(out):                               # (2.0: with the head's rows, if logits_G gave them)
                self.g_exchange(T, out[:, :self.H2], out, lo, plo, head=fin.get("head"))
            fin["finish"] = finish
            return fin
        mine = self.send_base + off
        w_me = self.ranges[self.me][1] - self.ranges[self.me][0]
        msgs = []
        for tag in TAG_V:
            o = self.off[tag][self.n[tag] & 1]
            self.n[tag] += 1
            msgs.append(dict(slot=self.send_base + o, lands=[b + o for b in self.land_bases], bell=self.bell[tag],
                             ringst=self.ringst.data_ptr() + 16 * TAGS.index(tag), dst=o, src=self.src_off0 + o,
                             tag=tag))

        def finish_n(out):
            self.g_exchange(T, out[:, :w_me], out, lo)
        return {"n_ranks": self.n_ranks, "me": self.me, "mine": mine, "ranges": list(self.ranges), "msg": msgs,
                "ring_k": RING, "seq_ptr": self.seq_ptr, "status": self.status_d, "timeout_ns": TIMEOUT_NS,
                "finish": finish_n}

    # the drafter's head (K31_LS_VSPLIT_DRAFT): launched into its captured graph, so one slot: the next message is written
    # a whole forward later, which this station ends only with the peer, after the peer has read this one
    def d_slot(self, T, H2, device):
        off = self.off[TAG_D][0]
        return self.send_t[off:off + T * H2 * 2].view(torch.bfloat16).view(T, H2)

    def d_exchange(self, T, mine, out, lo, plo=None) -> None:
        H2 = mine.shape[1]
        n = T * H2 * 2
        if n + 16 > self.cap[TAG_D]:
            raise RuntimeError(f"K31_LS_VSPLIT_DRAFT: {T} rows of the drafter's head (slot {self.cap[TAG_D]} B)")
        off = self.off[TAG_D][0]
        rc = self._ring(TAG_D, off, n)
        if self.n_ranks == 2:
            rc |= self._gather(TAG_D, off, out, T, H2 * 2, 1 if lo < plo else 0, self.ok_d)
        else:
            rc |= self._gather_n(TAG_D, off, out, T, self.ok_d)
        if rc:
            raise RuntimeError(f"K31_LS_VSPLIT_DRAFT: the drafter's logits exchange failed to launch ({rc})")

    # the drafter's candidates (draftcand.py): this station's written into the send slot, all stations' read from the
    # slots in place; the drafter's head's tag and slot
    def c_slots(self, n: int) -> tuple:
        if n + 16 > self.cap[TAG_D]:
            raise RuntimeError(f"K31_DRAFT_CAND: a message of {n} B (slot {self.cap[TAG_D]} B)")
        off = self.off[TAG_D][0]
        return self.send_base + off, self.land_base + off

    def c_slots_n(self, max_n: int) -> tuple:
        if max_n + 16 > self.cap[TAG_D]:
            raise RuntimeError(f"K31_DRAFT_CAND: a message of {max_n} B (slot {self.cap[TAG_D]} B)")
        off = self.off[TAG_D][0]
        return self.send_base + off, [b + off for b in self.land_bases]

    def c_exchange(self, n: int) -> None:
        off = self.off[TAG_D][0]
        rc = self._ring(TAG_D, off, n)
        wait = self.mod.wait_fast if TAG_D in RING_TAGS else self.mod.wait
        rc |= wait(self.land_base + off, n, TAG_D, self.seq_ptr, TIMEOUT_NS, self.status_d, self.ok_d.data_ptr())
        if rc:
            raise RuntimeError(f"K31_DRAFT_CAND: the candidates' exchange failed to launch ({rc})")

    def c_exchange_n(self, my_bytes: int, peer_bytes: list) -> None:
        off = self.off[TAG_D][0]
        rc = self._ring(TAG_D, off, my_bytes)
        wait = self.mod.wait_fast_n if TAG_D in RING_TAGS else self.mod.wait_n
        pbytes = [my_bytes] * self.n_peers if self.loop else list(peer_bytes)
        rc |= wait([b + off for b in self.land_bases], pbytes, TAG_D, self.seq_ptr, TIMEOUT_NS, self.status_d,
                   self.ok_d.data_ptr())
        if rc:
            raise RuntimeError(f"K31_DRAFT_CAND: the N-way candidates' exchange failed to launch ({rc})")

    # an MLP's sum (K31_LS_MLP0, K31_LS_DRAFT_MLP): launched into a captured graph, one message a forward and tag, one slot
    def m_slot(self, T, H, device, tag=TAG_M):
        off = self.off[tag][0]
        return self.send_t[off:off + T * H * 2].view(torch.bfloat16).view(T, H)

    def m_exchange(self, T, mine, out, tag=TAG_M) -> None:
        """out [T, H] = canonical 0..N-1 sum of all stations' rows."""
        n = T * mine.shape[1] * 2
        if n + 16 > self.cap[tag]:
            raise RuntimeError(f"K31_LS_MLP0: {T} rows (slot {self.cap[tag]} B)")
        off = self.off[tag][0]
        rc = self._ring(tag, off, n)
        if self.n_ranks == 2:
            wait = self.mod.wait_fast if tag in RING_TAGS else self.mod.wait
            rc |= wait(self.land_base + off, n, tag, self.seq_ptr, TIMEOUT_NS, self.status_d, self.ok_m.data_ptr())
            rc |= self.mod.add(self.send_base + off, self.land_base + off, out.data_ptr(), n, self.ok_m.data_ptr())
        else:
            peers = [b + off for b in self.land_bases]
            wait = self.mod.wait_fast_n if tag in RING_TAGS else self.mod.wait_n
            rc |= wait(peers, [n] * self.n_peers, tag, self.seq_ptr, TIMEOUT_NS, self.status_d, self.ok_m.data_ptr())
            rc |= self.mod.add_n(self.send_base + off, peers, out.data_ptr(), n, self.n_ranks, self.me,
                                 self.ok_m.data_ptr())
        if rc:
            raise RuntimeError(f"K31_LS_MLP0: the exchange failed to launch ({rc})")

    # K31_LS_DRAFT_MLP: an MLP's FP32 partial sums, sent by the down's kernel itself (shi8.cu's ShArgs::Send), one slot a tag
    def l_send(self, T, H, tag):
        """What the down's kernel needs to leave its rows [T, H] FP32 in the tag's send slot and send them."""
        from . import shhalf
        _outside(tag)
        if T * H * 4 + 32 > self.cap[tag]:
            raise RuntimeError(f"K31_LS_DRAFT_MLP: {T} rows (slot {self.cap[tag]} B)")
        off, i = self.off[tag][0], TAGS.index(tag)
        return shhalf.ShSend(slot=self.send_base + off, bell=self.bell[tag], ringst=self.ringst.data_ptr() + 16 * i,
                             plan=self.plan0.data_ptr(), seq_ctr=self.seq_ptr, cnt=self.cnt_l.data_ptr() + 4 * i,
                             status=self.status_d, dst_base=off, timeout_ns=TIMEOUT_NS, src_off=self.src_off0 + off, ring_k=RING,
                             tag=tag, f32=1)

    def l_sum(self, T, H, out, tag) -> None:
        """out [T, H] BF16 = canonical 0..N-1 sum of all stations' FP32 rows, once they are there."""
        off = self.off[tag][0]
        if self.n_ranks == 2:
            rc = self.mod.sum32(self.send_base + off, self.land_base + off, out.data_ptr(), T * H, tag, self.seq_ptr,
                                TIMEOUT_NS, self.status_d)
        else:
            peers = [b + off for b in self.land_bases]
            rc = self.mod.sum32_n(self.send_base + off, peers, out.data_ptr(), T * H, tag, self.seq_ptr, TIMEOUT_NS,
                                  self.status_d, self.n_ranks, self.me)
        if rc:
            raise RuntimeError(f"K31_LS_DRAFT_MLP: the sum's kernel failed to launch ({rc})")

    def failure(self):
        """A receive that timed out or a ring that gave up since the last call (mapped host memory: no CUDA call), as
        a message, else None. The peer's half or blocks of that step never arrived: the stations' samples may
        differ from there on."""
        s = self.status.tolist()
        cur = (s[WS_TIMEOUT], s[WS_LOST], s[WS_HEAD], s[WS_PAYLOAD], s[WS_PEER])   # (1.9.1, H6: the tail's checks too)
        if cur == self.seen:
            return None
        self.seen = cur
        return self.line()

    def line(self) -> str:
        s = self.status.tolist()
        last = ""
        if s[0]:
            e, f = s[5] & 0xFFFFFFFF, s[6] & 0xFFFFFFFF
            last = f" (the last expected step {e >> 8} tag {e & 255}, found step {f >> 8} tag {f & 255})"
        sp = ""
        if self.spans_h:                                   # (since start: to the ring / to the peer's message / unpacked)
            v = (ctypes.c_uint64 * (4 * len(TAGS))).from_address(self.spans_h)
            sp = "".join(f", {name} {v[4 * i] / n / 1e3:.1f} + {v[4 * i + 1] / n / 1e3:.1f} + {v[4 * i + 2] / n / 1e3:.1f} us"
                         for i, name in ((1, "S1"), (2, "S1b"), (3, "S2")) for n in (v[4 * i + 3],) if n)
        out = "".join(f", {k} with tag {t}" for t, k in sorted(OUTSIDE.items()))
        tail = _tail(s)                                    # (1.9.1, H6; 2.0, B: path G and the verdict too)
        return (f"{s[3]} sent, {s[4]} received, {s[0]} timeouts{last}, rings that waited for the proxy {s[1]} (gave up "
                f"{s[2]}), proxy failures {self.lnk.lk.duo_proxy_failed(self.proxy)}{sp}{tail}"
                + (f"; launched while this station ran alone (HOME){out}" if out else ""))


# ------------------------------------------------------------------------------------------- vLLM's sampler, wrapped
_ARGS = {
    "_compute_local_logits_stats_kernel": ("target_local_argmax_ptr", "target_local_argmax_stride",
                                           "target_local_max_ptr", "target_local_max_stride",
                                           "target_local_sumexp_ptr", "target_local_sumexp_stride",
                                           "draft_local_max_ptr", "draft_local_max_stride",
                                           "draft_local_sumexp_ptr", "draft_local_sumexp_stride",
                                           "target_logits_ptr", "target_logits_stride"),
    "_compute_local_residual_mass_kernel": ("local_residual_mass_ptr", "local_residual_mass_stride"),
    "_resample_kernel": ("resampled_local_argmax_ptr", "resampled_local_argmax_stride", "resampled_local_max_ptr",
                         "resampled_local_max_stride"),
}


class _Hooked:
    """One of rejection_sampler_utils's kernels: the stock launch, then (on a path-S step of the calling thread's
    VSplit) this station's exchange of the blocks it computed."""

    def __init__(self, inner, name):
        self.inner, self.name = inner, name

    def __getitem__(self, grid):
        launch = self.inner[grid]

        def run(*args, **kw):
            r = launch(*args, **kw)
            vs = _cur()
            if vs is not None and vs.ctx is not None:
                vs.after_kernel(self.name, grid, args, kw)
            return r
        return run

    def __getattr__(self, name):
        return getattr(self.inner, name)


_INSTALLED = []


def install() -> None:
    """The kernel hooks in vLLM's rejection_sampler_utils and the rejection_sample wrapper in rejection_sampler (once;
    refuses if the kernels' leading arguments are not the ones the exchanges read)."""
    if _INSTALLED:
        return
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu
    for name, want in _ARGS.items():
        k = getattr(rsu, name)
        names = getattr(k, "arg_names", None)
        if not names:                                      # (Triton's interpreter: the Python function's parameters)
            import inspect
            names = list(inspect.signature(getattr(k, "fn", k)).parameters)
        names = tuple(names[:len(want)])
        if names != want:
            raise RuntimeError(f"K31_LS_VSPLIT: {name}'s arguments begin {names}, not {want}: this vLLM's rejection "
                               f"sampler is not the one the split was written for")
        setattr(rsu, name, _Hooked(k, name))
    orig = rs_mod.rejection_sample

    def rejection_sample(target_logits, draft_logits_cache, draft_sampled, *a, **kw):
        vs = _cur()
        if vs is None or vs.step != "S":
            return orig(target_logits, draft_logits_cache, draft_sampled, *a, **kw)
        if vs.ctx is not None or vs.s_calls:
            raise RuntimeError("K31_LS_VSPLIT: two rejection samplings in one path-S step")
        vs.ctx = {"draft": draft_sampled, "V": target_logits.shape[1]}
        try:
            return orig(target_logits, draft_logits_cache, draft_sampled, *a, **kw)
        finally:
            vs.ctx = None
            vs.s_calls += 1
    rs_mod.rejection_sample = rejection_sample
    _INSTALLED.append((rsu, rs_mod, orig))


# ------------------------------------------------------------------------------------------------------- the split
class VSplit:
    """This station's half of the head and the two paths. `runner`: vLLM's GPU model runner (V2), or None in tests
    (then the head weight and the wire are given)."""

    def __init__(self, ls, runner=None, weight=None, wire=None, norm=None, me=None, rows=ROWS, log=_LOG, i8=None,
                 n_ranks=None):
        self.ls, self.log, self.rows = ls, log, rows
        self.n_ranks = int(getattr(ls, "n_ranks", 2) if n_ranks is None else n_ranks)
        self.me = ls.me if me is None else me
        install()
        self.lm = None
        if runner is not None:
            m = runner.model
            lm = getattr(m, "language_model", m)
            lp = getattr(lm, "logits_processor", None)
            head = getattr(lm, "lm_head", None)
            if head is None or lp is None or not hasattr(lm, "needs_norm_in_logits"):
                raise RuntimeError("K31_LS_VSPLIT: the target model has no lm_head / logits_processor / "
                                   "needs_norm_in_logits (Kimi K3's compute_logits)")
            if lp.soft_cap is not None or lp.scale != 1.0 or lp.logits_as_input or \
                    lp.head_dtype not in (None, torch.bfloat16) or getattr(head, "tp_size", 1) != 1:
                raise RuntimeError("K31_LS_VSPLIT: the head's logits processor scales, caps or gathers")
            weight = head.weight
            if lp.org_vocab_size != weight.shape[0]:
                raise RuntimeError(f"K31_LS_VSPLIT: a padded head ({weight.shape[0]} rows, {lp.org_vocab_size} tokens)")
            self.lm = lm
        self.norm = norm
        if weight.dtype != torch.bfloat16 or weight.dim() != 2:
            raise RuntimeError(f"K31_LS_VSPLIT: the head is {weight.dtype} {tuple(weight.shape)}, not BF16")
        self.V = V = weight.shape[0]
        if self.n_ranks == 2 and (V % (2 * STATS_BLOCK) or V % (2 * RESAMPLE_BLOCK)):
            raise RuntimeError(f"K31_LS_VSPLIT: a vocabulary of {V} does not split on 8,192-token blocks")
        try:
            self.ranges = [vocab_range(r, self.n_ranks, V) for r in range(self.n_ranks)]
        except ValueError as ex:
            raise RuntimeError(f"K31_LS_VSPLIT: {ex}") from ex
        self.lo, self.hi = self.ranges[self.me]
        self.w = self.hi - self.lo
        self.max_w = max_vocab_shard(self.n_ranks, V)
        self.H2 = self.w
        self.plo = self.ranges[1 - self.me][0] if self.n_ranks == 2 else self.ranges[0 if self.me else 1][0]
        self.Wh = weight[self.lo:self.hi]                  # a view: this station's shard of the head (hbmfree.py: None)
        self.i8 = None if i8 is None else i8.part(self.lo, self.hi)   # (K31_HEAD_W8: of the int8 copy, a w8i.I8W)
        self.i8d = None                                    # the drafter's shard (bind_draft)
        self.wire = wire if wire is not None else CudaWire.connect(ls, rows, self.max_w, weight.device, V=V)
        self.step = None                                   # "G" / "S" while this station samples a split step
        self.lazy = False                                  # ... whose logits stay in the wire's slots (verify1.py)
        self.head_cks = None                               # (1.9.1, H6: _head_cks's buffer)
        self.ctx = None
        self.s_calls = 0
        self.counts = {"G": 0, "S": 0, "one": 0, "big": 0}
        self.why_g = {}
        self.runner = None
        if runner is not None:
            self.bind(runner)
        if isinstance(self.wire, CudaWire):
            log(f"K31_LS_VSPLIT: the head across {self.n_ranks} ranks{' in int8' if self.i8 is not None else ''}, "
                f"this station [{self.lo}, {self.hi}) ({self.w} tokens) of {V}; mode {MODE}; "
                f"rows {MIN_ROWS}-{rows}"
                + ("; path G's messages and the verdict word of the steps not split checked (2.0: digests and head "
                   "input checksums, path G's by chunk)" if CHECK and self.n_ranks == 2 else "")
                + f"; proxy on core {self.wire.core} "
                f"({self.wire.moved} threads moved off it), connected in {self.wire.connect_s:.1f} s; slots: "
                f"{self.wire.region / 2**20:.1f} MiB per side")
            threading.Thread(target=self._monitor, name="k31-vsplit-monitor", daemon=True).start()

    # --- the head
    def _normed(self, h):
        if self.lm is not None and self.lm.needs_norm_in_logits:
            return self.lm.model.norm(h, None)
        return self.norm(h) if self.norm is not None else h

    def logits_G(self, h):
        h = self._normed(h)
        T = h.shape[0]
        two = self.wire.n_ranks == 2
        cks = self._head_cks(h) if (VERIFY and self.lazy and two) else None   # (1.9.1, H6)
        head = _rows16(h) if (two and CHECK) else None    # 2.0 (B): the rows path G's message checks (its checksum)
        mine = self.wire.g_slot(T, self.H2, h.device)
        if self.i8 is not None and (T <= I8_ROWS or self.Wh is None):
            self.i8(h, out=mine, gemv=True)
        else:
            torch.mm(h, self.Wh.t(), out=mine)
        for f in AFTER_HEAD:
            f()
        out = torch.empty(T, self.V, dtype=torch.bfloat16, device=h.device)
        if self.lazy:                                      # (K31_VERIFY1=2, 3: the sampler's kernel reads the halves in place)
            out._k31_halves = (self.wire.v_slots if VERIFY else self.wire.g_post)(T, self.lo, self.plo)
            if VERIFY and two:                             # 1.9.1 (H6): its messages carry the head's input checksum
                out._k31_halves.update(cks=cks, ls_status=getattr(self.ls, "status_d", None),
                                       head=head)          # (2.0: for path G after all, the finish)
        else:
            self.wire.g_exchange(T, mine, out, self.lo, self.plo, head=head)
        return out

    def _head_cks(self, h):
        """1.9.1 (H6): this forward's head input checksum (duok_cksum_rows, the MoE trailers' sums, over the BF16 rows the half
        head reads, the lockstep's real rows only) into a buffer the sampling kernel reads; its address, or None. One buffer:
        on this stream forward n + 1's head runs after forward n's sampling kernel has read it."""
        dk = getattr(self.ls, "dk", None)
        if dk is None or getattr(self.ls, "ntok", None) is None:
            return None
        if self.head_cks is None:
            self.head_cks = torch.zeros(2, dtype=torch.int64, device=h.device)
        hh = h.contiguous()
        rc = dk.duok_cksum_rows(torch.cuda.current_stream().cuda_stream, hh.data_ptr(), hh.numel(), self.head_cks.data_ptr(),
                                self.ls.ntok.data_ptr(), hh.shape[-1], 0)
        if rc:
            raise RuntimeError(f"K31_LS_VSPLIT: the head input checksum failed to launch ({rc})")
        return self.head_cks.data_ptr()

    def logits_S(self, h):
        h = self._normed(h)
        out = torch.empty(h.shape[0], self.V, dtype=torch.bfloat16, device=h.device)
        if self.i8 is not None and (h.shape[0] <= I8_ROWS or self.Wh is None):
            out[:, self.lo:self.hi] = self.i8(h, gemv=True)
        else:
            torch.mm(h, self.Wh.t(), out=out[:, self.lo:self.hi])   # (the other half: the peer's blocks cross later)
        for f in AFTER_HEAD:
            f()
        return out

    # --- the drafter's head (K31_LS_VSPLIT_DRAFT)
    def draft_logits(self, h, whole):
        """The drafter's base logits [T, V] of its rows h: this station's int8 half and the peer's, in the captured graph
        or while the engine serves; `whole` (the drafter's own head) at start-up's eager steps, which the stations do not
        take together, and for other row counts."""
        T = h.shape[0]
        from . import duomode                              # (K31_DUO_MODES, one station alone: the whole head)
        if self.i8d is None or not 1 <= T <= DRAFT_ROWS or not duomode.lock_now() or \
                not (torch.cuda.is_current_stream_capturing() or getattr(self.ls, "serving", True)):
            return whole(h)
        mine = self.wire.d_slot(T, self.H2, h.device)
        self.i8d(h, out=mine, gemv=True)
        out = torch.empty(T, self.V, dtype=torch.bfloat16, device=h.device)
        self.wire.d_exchange(T, mine, out, self.lo, self.plo)
        return out

    def draft_half(self, h):
        """This station's half [T, V / 2] of the drafter's base logits, or None where draft_logits would take the whole
        head (draftcand.py: it exchanges the candidates alone). None also while this station runs alone (K31_DUO_MODES
        HOME, and the HOME graphs' capture): window LC3b's HOME exchanged candidates with a peer not in step, every
        drafter step waiting out its bound and reading a stale slot."""
        from . import duomode
        if self.i8d is None or not 1 <= h.shape[0] <= DRAFT_ROWS or not hasattr(self.wire, "c_slots") or \
                not duomode.lock_now() or \
                not (torch.cuda.is_current_stream_capturing() or getattr(self.ls, "serving", True)):
            return None
        return self.i8d(h, gemv=True)

    def bind_draft(self, model, i8) -> None:
        """The DSpark drafter's compute_draft_logits through the halves; i8: the int8 copy of the head it reads."""
        lp = getattr(model, "logits_processor", None)
        if lp is None or lp.scale != 1.0 or lp.soft_cap is not None or lp.org_vocab_size != self.V or i8.N != self.V:
            raise RuntimeError("K31_LS_VSPLIT_DRAFT: the drafter's logits processor scales or caps, or its vocabulary is "
                               "not the target's")
        self.i8d = i8.part(self.lo, self.hi)
        whole = model.compute_draft_logits
        model.compute_draft_logits = lambda hidden_states: self.draft_logits(hidden_states, whole)
        model._k31_vsplit = self
        self.log(f"K31_LS_VSPLIT_DRAFT: the drafter's vocabulary head by int8 halves, up to {DRAFT_ROWS} rows")

    # --- path S's exchanges, after the stock kernels
    def after_kernel(self, name, grid, a, kw) -> None:
        if name == "_compute_local_logits_stats_kernel":
            N, nblk = grid
            assert kw.get("BLOCK_SIZE") == STATS_BLOCK and nblk * STATS_BLOCK == self.V == self.ctx["V"], (grid, kw)
            if self.n_ranks == 2:
                b0, pb0, nb = self.lo // STATS_BLOCK, self.plo // STATS_BLOCK, self.H2 // STATS_BLOCK
                parts = [(a[0], b0, pb0, nb), (a[2], b0, pb0, nb), (a[4], b0, pb0, nb)]
                self.wire.s_exchange(TAG_S1, parts, N, (a[10], self.ctx["draft"]), self.lo, self.hi)
            else:
                self.wire.s_exchange_n(TAG_S1, [a[0], a[2], a[4]], STATS_BLOCK, N,
                                       (a[10], self.ctx["draft"]), self.ranges)
        elif name == "_compute_local_residual_mass_kernel":
            N, nblk = grid
            assert kw.get("BLOCK_SIZE") == STATS_BLOCK and nblk * STATS_BLOCK == self.V, (grid, kw)
            if self.n_ranks == 2:
                b0, pb0, nb = self.lo // STATS_BLOCK, self.plo // STATS_BLOCK, self.H2 // STATS_BLOCK
                self.wire.s_exchange(TAG_S1B, [(a[0], b0, pb0, nb)], N, None, self.lo, self.hi)
            else:
                self.wire.s_exchange_n(TAG_S1B, [a[0]], STATS_BLOCK, N, None, self.ranges)
        elif name == "_resample_kernel":
            R, nblk = grid
            assert kw.get("BLOCK_SIZE") == RESAMPLE_BLOCK and nblk * RESAMPLE_BLOCK == self.V, (grid, kw)
            if self.n_ranks == 2:
                b0, pb0, nb = self.lo // RESAMPLE_BLOCK, self.plo // RESAMPLE_BLOCK, self.H2 // RESAMPLE_BLOCK
                self.wire.s_exchange(TAG_S2, [(a[0], b0, pb0, nb), (a[2], b0, pb0, nb)], R, None, self.lo, self.hi)
            else:
                self.wire.s_exchange_n(TAG_S2, [a[0], a[2]], RESAMPLE_BLOCK, R, None, self.ranges)

    # --- which path a step takes (replicated state only: both stations decide alike)
    def mode_for(self, runner, input_batch, grammar_output):
        if not getattr(self.ls, "serving", True):
            return None
        T = int(input_batch.logits_indices.shape[0])
        if T == 0:
            return None
        if T < MIN_ROWS:
            self.counts["one"] += 1
            return None
        if T > self.rows:
            self.counts["big"] += 1
            return None
        if getattr(runner, "batch_sharder", None) is not None:
            return None
        why = self.why_not_s(runner, input_batch, grammar_output) if MODE != "gather" else "mode"
        if why:
            self.why_g[why] = self.why_g.get(why, 0) + 1
            return "G"
        return "S"

    def why_not_s(self, runner, input_batch, grammar_output):
        """None when the step's sampling reads no information across a row (path S), else the first reason."""
        from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
        if grammar_output is not None:
            return "grammar"
        rs = getattr(runner, "rejection_sampler", None)
        if input_batch.num_draft_tokens == 0 or rs is None:
            return "no drafts"
        if rs.fly_window_size or rs.synthetic_conditional_rates is not None or rs.watermark_key is not None or \
                rs.enable_adaptive_verification:
            return "verification mode"
        smp = rs.sampler
        if smp.compute_nans or smp.return_sampling_mask or smp.trace_replay_state is not None:
            return "sampler outputs"
        idx = input_batch.idx_mapping_np
        st = smp.sampling_states
        if st.max_num_logprobs(idx) != NO_LOGPROBS:
            return "logprobs"
        if smp.logprob_token_ids_state.max_num_token_ids(idx):
            return "logprob token ids"
        if np.any(smp.needs_logits_processing[idx]):
            if np.any(st.top_k.np[idx] != st.vocab_size) or np.any(st.top_p.np[idx] != 1.0):
                return "top-k / top-p"
            if np.any(st.min_p.np[idx] != 0.0):
                return "min-p"
            if len(smp.logits_processors) != 3:
                return "logits processors"
            tb = smp.thinking_budget_state
            if getattr(tb, "enabled", False) and np.any(tb.use_thinking_budget[idx]):
                return "thinking budget"
        dl = getattr(getattr(runner, "speculator", None), "draft_logits", None)
        if dl is not None and dl.values.shape[-1] != self.V:
            return "draft vocabulary"
        return None

    # --- 2.0 (B): the verdict word of a step whose head neither station splits
    def verdict_for(self, runner, input_batch) -> bool:
        """Whether this step, which keeps the full head on both stations, exchanges the verdict word: one logits row (a
        prompt's first token) or more than the split's rows, while the engine serves, between two stations. Replicated
        state only, as mode_for: both stations decide alike."""
        if not CHECK or self.wire.n_ranks != 2 or not hasattr(self.wire, "w_post"):
            return False
        if not getattr(self.ls, "serving", True) or getattr(runner, "batch_sharder", None) is not None:
            return False
        T = int(input_batch.logits_indices.shape[0])
        return T >= 1 and (T < MIN_ROWS or T > self.rows)

    def with_verdict(self, runner, orig, hidden_states, input_batch, grammar_output):
        """The step as vLLM samples it, its model's compute_logits wrapped for this one step: the verdict word with the
        checksum of the rows the head reads goes out before the full head, and the peer's is checked after it, before
        the sampler reads the logits. A failed check counts in the wire's status words, which duomode's watch reads
        before the step's tokens are taken. (Only the step's first compute_logits: one a step.)"""
        model = runner.model
        had = "compute_logits" in vars(model)
        prev = vars(model).get("compute_logits")
        stock = model.compute_logits
        vs, calls = self, [0]

        def logits_W(h):
            calls[0] += 1
            if calls[0] > 1:
                return stock(h)
            head = _rows16(h)
            vs.wire.w_post(h.shape[0], head)
            out = stock(h)
            vs.wire.w_check(h.shape[0], head)
            return out
        model.compute_logits = logits_W
        try:
            out = orig(hidden_states, input_batch, grammar_output)
        finally:
            if had:
                model.compute_logits = prev
            else:
                del model.compute_logits
        self.counts["verdict"] = self.counts.get("verdict", 0) + 1
        return out

    def bind(self, runner) -> None:
        """runner.sample wrapped (on the instance): a split step's logits come from this station's half (S) or from both
        halves (G); the sampler runs unchanged."""
        orig = runner.sample
        vs = self

        def sample(hidden_states, input_batch, grammar_output):
            from . import duomode
            if not duomode.lock_now():                     # K31_DUO_MODES, one station alone: its whole head
                return orig(hidden_states, input_batch, grammar_output)
            bad = None if duomode.ON else vs.wire.failure()   # (K31_DUO_MODES: its watch takes the engine home)
            if bad is not None:                            # (the earlier step's kernels have run: vLLM synced since)
                raise RuntimeError(f"K31_LS_VSPLIT: a message of an earlier step never arrived or never left; the "
                                   f"stations' sampled tokens may differ from there on. Wire: {bad}")
            mode = vs.mode_for(runner, input_batch, grammar_output)
            if mode is None:
                if vs.verdict_for(runner, input_batch):    # 2.0 (B): the full head, with the verdict word
                    return vs.with_verdict(runner, orig, hidden_states, input_batch, grammar_output)
                return orig(hidden_states, input_batch, grammar_output)
            model = runner.model
            had = "compute_logits" in vars(model)
            prev = vars(model).get("compute_logits")
            model.compute_logits = vs.logits_G if mode == "G" else vs.logits_S
            _TL.vs, vs.step, vs.s_calls = vs, mode, 0
            if mode == "G" and hasattr(vs.wire, "g_post"):
                from . import verify1
                vs.lazy = verify1.in_place(runner, input_batch, grammar_output)
            try:
                out = orig(hidden_states, input_batch, grammar_output)
            finally:
                vs.lazy = False
                if had:
                    model.compute_logits = prev
                else:
                    del model.compute_logits
                vs.step = None
                _TL.vs = None
            if mode == "S" and vs.s_calls != 1:
                raise RuntimeError(f"K31_LS_VSPLIT: a path-S step ran {vs.s_calls} rejection samplings (one expected)")
            vs.counts[mode] += 1
            return out
        runner.sample = sample
        self.runner = runner

    def line(self) -> str:
        c = self.counts
        why = ", ".join(f"{k} {v}" for k, v in sorted(self.why_g.items(), key=lambda kv: -kv[1]))
        return (f"vsplit: steps S {c['S']}, G {c['G']}{f' ({why})' if why else ''}, full head: one row {c['one']}, "
                f"over {self.rows} rows {c['big']}" + (f" (verdict words {c.get('verdict', 0)})" if CHECK else "")
                + f"; wire: {self.wire.line()}")

    def _monitor(self) -> None:
        last = None
        while True:
            time.sleep(10)
            s = self.line()
            if s != last:
                self.log(f"K31_LS_VSPLIT: {s}")
                last = s
