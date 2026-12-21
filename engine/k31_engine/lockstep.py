"""K31_LS, the sharded lockstep's MoE part: both stations run this engine on the same requests; every routed expert has
exactly one owner (owner.py), each station computes the picks of the experts it owns, and every MoE layer's two routed
latent partials cross both ways at once (duok.cu's k_x_send / k_x_recv), so both stations continue from the same
bf16(Q(C_A) + Q(C_B)). No pick list crosses: both stations run the router and top-k themselves (C1 / X0: bit-equal
across the two GB300s).

  K31_LS=A|B              this station (A dials, B listens; the rest is the same code)
  K31_LS_PEER=host:port   B's rendezvous (A dials it; B listens on its port); "loop" (tests): the station's queue pair
                          connected to itself, so it receives its own partials (the mechanics on one GB300)
  K31_LS_SPLIT=0.5        A's share of the hash space (owner.py)
  K31_LS_WIRE=0|1         BF16 partials, or int8 with one scale per row and 32 columns
  K31_LS_NCH=4            chunks per partial (one RDMA write each, posted as each chunk is written)
  K31_LS_CORE=6           the doorbell proxy's core; K31_LS_CORE_ONLY=1 (default): every other thread of the engine
                          process moves off it first, so the proxy has it to itself (give the container one more core
                          than the engine's own, e.g. CPUS=0-47,52 with K31_LS_CORE=52)

Every partial's trailer carries the sender's checksums of the layer's input h and of its owner table: a receiver
counts mismatches (a desync of the replicated inputs, or of the tables) in `status`, which the log line prints.
The step counter (on the device) tags every message, so a CUDA graph replays the right sequence. It advances at the
first MoE layer's exchange of every forward, on the forward's own stream (so graphs replay the increment): both
stations run the same forwards, while vLLM's engine steps are not the same on both (it calls execute_model for steps
that schedule nothing, as many as its timing gives; counting those desynchronized L2 and L3).
The status lives in mapped host memory: a monitor thread logs it every 5 s whenever it changed, even while a forward
waits; a receive that gives up records the sequence it expected and the one in its landing slot.
"""
import ctypes
import math
import os
import struct
import sys
import threading
import time

import torch

from . import owner as _owner

MAX_RANKS = 8
MAX_PEERS = MAX_RANKS - 1
RANKS = int(os.environ.get("K31_LS_RANKS", "2") or 2)
if not 2 <= RANKS <= MAX_RANKS:
    raise RuntimeError(f"K31_LS_RANKS={RANKS}: expected 2..{MAX_RANKS}")
ROLE = os.environ.get("K31_LS", "")
PEER = os.environ.get("K31_LS_PEER", "")
PEERS = os.environ.get("K31_LS_PEERS", "")
WIRE = int(os.environ.get("K31_LS_WIRE", "0") or 0)
# K31_LS_WIRE_BIG=1: prompt chunks (more than WIRE_BIG_ROWS rows) cross as int8 with one scale per row and 32 columns, about
# half the bytes of BF16 (both stations sum the same two rounded partials). Decode calls keep K31_LS_WIRE
WIRE_BIG = int(os.environ.get("K31_LS_WIRE_BIG", "0") or 0)
WIRE_BIG_ROWS = 64
NCH = int(os.environ.get("K31_LS_NCH", "4") or 4)
CORE = int(os.environ.get("K31_LS_CORE", "6") or 6)
CORE_ONLY = os.environ.get("K31_LS_CORE_ONLY", "1") == "1"
# the RDMA device of the direct link and its RoCE v2 address's index (duo.sh finds both from the link's address); unset,
# the port that carries K31_LS_PEER's address, found in sysfs (duo/rdmaaddr.py)
DEV = os.environ.get("K31_LS_DEV", "") or os.environ.get("K31_DUO_DEV", "")
GID = int(os.environ.get("K31_DUO_GID", "") or -1)
# K31_LS_DEV2=DEVICE (and its K31_LS_GID2; both stations alike): a second cable, on the card's other port. The second half of a
# prompt chunk's pieces (its columns) cross it, on a queue pair of their own; everything else keeps to the first
DEV2 = os.environ.get("K31_LS_DEV2", "")
GID2 = int(os.environ.get("K31_LS_GID2", "") or -1)          # (unset: DEV2's own RoCE v2 IPv4 entry)
# a receiver's liveness bound: a first request's JIT compiles may hold one engine for tens of seconds while the other
# already waits at an exchange
TIMEOUT_NS = int(float(os.environ.get("K31_LS_TIMEOUT_MS", "180000")) * 1e6)
# K31_LS_EAGER_TIMEOUT_MS: the bound of calls outside CUDA graphs (prompt chunks: the stations' per-layer work
# differs, and a new prompt shape may compile or load kernels), where K31_LS_TIMEOUT_MS is for the captured graphs
# (baked in at capture: K31_DUO_MODES runs them with 100 ms). Unset: the same bound
EAGER_TIMEOUT_NS = int(float(os.environ.get("K31_LS_EAGER_TIMEOUT_MS", "0") or 0) * 1e6) or TIMEOUT_NS
# K31_LS_UPST=1: decode blocks of up to 6 rows end in the staged up-projection (duo/upst.cu, k_up_rows): it holds the
# up-projection's int8 weights in shared memory before the peer's partial lands, then sums the partials, applies the
# routed norm and adds the shared output, in one kernel (the partial crosses as one BF16 chunk)
UPST = os.environ.get("K31_LS_UPST", "0") == "1"
# K31_LS_LEAN=1 (with K31_LS_UPST=1; docs/lean-x2.md, design review 10's move 1): a decode call of up to MAXT3 rows that
# ends in the band's fused finish sends its partial from that finish (rtxband_fused.cu band_finish_ls: the rows go into
# the send slot as they are finished, the doorbell is rung at its end, on a doorbell of its own), and the staged
# up-projection is its only receiver (exchange_lean: no send, no receive kernel). Every other call keeps the chunked
# exchange. With K31_LS_STAMPS=1 the phase stamps of docs/lean-x2.md go to DUMP_DIR/ls-phase-ROLE.bin
LEAN = os.environ.get("K31_LS_LEAN", "0") == "1"
# K31_LS_SHARED_HALF=1 (with K31_LS_LEAN=1; docs/shared-halves.md, round 10 move 2): on a lean call each station computes
# one of the two shared experts (shhalf.Half, views of the layer's weights) and sends its rows [T, 7168] as a second
# message (its own slot region and doorbell) right after them; k_up_rows adds the two halves. The forward's counter
# then advances at the start of its first MoE call (begin), before the shared side stream forks
SHARED_HALF = os.environ.get("K31_LS_SHARED_HALF", "0") == "1"
# K31_LS_JOINT_LEAN=1 (with K31_LS_JOINT=1 and the band's joint kernels): a decode batch of several requests sends its
# partial from the joint band finish (rtxband_fused.cu band_finish_joint_rows: the rows straight into the send slot, one
# message), so exchange() only receives.
JOINT_LEAN = os.environ.get("K31_LS_JOINT_LEAN", "0") == "1"
# K31_LS_KDA_HEADS=1 (docs/kda-heads.md, kdaheads.py): the KDA layers' decode by heads: A computes heads 0-47, B 48-95;
# the rows their o_proj takes cross as six messages per layer, one for each 8 heads (a slot region and doorbells of
# their own; the core, kdacore.cu, rings them, o_proj, i8rows.cu, waits for the peer's). Calls of more rows than KDA_ROWS
# take two alternating big slots
KDA_HEADS = os.environ.get("K31_LS_KDA_HEADS", "0") == "1"
KH = 48 * 128                          # a station's columns of those rows
KDA_COLS = 8 * 128                     # ... and a message's: a slot holds six of [T, 1024] BF16, each with 64 bytes behind
KDA_MSGS = KH // KDA_COLS              # it for its trailer
KDA_ROWS = int(os.environ.get("K31_LS_KDA_ROWS", "24") or 24)   # most rows of these messages
KDA_SLOTS = 4                          # a layer's slot is its index % 4: free again two KDA layers later (a station
#                                        sends layer k + 2 only after the peer's k + 1, sent after the peer read our k)
KDA_BIG = int(os.environ.get("K31_LS_KDA_BIG", "256") or 256)   # most rows of a big slot
# K31_LATE=1 (docs/late-tier.md, latetier.LsTier): a decode call's late rows (each station's own experts' late picks from
# its Grace pool, or zeros when its pool missed the bound) cross after the layer's receiver as a message of their own: a
# slot per (layer, call) of [T, 3584] BF16 (one chunk), [send | landing], its own doorbell. Both stations land the sum
# of the same two sent rows. The handshake carries the switch and a digest of each layer's late records (both alike;
# K31_LATE_BOUND_US is each station's own: it decides only what that station sends)
LATE = os.environ.get("K31_LATE", "0") not in ("", "0")
HS = 7168                              # the shared rows' width
PCOLS = 32                             # phase stamps per (layer, call): [0] h ready, [1] finish start, [2] the RTX's
                                       # answer known, [3] ring, [4..13] k_up_rows' stamps, [14] the band send's rows announced
                                       # (K31_BAND_ROWS_EARLY), [15] the sequence; with K31_HQ
                                       # the merged kernel's [16] last router share, [17] latent rows out, [18] end, the
                                       # routing front's [19] sums seen, [20] picks, [21] word, [22] hint out, [23] the
                                       # early word out (K31_FRONT_EARLY: the picks for the band's send); with
                                       # K31_BAND_SEND_AUX the band send's (rtxband_fused.cu FrontWait) [24] word seen,
                                       # [25] plan done, [26] latent rows seen, [27] joined, [28] stored and fenced, [29]
                                       # tag out; the band finish by parts' [30] / [31]: the RTX's own times of the call
                                       # (ns after it saw the tag: released | first worker << 32, sum stored | done << 32)
MAXT3 = 6
# K31_LS_LEAN_ROWS=8 (default 6): lean calls of up to 8 rows (two conversations of four rows, four of two). Beyond 6 rows
# the receiver is k_up_rows itself, also where it is launched ahead, but for K31_LS_UP_WARM=3 and 4 (duo/upst.cu: they
# hold 8, k_up_ahead has no room)
LEAN_ROWS = int(os.environ.get("K31_LS_LEAN_ROWS", "0") or 0) or MAXT3
if not 1 <= LEAN_ROWS <= 8:
    raise RuntimeError(f"K31_LS_LEAN_ROWS={LEAN_ROWS}: 1 to 8")
T_MAX = 8                              # decode-size calls: per-layer slots
TBIG = int(os.environ.get("K31_LS_TBIG", "4096") or 4096)    # prompt chunks (MAX_BATCHED: 2048): two alternating slots
# the first input-checksum mismatches (up to K31_LS_DUMPS, default 3): the call's first K31_LS_DUMP_ROWS (64) rows of h
# and its header go to K31_LS_DUMP_DIR (default /kl) as ls-dump-ROLE-sSTEP-tTAG.bin (duo/lsdump.py compares two)
DUMPS = int(os.environ.get("K31_LS_DUMPS", "3") or 0)
DUMP_ROWS = int(os.environ.get("K31_LS_DUMP_ROWS", "64") or 64)
DUMP_DIR = os.environ.get("K31_LS_DUMP_DIR", "/kl")
DUMP_MAGIC = 0x4C53444D50
# 1.9.1 (the receive's premise, docs/word-ring.md): every exchange polls the last word of one RDMA write and then reads the
# bytes before it. K31_LS_REQUIRE_ORDER=1 refuses to start when a queue pair does not say it places a write's data in order
# as a whole message (ibv_query_qp_data_in_order, duolink.cc); without it (the default) the answer is logged, loudly if not
REQUIRE_ORDER = os.environ.get("K31_LS_REQUIRE_ORDER", "0") == "1"
# 2.0, tests only (the forced-fault units): K31_LS_TEAR=N[:SKIP] makes this station's proxy send the N-th message to the
# peer's slot of the last MoE layer's first call (decode, the lean slot) without its first SKIP bytes (default 64): the
# peer's landing keeps the previous forward's bytes there under a fresh trailer, a torn landing made on purpose, which
# the head's checks of that step must count on both stations (vsplit.py, 2.0's B). Two stations only
TEAR = os.environ.get("K31_LS_TEAR", "")


def _tear_spec(spec: str) -> tuple:
    """K31_LS_TEAR's (n, skip)."""
    n, _, skip = spec.partition(":")
    if not n.isdigit() or int(n) < 1 or (skip and (not skip.isdigit() or int(skip) % 16 or int(skip) < 16)):
        raise RuntimeError(f"K31_LS_TEAR={spec!r}: N[:SKIP], N >= 1 the message, SKIP a multiple of 16 bytes (tests only)")
    return int(n), int(skip or 64)


def _card_order(lnk, q) -> str:
    """2.0 (G, information only): the card's own answer for queue pair q, read through DEVX (duolink.cc
    duo_qp_card_order: the queue pair context's data_in_order bit and the device's qp_data_in_order capability), as
    text."""
    g = getattr(lnk.lk, "duo_qp_card_order", None)
    if g is None:
        return "not read (an older libduolink)"
    qpc, cap = ctypes.c_int(-1), ctypes.c_int(-1)
    buf = ctypes.create_string_buffer(512)
    try:
        g(q, ctypes.byref(qpc), ctypes.byref(cap), buf, 512)
    except Exception as ex:                                # noqa: BLE001  (information only: never stops a start)
        return f"not read ({type(ex).__name__}: {ex})"
    how = buf.value.decode(errors="replace")
    if qpc.value < 0:
        return f"not read: {how}"
    return (f"{'in order' if qpc.value else 'no guarantee'} (the queue pair's data_in_order {qpc.value}, the device's "
            f"qp_data_in_order {cap.value if cap.value >= 0 else 'not read'}; {how})")


def _order_check(lnk, qs, names, me: str = "", what: str = "the lockstep's queue pair", dev: str = "") -> None:
    """Log each queue pair's RDMA-write data placement (1.9.1): libibverbs' answer, the one K31_LS_REQUIRE_ORDER=1 reads
    (refused unless whole messages), and since 2.0 the card's own, read through DEVX (information only). Both describe
    the peer's writes INTO this station's queue pair (ibv_query_qp_data_in_order(3)): names are the peers, me this
    station."""
    f = getattr(lnk.lk, "duo_qp_in_order", None)
    for q, name in zip(qs, names):
        caps = int(f(q)) if f is not None else -2
        note = "; before rdma-core 60 it answers 0 on any host but x86 without asking the card" if caps == 0 else ""
        lib = {-2: "not read (an older libduolink)", -1: "not offered by this libibverbs"}.get(
            caps, ("whole messages" if caps & 1 else "128-byte aligned pieces only" if caps & 2 else "no guarantee")
            + f" (caps {caps}{note})")
        whole = caps >= 0 and bool(caps & 1)
        _LOG(f"K31_LS: RDMA writes from {name}{' into ' + me if me else ''} placed in order ({what}"
             f"{', ' + dev if dev else ''}): libibverbs: {lib}; the card: {_card_order(lnk, q)}" + (
                 "" if whole else "; the exchanges poll a write's last word and read the bytes before it: NOT ESTABLISHED "
                 "by libibverbs on this queue pair (K31_LS_REQUIRE_ORDER=1 refuses to start)"))
        if REQUIRE_ORDER and not whole:
            raise RuntimeError(f"K31_LS_REQUIRE_ORDER=1: libibverbs does not say that {what} places {name}'s RDMA writes "
                               f"in order as whole messages ({lib})")
# K31_LS_STAMPS=1 (diagnostics): every (layer, call) slot's ring times (stamps_s [slot, chunk]) and first sights of the
# peer's trailers (stamps_r [slot, chunk]; [slot, nch] the receive's end), GPU global timer ns
STAMPS = os.environ.get("K31_LS_STAMPS", "0") == "1"
# with K31_LS_STAMPS=1, every K31_LS_STAMP_DUMP_S seconds (default 5; 0: never) the monitor appends one snapshot of both
# stamp arrays to DUMP_DIR/ls-stamps-ROLE.bin: a header (<dqqqq: time, engine steps, exchanges, slots, columns), then
# stamps_s and stamps_r as int64 [slots, columns] (slot = layer index x K31_LS_CALLS + call; columns = the chunks, then
# the receive's end). Per side, first sight - own ring (one GPU clock) is how long that receive waited for its peer;
# a snapshot taken mid-forward pairs a new ring with an older sight (negative: dropped). duo/lsstamps.py reads them.
# (v3 files, ls-stamps3-ROLE.bin, carry round 9 stage 0's per-call counts after the stamps when hook.py set them.)
STAMP_DUMP_S = float(os.environ.get("K31_LS_STAMP_DUMP_S", "5") or 0)
# K31_LATE_STAMPS' ring (latetier.py, DUMP_DIR/late-kst-ROLE.bin) on a cadence of its own: K31_LATE_KST_DUMP_S seconds
# (default K31_LS_STAMP_DUMP_S's; at least the monitor's 5 s). The ring holds 64 latched forwards (with
# K31_LS_STAMP_MASK=31 about 33 s of C1 decode), so 20 s loses none; each snapshot is 2 MiB.
KST_DUMP_S = float(os.environ.get("K31_LATE_KST_DUMP_S", "") or STAMP_DUMP_S)
# the stamps are latched: written only on forwards whose step & K31_LS_STAMP_MASK is 0 (default 127: one forward in
# 128, the same forwards on both stations), each slot with its message's sequence (step x 256 + layer tag) in column
# nch + 1 of both arrays (stamps_r's column nch is the receive's end), so the two stations' records pair by sequence
STAMP_MASK = int(os.environ.get("K31_LS_STAMP_MASK", "127") or 0)
# each chunk's doorbell is a ring-mode channel: K31_LS_RING descriptors after the bell's line (the proxy posts every
# ring since its last; a send reads the host's ack only when that many rings are outstanding: no host-memory round
# trip on the common ring, L7's 7 us send)
RING_K = int(os.environ.get("K31_LS_RING", "16") or 16)
# K31_LS_WORD=1|2 (round 12; off): word mode (duo/duolink.h DUO_RING_WORD). A ring is one 64-bit store that says which
# ring, how many bytes and where, so the send kernels write no descriptor and make no system fence: 1 = the message
# released at device scope (fence.release.gpu), then the word; 2 = the word by st.async.release.sys. Both stations
# must agree only with themselves (the wire is the same). Every region on one path, as K31_LS_DD=1 has it (the first
# registration decides). 1.6: off by default; window W1 measured =2 on 12-12 (docs/word-ring.md, test_ringsites_cpu.py)
WORD = int(os.environ.get("K31_LS_WORD", "0") or 0)
RING_ARG = RING_K | (0x80000000 if WORD else 0) | (0x40000000 if WORD == 2 else 0)   # a channel's ring, a kernel's ring_k
# K31_FIN_PARTS=1 (docs/tail.md): the finish of a call launched ahead sets a flag per half row (H bytes of the message)
# behind the lean bell's descriptors, and the proxy posts the message once they are all there (band_finish_parts)
FIN_PARTS = os.environ.get("K31_FIN_PARTS", "0") == "1"
H = 3584                               # the routed latent width
MAGIC = 0x4C534B34                     # "LSK4" (N = 2: a slot per call of a layer; the stations tell each other how CUDA
                                       # loads their kernels, and which KDA input projection folder they loaded)
HELLO = "<IIIIIIIIQIQ"                  # the N = 2 handshake: MAGIC, layers, chunks, wire, slot, calls, role, loading, owner
                                       # table checksum, switches, the K31_INPROJ_DIR folder (inprojfile.digest())
MAGIC_N = 0x4C534E34                   # "LSN4" (N > 2 handshake with n_ranks, expected_peer_rank and the K31_INPROJ_DIR
                                       # folder; a value of its own: 1.7's N = 2 handshake took "LSK4")
_HS_N_FMT = "<IIIIIIIIIIQIQ"           # magic, n_layers, nch, wire, slot, calls, me, n_ranks, exp_peer, loading, cks, flags,
                                       # the K31_INPROJ_DIR folder (inprojfile.digest(), 0 = none)
# a decode split runs a batch of 9-40 rows as up to 8 calls per MoE layer: each call has its own send and landing
# slots (with one slot per layer, a station ahead of its peer sent call k + 1 into the slot before the peer had read
# call k there, and the peer took it for call k: L4 / L5's input checksum mismatches)
CALLS = int(os.environ.get("K31_LS_CALLS", "8") or 8)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
LOADING = {1: "eagerly", 2: "lazily"}


def parse_rank(role, n_ranks: int = None) -> int:
    """Parse a station role ('A'..'H' or 0..n_ranks-1) into its integer global rank in 0..n_ranks-1."""
    nr = RANKS if n_ranks is None else int(n_ranks)
    if not 2 <= nr <= MAX_RANKS:
        raise ValueError(f"K31_LS_RANKS={nr}: expected 2..{MAX_RANKS}")
    if isinstance(role, bool):
        raise ValueError(f"K31_LS={role!r}: invalid rank")
    if isinstance(role, int):
        me = role
    else:
        s = str(role).strip()
        if not s:
            raise ValueError(f"K31_LS={role!r}: empty rank")
        if s.isdigit():
            me = int(s)
        elif len(s) == 1 and "A" <= s <= "H":
            me = ord(s) - ord("A")
        else:
            raise ValueError(f"K31_LS={role!r}: expected A..{_owner.rank_name(nr - 1)} or 0..{nr - 1}")
    if not 0 <= me < nr:
        raise ValueError(f"K31_LS={role!r} (rank {me}) out of range 0..{nr - 1} for n_ranks={nr}")
    return me


def parse_split(raw, n_ranks: int = None):
    """Parse K31_LS_SPLIT: scalar float for N=2; None/'uniform' or N-1 ordered floats in [0, 1] for N>2."""
    nr = RANKS if n_ranks is None else int(n_ranks)
    if not 2 <= nr <= MAX_RANKS:
        raise ValueError(f"K31_LS_RANKS={nr}: expected 2..{MAX_RANKS}")
    if raw is None:
        return 0.5 if nr == 2 else None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() == "uniform":
            return 0.5 if nr == 2 else None
        if s.lower().startswith("uniform:"):
            k = int(s.split(":", 1)[1])
            if k != nr:
                raise ValueError(f"K31_LS_SPLIT={raw!r} does not match n_ranks={nr}")
            return 0.5 if nr == 2 else None
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != nr - 1:
            raise ValueError(f"K31_LS_SPLIT={raw!r}: expected {nr - 1} threshold(s) for n_ranks={nr}")
        vals = [float(p) for p in parts]
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if nr != 2:
            raise ValueError(f"K31_LS_SPLIT={raw!r}: scalar split is only valid for n_ranks=2 (got {nr})")
        vals = [float(raw)]
    else:
        vals = [float(x) for x in raw]
        if len(vals) != nr - 1:
            raise ValueError(f"K31_LS_SPLIT={raw!r}: expected {nr - 1} threshold(s) for n_ranks={nr}")
    for v in vals:
        if not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise ValueError(f"K31_LS_SPLIT={raw!r}: threshold {v} outside [0, 1]")
    for i in range(len(vals) - 1):
        if vals[i] > vals[i + 1]:
            raise ValueError(f"K31_LS_SPLIT={raw!r}: thresholds must be non-decreasing")
    return vals[0] if nr == 2 else tuple(vals)


SPLIT = parse_split(os.environ.get("K31_LS_SPLIT", ""), RANKS)


def build_owners(layers, split=None, n_ranks: int = None) -> _owner.Owners:
    """Shared Owners constructor used by LockStep, hook._own_experts, and K31_RES_PLAN_SOLO."""
    nr = RANKS if n_ranks is None else int(n_ranks)
    if split is None:
        sp = SPLIT if nr == RANKS else parse_split(None, nr)
    else:
        sp = parse_split(split, nr)
    return _owner.Owners(layers, split=sp, n_ranks=nr)


def _parse_endpoint(ep: str, default_dev: str, default_gid: int) -> tuple:
    """Parse host:port[@dev[:gid]] -> (host, port, dev, gid)."""
    s = ep.strip()
    dev_s, gid_i = default_dev, default_gid
    if "@" in s:
        hp, dg = s.split("@", 1)
        if not dg:
            raise ValueError(f"K31_LS_PEERS: empty @dev in {ep!r}")
        if ":" in dg:
            dev_s, gid_s = dg.rsplit(":", 1)
            gid_i = int(gid_s)
        else:
            dev_s, gid_i = dg, -1
    else:
        hp = s
    if ":" not in hp:
        raise ValueError(f"K31_LS_PEERS: expected host:port in {ep!r}")
    host, port_s = hp.rsplit(":", 1)
    port = int(port_s)
    if not host or not 1 <= port <= 65535:
        raise ValueError(f"K31_LS_PEERS: invalid host:port in {ep!r}")
    return host, port, dev_s, gid_i


def parse_peers(peers_spec: str, me: int, n_ranks: int, legacy_peer: str = "", default_dev: str = "",
                default_gid: int = -1) -> tuple:
    """Parse K31_LS_PEERS (or legacy K31_LS_PEER for N=2 / loop[:N]) -> (is_loop, [peer_dict...]) in canonical
    ascending global-rank order. Validates peer count == n_ranks - 1, distinct ranks, and {me} | peers == 0..N-1."""
    nr = int(n_ranks)
    if not 2 <= nr <= MAX_RANKS:
        raise ValueError(f"K31_LS_RANKS={nr}: expected 2..{MAX_RANKS}")
    me = parse_rank(me, nr)
    raw = (peers_spec or "").strip()
    leg = (legacy_peer or "").strip()
    spec = raw or leg
    if not spec:
        raise ValueError("K31_LS needs K31_LS_PEERS (or K31_LS_PEER for N=2)")
    if spec == "loop" or spec.startswith("loop:"):
        if ":" in spec:
            k = int(spec.split(":", 1)[1])
            if k != nr:
                raise ValueError(f"K31_LS_PEERS={spec!r}: loop rank count {k} != n_ranks={nr}")
        peers = [{"rank": r, "host": "", "port": 0, "dev": default_dev, "gid": default_gid}
                 for r in range(nr) if r != me]
        return True, peers
    if not raw and leg:
        if nr > 2:
            raise ValueError(f"K31_LS_RANKS={nr} requires K31_LS_PEERS (RANK=host:port[@dev[:gid]],... or loop[:N])")
        host, port, dev_s, gid_i = _parse_endpoint(leg, default_dev, default_gid)
        return False, [{"rank": 1 - me, "host": host, "port": port, "dev": dev_s, "gid": gid_i}]
    seen = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"K31_LS_PEERS: expected RANK=host:port[@dev[:gid]], got {item!r}")
        r_str, ep = item.split("=", 1)
        r = parse_rank(r_str, nr)
        if r == me:
            raise ValueError(f"K31_LS_PEERS: peer entry {item!r} names this station's own rank {me}")
        if r in seen:
            raise ValueError(f"K31_LS_PEERS: duplicate peer rank {_owner.rank_name(r)} ({r})")
        host, port, dev_s, gid_i = _parse_endpoint(ep, default_dev, default_gid)
        seen[r] = {"rank": r, "host": host, "port": port, "dev": dev_s, "gid": gid_i}
    want_peers = set(range(nr)) - {me}
    if len(seen) != nr - 1 or set(seen) != want_peers:
        got_s = ",".join(_owner.rank_name(r) for r in sorted(seen))
        want_s = ",".join(_owner.rank_name(r) for r in sorted(want_peers))
        raise ValueError(f"K31_LS_PEERS: expected {nr - 1} peers {{{want_s}}} for rank {_owner.rank_name(me)} "
                         f"(n_ranks={nr}), got {{{got_s}}}")
    return False, [seen[r] for r in sorted(seen)]


def config_guard(n_ranks: int = None) -> None:
    """The refusals the settings alone decide (LockStep's first step; k31_engine/startguard.py runs it without a GPU)."""
    n = RANKS if n_ranks is None else int(n_ranks)
    if not 2 <= n <= MAX_RANKS:
        raise RuntimeError(f"K31_LS_RANKS={n}: expected 2..{MAX_RANKS}")
    if WORD and n > 2:                         # (a word holds one offset for the source and the landing: one peer only)
        raise RuntimeError(f"K31_LS_WORD={WORD} needs two stations (K31_LS_RANKS={n}): leave it unset")
    if LEAN and not UPST:
        raise RuntimeError("K31_LS_LEAN=1 needs K31_LS_UPST=1 (the staged up-projection is the lean path's receiver)")
    if SHARED_HALF and not LEAN:
        raise RuntimeError("K31_LS_SHARED_HALF=1 needs K31_LS_LEAN=1 (the halves meet in the lean path's receiver)")
    if LATE and n != 2:
        raise RuntimeError(f"K31_LATE: the late tier's message is the duo's (two stations); this lockstep has {n} ranks")
    # (the late tier's channel takes RING_ARG, as every lockstep channel; with word mode off, as quality mode runs, that
    #  is RING_K: its rings stay descriptors. The two together are not validated yet: refused; 1.9.1's profiles keep word
    #  mode off with the tier)
    if LATE and WORD:
        raise RuntimeError(f"K31_LATE with K31_LS_WORD={WORD}: the late tier is validated without word mode (quality "
                           f"mode, duo-quality.env, leaves it off); not offered together yet")


def check_nway_guards(n_ranks: int, env=None) -> None:
    """Fail closed when n_ranks > 2 if an intentionally N=2-only feature is enabled (KDA prompt-row split, DEV2, 1.6's
    prompt promotions by price, 1.8's copy drafts, 1.8's prompt landings beside the attention and their cap, 1.9's
    prompt fold)."""
    if int(n_ranks) <= 2:
        return
    src = os.environ if env is None else env
    bad = []
    prs = (src.get("K31_PROMPT_ROWS_SPLIT", "0") or "0").strip().lower()
    if prs not in ("", "0", "false", "off", "none", "dsa"):
        bad.append(f"K31_PROMPT_ROWS_SPLIT={src.get('K31_PROMPT_ROWS_SPLIT')} (only 'dsa' or off supported for N > 2)")
    if src.get("K31_LS_DEV2", "") or (env is None and DEV2):
        bad.append("K31_LS_DEV2 (N=2 only; use per-peer @dev[:gid] in K31_LS_PEERS)")
    # 1.6's prompt promotions by price (owner.Plan's price order, residency.PRICE_FILE): written and measured for two
    # stations; refused with more until a three-station window measures it (unset, empty or 0: off)
    if (src.get("K31_RES_PROMPT_PRICE", "") or "").strip() not in ("", "0"):
        bad.append(f"K31_RES_PROMPT_PRICE={src.get('K31_RES_PROMPT_PRICE')} (1.6's prompt promotions by price: "
                   f"measured with two stations only; set it empty or 0)")
    # 1.8's copy drafts (docs/copy-drafts.md): the copies, the segment rows and steps of more than 4 drafts (DRAFTS=7's
    # 8-row steps) were measured with two stations only; refused with more (unset, empty or 0: off). The same for the
    # rows by confidence's history rule (K31_DRAFTS_HIST, docs/rows-confidence.md: 8-row steps on confident stretches)
    for k in ("K31_COPY", "K31_DRAFTS_PLAIN", "K31_DRAFTS_SEG", "K31_DRAFTS_HIST"):
        if (src.get(k, "") or "").strip() not in ("", "0"):
            bad.append(f"{k}={src.get(k)} (copy drafts: measured with two stations only; set it empty or 0)")
    # 1.8's prompt landings beside the attention and their cap (residency.BESIDE, residency.SUB_LAND; docs/prefill.md):
    # station-local by construction (each station lands its own universe's promotions; the plan is not touched), but
    # measured with two stations only (window LB); refused with more until a three-station window measures them (unset,
    # empty or 0: off)
    for k in ("K31_RES_PROMPT_BESIDE", "K31_RES_PROMPT_SUB_LAND"):
        if (src.get(k, "") or "").strip() not in ("", "0"):
            bad.append(f"{k}={src.get(k)} (the prompt landings beside the attention and their cap: measured with two "
                       f"stations only; set it empty or 0)")
    # 1.9's prompt fold (fold.py; docs/prefill.md): no lockstep code, its decisions from the request's tokens and the
    # scheduler's state alike on every station, but measured with two stations only (window FU4); refused with more
    # until a three-station window measures it (unset, empty or 0: off)
    if (src.get("K31_PROMPT_FOLD", "") or "").strip() not in ("", "0"):
        bad.append(f"K31_PROMPT_FOLD={src.get('K31_PROMPT_FOLD')} (the prompt fold: measured with two stations only; "
                   f"set it empty or 0)")
    by = [x.strip() for x in (src.get("K31_DRAFTS_BY", "") or "").split(",") if x.strip()]
    if any(not x.isdigit() or int(x) > 4 for x in by):
        bad.append(f"K31_DRAFTS_BY={src.get('K31_DRAFTS_BY')} (more than 4 drafts a step, copy drafts' 8-row steps: measured "
                   f"with two stations only)")
    if bad:
        raise RuntimeError(f"K31_LS_RANKS={n_ranks}: unsupported feature(s) for N > 2: {', '.join(bad)}")


def _pack_handshake_n(n_layers: int, nch: int, wire: int, slot: int, calls: int, me: int, n_ranks: int,
                      expected_peer_rank: int, loading: int, owner_cks: int, flags: int, inproj: int = 0) -> bytes:
    return struct.pack(_HS_N_FMT, MAGIC_N, int(n_layers), int(nch), int(wire), int(slot), int(calls), int(me),
                       int(n_ranks), int(expected_peer_rank), int(loading), int(owner_cks), int(flags), int(inproj))


def _validate_handshakes_n(me: int, n_ranks: int, expected_cfg: tuple, peer_ranks: list, raw_by_peer: list,
                           loop: bool = False, inproj: int = 0) -> list:
    """Validate all P = n_ranks - 1 LSK4 handshakes: exact config match, pairwise rank-expectation agreement, and
    full rank permutation {their_me} == set(range(n_ranks)) - {me}. Returns peer loading modes."""
    if len(peer_ranks) != n_ranks - 1 or len(raw_by_peer) != n_ranks - 1:
        raise RuntimeError(f"K31_LS: expected {n_ranks - 1} handshakes, got {len(raw_by_peer)}")
    loadings = []
    seen_me = []
    for p, (exp_peer, raw) in enumerate(zip(peer_ranks, raw_by_peer)):
        if len(raw) != struct.calcsize(_HS_N_FMT):
            raise RuntimeError(f"K31_LS: peer {_owner.rank_name(exp_peer)} sent {len(raw)} handshake bytes "
                               f"(expected {struct.calcsize(_HS_N_FMT)})")
        th = struct.unpack(_HS_N_FMT, raw)
        th_magic, th_n, th_nch, th_wire, th_slot, th_calls, th_me, th_nr, th_exp, th_load, th_cks, th_flags, \
            th_inproj = th
        got_cfg = (th_magic, th_n, th_nch, th_wire, th_slot, th_calls, th_nr, th_cks, th_flags)
        if got_cfg != expected_cfg:
            raise RuntimeError(f"K31_LS: peer {_owner.rank_name(exp_peer)} configuration {got_cfg} != ours "
                               f"{expected_cfg} (magic, layers, chunks, wire, slot, calls, n_ranks, owner_cks, flags)")
        if th_inproj != int(inproj):
            raise RuntimeError(f"K31_LS: peer {_owner.rank_name(exp_peer)} loaded another KDA input projection than "
                               f"this station (K31_INPROJ_DIR, its manifest {th_inproj:016x}, this station's "
                               f"{int(inproj):016x}; 0 = none, the plain cast): every station must load the same "
                               f"folder, or none")
        if not loop:
            if th_me != exp_peer:
                raise RuntimeError(f"K31_LS: rank mismatch on peer slot {p}: expected peer rank "
                                   f"{_owner.rank_name(exp_peer)} ({exp_peer}), peer identified as rank {th_me}")
            if th_exp != me:
                raise RuntimeError(f"K31_LS: peer {_owner.rank_name(exp_peer)} expected rank {th_exp}, "
                                   f"but this station is rank {_owner.rank_name(me)} ({me})")
        seen_me.append(th_me)
        loadings.append(th_load)
    if not loop:
        want_set = set(range(n_ranks)) - {me}
        if len(set(seen_me)) != len(seen_me) or set(seen_me) != want_set:
            raise RuntimeError(f"K31_LS: invalid peer rank permutation {seen_me} for rank {me} (expected {sorted(want_set)})")
    return loadings


def _split_desc(split, n_ranks: int) -> str:
    if n_ranks == 2:
        return f"{float(split):g}"
    if split is None:
        return f"uniform/{n_ranks}"
    return ",".join(f"{float(x):g}" for x in split)


def _bound() -> int:
    """How long a receive waits before it gives up, ns: graph calls (while capturing) and eager calls apart."""
    return TIMEOUT_NS if torch.cuda.is_current_stream_capturing() else EAGER_TIMEOUT_NS


def _loading() -> int:
    """How CUDA loads this process's kernels: 1 all at start (CUDA_MODULE_LOADING=EAGER, k31.sh's default for K31_LS
    engines), 2 each at its first launch (CUDA's default), 0 unknown. A first launch mid-forward loads the kernel then,
    and the load can wait for all work queued on the GPU, the exchange's receives included, which wait for the peer:
    with one thread launching both stations (12-10's tests) that deadlocked; two engines only stall, mid-forward."""
    try:
        m = ctypes.c_int(0)
        return m.value if ctypes.CDLL("libcuda.so.1").cuModuleGetLoadingMode(ctypes.byref(m)) == 0 else 0
    except (OSError, AttributeError):
        return 0


def on() -> bool:
    if not ROLE:
        return False
    try:
        parse_rank(ROLE, RANKS)
        return True
    except ValueError:
        return False


def _keep_off(core: int) -> int:
    """Every thread of this process off `core` (threads started later inherit their creator's set), so the doorbell
    proxy pinned there next has the core to itself: a preempted proxy holds every send behind it. Returns the threads
    moved."""
    moved = 0
    for tid in os.listdir("/proc/self/task"):
        try:
            cur = os.sched_getaffinity(int(tid))
            if core in cur and len(cur) > 1:
                os.sched_setaffinity(int(tid), cur - {core})
                moved += 1
        except OSError:                                                 # (a thread that ended meanwhile)
            pass
    return moved


def _signed64(v: int) -> int:
    """A uint64 as the int64 with the same bits (torch has no uint64 tensors)."""
    return v - (1 << 64) if v >= (1 << 63) else v


def hello_check(th: tuple, want: tuple) -> None:
    """The peer's handshake (its `loading` taken out) against this station's; a plain refusal when they differ."""
    if th == want:
        return
    if th[:-1] == want[:-1]:
        raise RuntimeError(f"K31_LS: the peer loaded another KDA input projection than this station "
                           f"(K31_INPROJ_DIR, its manifest {th[-1]:016x}, this station's {want[-1]:016x}; 0 = none, "
                           f"the plain cast): both stations must load the same folder, or neither")
    raise RuntimeError(f"K31_LS: the peer's configuration {th} is not this station's {want} (version, layers, "
                       f"chunks, wire, slot, calls per layer, role, owner table checksum, lean / staged "
                       f"up-projection / shared halves / KDA heads / prompt rows (K31_PROMPT_ROWS_SPLIT) "
                       f"switches, KDA input projection folder)")


class _LsSend(ctypes.Structure):
    """sidecar/band/rtxband_fused.cu LsSend (96 bytes): the band finish's send of a lean call."""
    _fields_ = [("slot", ctypes.c_void_p), ("bell", ctypes.c_void_p), ("ringst", ctypes.c_void_p),
                ("cks", ctypes.c_void_p), ("plan", ctypes.c_void_p), ("seq_ctr", ctypes.c_void_p),
                ("stamps", ctypes.c_void_p), ("status", ctypes.c_void_p), ("dst_base", ctypes.c_ulonglong),
                ("timeout_ns", ctypes.c_ulonglong), ("src_off", ctypes.c_uint32), ("ring_k", ctypes.c_uint32),
                ("tag", ctypes.c_uint32), ("stamp_mask", ctypes.c_uint32)]


assert ctypes.sizeof(_LsSend) == 96, "rtxband_fused.cu LsSend is 96 bytes"


class _UpArgsN(ctypes.Structure):
    """duo/upst.cu UpArgsN (272 bytes): multi-peer staged up-projection arguments."""
    _fields_ = [("w", ctypes.c_void_p), ("scale", ctypes.c_void_p), ("c_own", ctypes.c_void_p),
                ("c_peers", ctypes.c_void_p * MAX_PEERS), ("s_own", ctypes.c_void_p),
                ("s_peers", ctypes.c_void_p * MAX_PEERS),
                ("g", ctypes.c_void_p), ("y", ctypes.c_void_p), ("stamps", ctypes.c_void_p),
                ("status", ctypes.c_void_p), ("seq_ctr", ctypes.c_void_p), ("my_cks", ctypes.c_void_p),
                ("owner_p", ctypes.c_void_p), ("own_done", ctypes.c_void_p), ("s_own_done", ctypes.c_void_p),
                ("seq", ctypes.c_uint64), ("my_owner", ctypes.c_ulonglong), ("timeout_ns", ctypes.c_longlong),
                ("eps", ctypes.c_float), ("T", ctypes.c_int), ("N", ctypes.c_int), ("K", ctypes.c_int),
                ("stamp_mask", ctypes.c_uint32), ("seq_col", ctypes.c_int),
                ("n_ranks", ctypes.c_int), ("me", ctypes.c_int)]


assert ctypes.sizeof(_UpArgsN) == 272, "upst.cu UpArgsN is 272 bytes"


class LockStep:
    """The exchange of the MoE layers `layers` (sorted indices) on device `dev`."""

    def __init__(self, layers, dev, role=None, peer=None, split=None, wire=None, nch=None, core=None,
                 peers=None, n_ranks=None):
        self.n_ranks = RANKS if n_ranks is None else int(n_ranks)
        config_guard(self.n_ranks)             # (the settings' refusals, before anything is set up; startguard.py too)
        self.n_peers = self.n_ranks - 1
        role_in = ROLE if role is None else role
        try:
            self.me = parse_rank(role_in, self.n_ranks)
        except ValueError as ex:
            raise RuntimeError(str(ex)) from ex
        self.role = _owner.rank_name(self.me)
        self.split = (SPLIT if self.n_ranks == RANKS else parse_split(None, self.n_ranks)) if split is None \
            else parse_split(split, self.n_ranks)
        self.wire = WIRE if wire is None else wire
        self.nch = NCH if nch is None else nch
        core = CORE if core is None else core
        check_nway_guards(self.n_ranks)
        from . import lsadmit as _lsadmit
        if _lsadmit.ON and _lsadmit.STATE is not None and _lsadmit.STATE.adm.n_ranks != self.n_ranks:
            raise RuntimeError(f"K31_LS: K31_LS_ADMIT has n_ranks={_lsadmit.STATE.adm.n_ranks}, "
                               f"but LockStep has n_ranks={self.n_ranks}")
        peers_spec = PEERS if (peers is None and peer is None) else (peers or "")
        legacy_peer = PEER if (peers is None and peer is None) else (peer or "")
        try:
            self.loop, self.peer_specs = parse_peers(peers_spec, self.me, self.n_ranks, legacy_peer=legacy_peer,
                                                     default_dev=DEV, default_gid=GID)
        except ValueError as ex:
            raise RuntimeError(str(ex)) from ex
        self.peer_ranks = [sp["rank"] for sp in self.peer_specs]
        self.peer = "loop" if self.loop else (
            f"{self.peer_specs[0]['host']}:{self.peer_specs[0]['port']}" if self.n_ranks == 2
            else ",".join(f"{_owner.rank_name(sp['rank'])}={sp['host']}:{sp['port']}" for sp in self.peer_specs)
        )
        sys.path.insert(0, "/duo-src")
        import duolink
        self.duolink = duolink
        self.lnk = lnk = duolink.Link("/duo")
        self.dk = lnk.dk
        if self.n_ranks > 2 and not hasattr(self.dk, "duok_x_recv_n"):
            raise RuntimeError("libduok.so lacks duok_x_recv_n: rebuild duo/build.sh for N > 2")
        if self.n_ranks > 2 and KDA_HEADS and not hasattr(self.dk, "duok_x_gather_n"):
            raise RuntimeError("libduok.so lacks duok_x_gather_n: rebuild duo/build.sh for N > 2")
        self.layers = sorted(int(L) for L in layers)
        self.j = {L: i for i, L in enumerate(self.layers)}
        self.own = build_owners(self.layers, split=self.split, n_ranks=self.n_ranks)
        self.owner_cks = self.own.checksum()
        tab = torch.from_numpy(self.own.table).to(dev)
        self.mine = (tab == self.me).to(torch.int8).contiguous()          # [layers, 896]: 1 where this station owns
        n = len(self.layers)
        self.slot = int(self.dk.duok_x_slot(T_MAX, H, self.nch, self.wire))
        self.per_layer = self.nch * self.slot                              # one call's slots (all its chunks)
        self.region = (n * CALLS * self.per_layer + (1 << 16) - 1) >> 16 << 16
        self.bell_stride = duolink.BELL_BYTES + duolink.DESC_BYTES * RING_K + duolink.FLAG_BYTES
        self.bells_h, self.bells_d = lnk.host_alloc((self.nch + 4 + KDA_MSGS) * self.bell_stride)   # (+ the lean bell,
        #                                                    the Xs bell, the seven KDA bells, the late rows' bell)
        self.big_slot = int(self.dk.duok_x_slot(TBIG, H, self.nch, self.wire)) * self.nch
        self.big_region = (2 * self.big_slot + (1 << 16) - 1) >> 16 << 16
        self.loading = _loading()
        from . import prows as _prows                   # K31_PROMPT_ROWS_SPLIT: its kinds of layers, alike on both
        self.flags = (1 if LEAN else 0) | (2 if UPST else 0) | (4 if SHARED_HALF else 0) | (8 if KDA_HEADS else 0) | \
            (16 if WIRE_BIG else 0) | (32 if DEV2 else 0) | (64 if os.environ.get("K31_LS_MANY_HALF", "0") == "1" else 0) | \
            (128 if "dsa" in _prows.KINDS else 0) | (256 if "kda" in _prows.KINDS else 0) | (512 if LATE else 0)
        from . import inprojfile as _ipf                # K31_INPROJ_DIR: the same folder on every station, or none on all
        self.inproj = _ipf.digest()
        t0 = time.time()
        self.rows = None
        from . import kdaheads as _kdaheads
        self.kda_ranges = [_kdaheads.head_range(r, self.n_ranks) for r in range(self.n_ranks)]
        self.kda_h0, self.kda_nh = self.kda_ranges[self.me]
        self.kda_kh = self.kda_nh * 128
        self.kda_msgs = self.kda_nh // 8
        self.kda_max_msgs = max(nh // 8 for _, nh in self.kda_ranges)
        self.kda_max_kh = self.kda_max_msgs * KDA_COLS
        if self.n_ranks == 2:
            # N = 2: 1.7's LSK4 handshake (the inproj folder in it), the 2-region arena and duo_proxy_start, as 1.7 sets them up
            sp0 = self.peer_specs[0]
            self.arena = lnk.device_alloc(2 * self.region)                 # [send | landing]
            self.devname, self.gid = duolink.port_for("" if self.loop else sp0["host"], sp0["dev"], sp0["gid"])
            self.d1 = lnk.dev(self.devname, self.gid)
            self.devs = {(self.devname, self.gid): self.d1}
            self.mr = lnk.reg_gpu(self.d1, self.arena, 2 * self.region)
            self.mrs = {(self.devname, self.gid): self.mr}
            if self.loop:
                self.sock = None
            elif self.me == 0:
                self.sock = lnk.check(lnk.lk.duo_tcp_connect(sp0["host"].encode(), int(sp0["port"]), 1800),
                                      f"connect to B at {self.peer}")
            else:
                self.sock = lnk.check(lnk.lk.duo_tcp_accept(None, int(sp0["port"]), 1800),
                                      f"accept A on port {sp0['port']}")
            self.socks = [self.sock]
            mine = struct.pack(HELLO, MAGIC, n, self.nch, self.wire, self.slot, CALLS, self.me, self.loading,
                               self.owner_cks, self.flags, self.inproj)
            th = struct.unpack(HELLO, self._swap(mine))
            self.peer_loading = th[7]
            self.peer_loadings = [self.peer_loading]
            th = th[:7] + th[8:]
            want = (MAGIC, n, self.nch, self.wire, self.slot, CALLS, self.me if self.loop else 1 - self.me,
                    self.owner_cks, self.flags, self.inproj)
            hello_check(th, want)
            if self.loop:
                self.q, self.rem = lnk.qp_loopback(self.d1), duolink.Remote()
                self.rem.addr, self.rem.rkey = self.mr.addr, self.mr.rkey
            else:
                self.q, self.rem = lnk.qp(self.d1, self.sock, self.mr)
            self.qs, self.rems = [self.q], [self.rem]
            _order_check(lnk, self.qs, [_owner.rank_name(self.me if self.loop else 1 - self.me)], self.role,   # (1.9.1)
                         "the lockstep's queue pair", self.devname)
            P = duolink.ctypes.pointer(self.mr)
            land = self.rem.addr + self.region                             # the peer's landing region
            chans = [duolink.Chan(self.q, P, land, self.rem.rkey, self.bells_h + c * self.bell_stride, RING_ARG)
                     for c in range(self.nch)]
            if LEAN:                                                       # the lean bell: one message per call
                chans.append(duolink.Chan(self.q, P, land, self.rem.rkey, self.bells_h + self.nch * self.bell_stride,
                                          RING_ARG, H if FIN_PARTS else 0))
            self.big = lnk.device_alloc(2 * self.big_region)              # [send x 2 | landing x 2]
            self.big_mr = lnk.reg_gpu(self.d1, self.big, 2 * self.big_region)
            self.big_mrs = {(self.devname, self.gid): self.big_mr}
            self.big_rem = self.duolink.Remote()
            theirs = struct.unpack("<QI", self._swap(struct.pack("<QI", self.big, self.big_mr.rkey)))
            self.big_rem.addr, self.big_rem.rkey = theirs
            self.big_rems = [self.big_rem]
            PB = duolink.ctypes.pointer(self.big_mr)
            self.bells_big_h, self.bells_big_d = lnk.host_alloc(self.nch * self.bell_stride)
            big = [(self.q, PB, self.big_rem)] * self.nch
            if DEV2 and not self.loop:                 # K31_LS_DEV2: the second half of the pieces over the second cable
                self.d2 = lnk.dev(DEV2, GID2)
                self.big_mr2 = lnk.reg_gpu(self.d2, self.big, 2 * self.big_region)
                self.q2, rem2 = lnk.qp(self.d2, self.sock, self.big_mr2)
                _order_check(lnk, [self.q2], [_owner.rank_name(1 - self.me)], self.role,     # (2.0: every queue pair)
                             "the second cable's queue pair", DEV2)
                big[(self.nch + 1) // 2:] = [(self.q2, duolink.ctypes.pointer(self.big_mr2), rem2)] * (self.nch // 2)
                _LOG(f"K31_LS_DEV2: the second half of a prompt chunk's {self.nch} pieces over {DEV2}")
            chans += [duolink.Chan(q, pb, rem.addr + self.big_region, rem.rkey,
                                   self.bells_big_h + c * self.bell_stride, RING_ARG)
                      for c, (q, pb, rem) in enumerate(big)]
            if SHARED_HALF:                        # the shared halves' rows: a slot per (layer, call), [send | landing]
                self.xs_slot = int(self.dk.duok_x_slot(T_MAX, HS, 1, 0))
                from . import i8tc
                self.xs_many = n * CALLS * self.xs_slot
                self.xs_many_slot = int(self.dk.duok_x_slot(i8tc.HI, HS, 1, 0)) if i8tc.HALF else 0
                self.xs_region = (self.xs_many + 2 * self.xs_many_slot + (1 << 16) - 1) >> 16 << 16
                self.xs = lnk.device_alloc(2 * self.xs_region)
                self.xs_mr = lnk.reg_gpu(self.d1, self.xs, 2 * self.xs_region)
                self.xs_rem = self.duolink.Remote()
                theirs = struct.unpack("<QI", self._swap(struct.pack("<QI", self.xs, self.xs_mr.rkey)))
                self.xs_rem.addr, self.xs_rem.rkey = theirs
                PX = duolink.ctypes.pointer(self.xs_mr)
                chans.append(duolink.Chan(self.q, PX, self.xs_rem.addr + self.xs_region, self.xs_rem.rkey,
                                          self.bells_h + (self.nch + 1) * self.bell_stride, RING_ARG))
                self.ringst_xs = torch.zeros(2, dtype=torch.int64, device=dev)
                self.cnt_xs = torch.zeros(2, dtype=torch.int32, device=dev)
            if KDA_HEADS:                          # the KDA rows: KDA_SLOTS slots, then two big ones; [send | landing]
                self.kda_slot = (KDA_MSGS * (KDA_ROWS * KDA_COLS * 2 + 64) + 255) // 256 * 256
                self.kda_big = KDA_SLOTS * self.kda_slot
                self.kda_big_slot = int(self.dk.duok_x_slot(KDA_BIG, KH, 1, 0))
                self.kda_region = (self.kda_big + 2 * self.kda_big_slot + (1 << 16) - 1) >> 16 << 16
                self.kda = lnk.device_alloc(2 * self.kda_region)
                self.kda_mr = lnk.reg_gpu(self.d1, self.kda, 2 * self.kda_region)
                self.kda_rem = self.duolink.Remote()
                theirs = struct.unpack("<QI", self._swap(struct.pack("<QI", self.kda, self.kda_mr.rkey)))
                self.kda_rem.addr, self.kda_rem.rkey = theirs
                PK = duolink.ctypes.pointer(self.kda_mr)
                chans += [duolink.Chan(self.q, PK, self.kda_rem.addr + self.kda_region, self.kda_rem.rkey,
                                       self.bells_h + (self.nch + 2 + k) * self.bell_stride, RING_ARG)
                          for k in range(KDA_MSGS + 1)]
                self.ringst_kda = torch.zeros((KDA_MSGS + 1, 2), dtype=torch.int64, device=dev)
                self.cnt_kda = torch.zeros(KDA_MSGS + 2, dtype=torch.int32, device=dev)
                self.kda_sent = self.kda_bigs = 0
                self.stamps_k = torch.zeros((128, 8), dtype=torch.int64, device=dev) if STAMPS else None
            if LATE:                               # K31_LATE: the late rows, a slot per (layer, call); [send | landing]
                from . import latetier
                self.late_digest = latetier.digest()   # each layer's late records and the bound (the same on both)
                self.lt_slot = int(self.dk.duok_x_slot(T_MAX, H, 1, 0))
                self.lt_region = (n * CALLS * self.lt_slot + (1 << 16) - 1) >> 16 << 16
                self.lt = lnk.device_alloc(2 * self.lt_region)
                self.lt_mr = lnk.reg_gpu(self.d1, self.lt, 2 * self.lt_region)
                self.lt_rem = self.duolink.Remote()
                theirs = struct.unpack("<QIQ", self._swap(struct.pack("<QIQ", self.lt, self.lt_mr.rkey, self.late_digest)))
                if theirs[2] != self.late_digest:
                    raise RuntimeError(f"K31_LATE: the peer's late tier differs from this station's (its digest "
                                       f"{theirs[2]:016x}, this station's {self.late_digest:016x}): the same K31_LATE_MAP "
                                       f"and K31_LATE_SLOTS on both, and a record bank in every late layer")
                self.lt_rem.addr, self.lt_rem.rkey = theirs[0], theirs[1]
                PL = duolink.ctypes.pointer(self.lt_mr)
                chans.append(duolink.Chan(self.q, PL, self.lt_rem.addr + self.lt_region, self.lt_rem.rkey,
                                          self.bells_h + (self.nch + 3 + KDA_MSGS) * self.bell_stride, RING_ARG))
                self.ringst_lt = torch.zeros(2, dtype=torch.int64, device=dev)
                self.cnt_lt = torch.zeros(2, dtype=torch.int32, device=dev)
                self.lt_sent = 0
            if _prows.KINDS and not self.loop:
                from . import rowsx
                kda = "kda" in _prows.KINDS
                self.rows = rowsx.Rows(self, TBIG, _prows.KDA_STATE_BYTES if kda else 0,
                                       _prows.KDA_CONV_BYTES if kda else 0, dev)
                chans += self.rows.chans()
            self.moved = _keep_off(core) if CORE_ONLY and core >= 0 else 0
            self.proxy = lnk.proxy(chans, core)
            if TEAR and not self.loop:                     # (2.0, tests only: before the first message leaves)
                self.tear(*_tear_spec(TEAR))
            if struct.unpack("<i", self._swap(struct.pack("<i", 1)))[0] != 1:
                raise RuntimeError(f"K31_LS: the peer at {self.peer} is not ready")
        else:
            # N > 2: LSK4 rank-permutation handshake, multi-NIC dedup, (1 + P) * region buffers, 1 -> P fan-out proxy
            self.peer_dev_keys = [duolink.port_for("" if self.loop else sp["host"], sp["dev"], sp["gid"])
                                  for sp in self.peer_specs]
            self.devs = {}
            for key in self.peer_dev_keys:
                if key not in self.devs:
                    self.devs[key] = lnk.dev(key[0], key[1])
            self.devname, self.gid = self.peer_dev_keys[0]
            self.d1 = self.devs[self.peer_dev_keys[0]]
            self.arena = lnk.device_alloc((1 + self.n_peers) * self.region)    # [send | land_0 | ... | land_{P-1}]
            self.mrs = {key: lnk.reg_gpu(d, self.arena, (1 + self.n_peers) * self.region)
                        for key, d in self.devs.items()}
            self.mr = self.mrs[self.peer_dev_keys[0]]
            self.socks = [None] * self.n_peers
            if not self.loop:
                self._connect_peers()
            self.sock = self.socks[0]
            mines = [_pack_handshake_n(n, self.nch, self.wire, self.slot, CALLS, self.me, self.n_ranks,
                                       self.peer_ranks[p], self.loading, self.owner_cks, self.flags, self.inproj)
                     for p in range(self.n_peers)]
            raws = self._swap_all(mines)
            expected_cfg = (MAGIC_N, n, self.nch, self.wire, self.slot, CALLS, self.n_ranks, self.owner_cks, self.flags)
            self.peer_loadings = _validate_handshakes_n(self.me, self.n_ranks, expected_cfg, self.peer_ranks, raws,
                                                        loop=self.loop, inproj=self.inproj)
            self.peer_loading = self.peer_loadings[0]
            self.qs, self.rems = [], []
            if self.loop:
                for p, key in enumerate(self.peer_dev_keys):
                    mr_p = self.mrs[key]
                    q_p = lnk.qp_loopback(self.devs[key])
                    rem_p = duolink.Remote()
                    rem_p.addr = self.arena + (1 + p) * self.region
                    rem_p.len = self.region
                    rem_p.rkey = mr_p.rkey
                    self.qs.append(q_p)
                    self.rems.append(rem_p)
            else:
                for key in self.peer_dev_keys:
                    self.qs.append(lnk.check(lnk.lk.duo_qp_create(self.devs[key], 256), "create queue pair"))
                self.rems = [duolink.Remote() for _ in range(self.n_peers)]
                land_views = []
                for p, key in enumerate(self.peer_dev_keys):
                    mr_p = self.mrs[key]
                    land_views.append(duolink.MR(addr=self.arena + (1 + p) * self.region, len=self.region,
                                                 lkey=mr_p.lkey, rkey=mr_p.rkey, ibv_mr=mr_p.ibv_mr))
                self._run_peers(lambda p: lnk.check(
                    lnk.lk.duo_qp_connect(self.qs[p], self.socks[p], ctypes.byref(land_views[p]),
                                          ctypes.byref(self.rems[p])),
                    f"connect queue pair to peer {_owner.rank_name(self.peer_ranks[p])}"))
                _order_check(lnk, self.qs, [_owner.rank_name(r) for r in self.peer_ranks], self.role,
                             "the lockstep's queue pair")
            self.q, self.rem = self.qs[0], self.rems[0]
            mr_ptrs = {key: ctypes.pointer(mr) for key, mr in self.mrs.items()}
            self._mr_ptrs = mr_ptrs
            dests_small = [duolink.Dest(self.qs[p], mr_ptrs[self.peer_dev_keys[p]], self.rems[p].addr, self.rems[p].rkey)
                           for p in range(self.n_peers)]
            chans2 = [duolink.make_chan2(dests_small, self.bells_h + c * self.bell_stride, RING_ARG)
                      for c in range(self.nch)]
            if LEAN:
                chans2.append(duolink.make_chan2(dests_small, self.bells_h + self.nch * self.bell_stride, RING_ARG,
                                                 H if FIN_PARTS else 0))
            self.big = lnk.device_alloc((1 + self.n_peers) * self.big_region)
            self.big_mrs = {key: lnk.reg_gpu(d, self.big, (1 + self.n_peers) * self.big_region)
                            for key, d in self.devs.items()}
            self.big_mr = self.big_mrs[self.peer_dev_keys[0]]
            big_mines = [struct.pack("<QI", self.big + (1 + p) * self.big_region, self.big_mrs[self.peer_dev_keys[p]].rkey)
                         for p in range(self.n_peers)]
            big_theirs = self._swap_all(big_mines)
            self.big_rems = []
            for raw in big_theirs:
                rem_b = duolink.Remote()
                rem_b.addr, rem_b.rkey = struct.unpack("<QI", raw)
                self.big_rems.append(rem_b)
            self.big_rem = self.big_rems[0]
            self.bells_big_h, self.bells_big_d = lnk.host_alloc(self.nch * self.bell_stride)
            big_mr_ptrs = {key: ctypes.pointer(mr) for key, mr in self.big_mrs.items()}
            self._big_mr_ptrs = big_mr_ptrs
            dests_big = [duolink.Dest(self.qs[p], big_mr_ptrs[self.peer_dev_keys[p]], self.big_rems[p].addr,
                                      self.big_rems[p].rkey) for p in range(self.n_peers)]
            chans2 += [duolink.make_chan2(dests_big, self.bells_big_h + c * self.bell_stride, RING_ARG)
                       for c in range(self.nch)]
            if SHARED_HALF:
                self.xs_slot = int(self.dk.duok_x_slot(T_MAX, HS, 1, 0))
                from . import i8tc
                self.xs_many = n * CALLS * self.xs_slot
                self.xs_many_slot = int(self.dk.duok_x_slot(i8tc.HI, HS, 1, 0)) if i8tc.HALF else 0
                self.xs_region = (self.xs_many + 2 * self.xs_many_slot + (1 << 16) - 1) >> 16 << 16
                self.xs = lnk.device_alloc((1 + self.n_peers) * self.xs_region)
                self.xs_mrs = {key: lnk.reg_gpu(d, self.xs, (1 + self.n_peers) * self.xs_region)
                               for key, d in self.devs.items()}
                self.xs_mr = self.xs_mrs[self.peer_dev_keys[0]]
                xs_mines = [struct.pack("<QI", self.xs + (1 + p) * self.xs_region,
                                        self.xs_mrs[self.peer_dev_keys[p]].rkey) for p in range(self.n_peers)]
                xs_theirs = self._swap_all(xs_mines)
                self.xs_rems = []
                for raw in xs_theirs:
                    rem_x = duolink.Remote()
                    rem_x.addr, rem_x.rkey = struct.unpack("<QI", raw)
                    self.xs_rems.append(rem_x)
                self.xs_rem = self.xs_rems[0]
                xs_mr_ptrs = {key: ctypes.pointer(mr) for key, mr in self.xs_mrs.items()}
                self._xs_mr_ptrs = xs_mr_ptrs
                dests_xs = [duolink.Dest(self.qs[p], xs_mr_ptrs[self.peer_dev_keys[p]], self.xs_rems[p].addr,
                                         self.xs_rems[p].rkey) for p in range(self.n_peers)]
                chans2.append(duolink.make_chan2(dests_xs, self.bells_h + (self.nch + 1) * self.bell_stride, RING_ARG))
                self.ringst_xs = torch.zeros(2, dtype=torch.int64, device=dev)
                self.cnt_xs = torch.zeros(2, dtype=torch.int32, device=dev)
            if KDA_HEADS:
                self.kda_slot = (self.kda_max_msgs * (KDA_ROWS * KDA_COLS * 2 + 64) + 255) // 256 * 256
                self.kda_big = KDA_SLOTS * self.kda_slot
                self.kda_big_slot = int(self.dk.duok_x_slot(KDA_BIG, self.kda_max_kh, 1, 0))
                self.kda_region = (self.kda_big + 2 * self.kda_big_slot + (1 << 16) - 1) >> 16 << 16
                self.kda = lnk.device_alloc((1 + self.n_peers) * self.kda_region)
                self.kda_mrs = {key: lnk.reg_gpu(d, self.kda, (1 + self.n_peers) * self.kda_region)
                                for key, d in self.devs.items()}
                self.kda_mr = self.kda_mrs[self.peer_dev_keys[0]]
                kda_mines = [struct.pack("<QI", self.kda + (1 + p) * self.kda_region,
                                         self.kda_mrs[self.peer_dev_keys[p]].rkey) for p in range(self.n_peers)]
                kda_theirs = self._swap_all(kda_mines)
                self.kda_rems = []
                for raw in kda_theirs:
                    rem_k = duolink.Remote()
                    rem_k.addr, rem_k.rkey = struct.unpack("<QI", raw)
                    self.kda_rems.append(rem_k)
                self.kda_rem = self.kda_rems[0]
                kda_mr_ptrs = {key: ctypes.pointer(mr) for key, mr in self.kda_mrs.items()}
                self._kda_mr_ptrs = kda_mr_ptrs
                dests_kda = [duolink.Dest(self.qs[p], kda_mr_ptrs[self.peer_dev_keys[p]], self.kda_rems[p].addr,
                                          self.kda_rems[p].rkey) for p in range(self.n_peers)]
                chans2 += [duolink.make_chan2(dests_kda, self.bells_h + (self.nch + 2 + k) * self.bell_stride, RING_ARG)
                           for k in range(self.kda_max_msgs + 1)]
                self.ringst_kda = torch.zeros((self.kda_max_msgs + 1, 2), dtype=torch.int64, device=dev)
                self.cnt_kda = torch.zeros(self.kda_max_msgs + 2, dtype=torch.int32, device=dev)
                self.kda_sent = self.kda_bigs = 0
                self.stamps_k = torch.zeros((128, 8), dtype=torch.int64, device=dev) if STAMPS else None
            if "dsa" in _prows.KINDS and not self.loop:
                from . import rowsx
                self.rows = rowsx.Rows(self, TBIG, 0, 0, dev)
                chans2 += self.rows.chans2()
            self.moved = _keep_off(core) if CORE_ONLY and core >= 0 else 0
            self.proxy = lnk.proxy_fanout(chans2, core)
            ready = [struct.unpack("<i", raw)[0] for raw in self._swap_all([struct.pack("<i", 1)] * self.n_peers)]
            if any(r != 1 for r in ready):
                raise RuntimeError(f"K31_LS: not all peers ready ({ready})")
        # each bell's rings so far and the proxy's ack as last read (device memory: the send kernel's own state)
        self.ringst = torch.zeros(2 * self.nch, dtype=torch.int64, device=dev)
        self.ringst_big = torch.zeros(2 * self.nch, dtype=torch.int64, device=dev)
        self.ringst_lean = torch.zeros(2, dtype=torch.int64, device=dev)   # K31_LS_LEAN's bell (the finish rings it)
        self.seq = torch.zeros(1, dtype=torch.int64, device=dev)            # forwards so far (all stations alike)
        self.cks = torch.zeros((n, 2), dtype=torch.int64, device=dev)
        # [0] receive timeouts, [1] input / [2] owner-table checksum mismatches, [3] sends that gave up waiting for the
        # proxy to read the previous ring on their doorbell (a lost message), [4] sends that waited for it at all
        # [5] / [6]: the last receive that gave up: the sequence it expected / found (low 32 bits: step x 256 + tag)
        # [9] the last void forward (a receive gave up in it: the message counter's low 31 bits; duomode.py), [10] a
        # grace for the receive bound (ms), [12 + 4 * p .. 15 + 4 * p] peer p's control byte of the last 4 forwards
        # (peer_bytes / peer_byte): (forward's low 24 bits) << 8 | the byte (docs/release-routed-specs.md S1)
        self.status_words = 12 + 4 * self.n_peers
        self.status_h, self.status_d = lnk.host_alloc(self.status_words * 4)  # mapped host memory (zeroed)
        self.status = torch.frombuffer((ctypes.c_int32 * self.status_words).from_address(self.status_h),
                                       dtype=torch.int32)
        self.steps = 0                                                      # non-empty engine steps (for the log)
        # the step's real row count, written before its forward: the h checksum covers only real rows (a CUDA graph
        # runs a padded batch; its padding rows hold whatever the buffers held, which differs between the stations)
        self.ntok = torch.zeros(1, dtype=torch.int64, device=dev)
        self.dump_bytes = 128 + DUMP_ROWS * 7168 * 2
        self.dump_h, self.dump_d = lnk.host_alloc(self.dump_bytes) if DUMPS > 0 else (0, 0)
        self.dumped = 0
        self.stamps_s = torch.zeros((n * CALLS, self.nch + 2), dtype=torch.int64, device=dev) if STAMPS else None
        self.stamps_r = torch.zeros((n * CALLS, self.nch + 2), dtype=torch.int64, device=dev) if STAMPS else None
        self.stamp_args = (STAMP_MASK, self.nch + 1) if STAMPS else (0, -1)
        # K31_LS_LEAN's phase stamps (docs/lean-x2.md): per (layer, call), latched as the others (PCOLS)
        self.stamps_p = torch.zeros((n * CALLS, PCOLS), dtype=torch.int64, device=dev) if STAMPS and LEAN else None
        # K31_LS_UP_WARM=4: a call launched ahead is sent in chunks along K (band_finish_parts) and received by k_up_flow
        self.up_flow = os.environ.get("K31_LS_UP_WARM", "0") == "4"
        if self.up_flow and not FIN_PARTS:
            raise RuntimeError("K31_LS_UP_WARM=4 needs K31_FIN_PARTS=1")
        self.lean_sent = None                                               # (layer index, call) sent by its finish
        self.leans = 0
        self.begun = False                       # K31_LS_SHARED_HALF: the forward's counter advanced by begin()
        self.halves = {}                         # K31_LS_SHARED_HALF: shhalf.Half per shared MLP
        self.xs_sent = 0
        # the plan word every message carries and every receiver compares with its own (status [2] counts mismatches):
        # the owner table's checksum XOR the residency plan's hash (set_plan) in its low 56 bits, read by the kernels at
        # run time; its top byte is the control byte (set_ctl): bit 7 asks the peer to leave the lockstep two forwards
        # later (set_last, duomode.py), bits 0-6 are the commands this station has received (lsadmit.py)
        self.plan_hash, self.ctl = 0, 0
        self.plan_word = torch.tensor([self._plan_value()], dtype=torch.int64, device=dev)
        # K31_LS_COUNT=step: the counter advances per engine step, as it did before 12-10 (tests show the failure)
        self.count_steps = os.environ.get("K31_LS_COUNT", "forward") == "step"
        self.cnt = torch.zeros(2 * self.nch, dtype=torch.int32, device=dev)  # the senders' chunk counters (back to 0)
        self.calls = 0
        self.ups = 0
        self.first_mm = None                                                # the first input mismatch's seq (host)
        self.cks_stream = None                                              # cksum_early's side stream
        self.hq_word = self.hq_done_w = None                                # K31_HQ: per layer, its latent rows / its half
        self.cks_pending = None                                             # (layer, h's address, row0, event)
        self.joint_sent = None                                              # K31_LS_JOINT_LEAN: the layer just sent
        self.serving = False
        self.up = None
        if UPST:
            up = ctypes.CDLL("/duo/libupst.so")
            V, I32, U64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong
            up.duo_up_staged.restype = I32
            up.duo_up_staged.argtypes = [V, V, V, V, V, V, V, V, ctypes.c_float, I32, I32, I32, U64, V, V, V, V,
                                         ctypes.c_longlong, V, I32, V, V, V, U64]
            up.duo_up_staged2.restype = I32
            up.duo_up_staged2.argtypes = [V, V, V, V, V, V, V, V, ctypes.c_float, I32, I32, I32, U64, V, V, V, V,
                                          ctypes.c_longlong, V, I32, V, V, V, V]
            if LEAN:                                                       # (+ the stamps' latch and sequence column)
                up.duo_up_staged3.restype = I32
                up.duo_up_staged3.argtypes = up.duo_up_staged2.argtypes + [ctypes.c_uint32, I32]
                up.duo_up_staged4.restype = I32                            # K31_LS_UP_AHEAD
                if os.environ.get("K31_CARVEOUT", "0") == "1":             # (band.py: so that blocks share SMs)
                    up.duo_up_carveout.restype, up.duo_up_carveout.argtypes = I32, [I32]
                    rc = up.duo_up_carveout(100)
                    if rc:
                        raise RuntimeError(f"K31_CARVEOUT: /duo/libupst.so answered {rc}")
                if os.environ.get("K31_LS_UP_WARM", "0") in ("1", "2", "3", "4"):   # (k_up_ahead; 2: the norm's
                    up.duo_up_warm.restype = None         # scale in its epilogue; 3: k_up_land; 4: k_up_flow)
                    up.duo_up_warm.argtypes = [I32]
                    up.duo_up_warm(int(os.environ["K31_LS_UP_WARM"]))
                    up.duo_up_evict.restype = None                         # (K31_LS_UP_EVICT=1, with 3: its weights'
                    up.duo_up_evict.argtypes = [I32]                       # lines leave the L2 first)
                    up.duo_up_evict(int(os.environ.get("K31_LS_UP_EVICT", "0")))
                    up.duo_up_trig.restype = None                          # (K31_LS_UP_TRIG=1: its dependents may
                    up.duo_up_trig.argtypes = [I32]                        # start when x is ready)
                    up.duo_up_trig(int(os.environ.get("K31_LS_UP_TRIG", "0")))
                up.duo_up_staged4.argtypes = [V, V, V, V, V, V, V, V, ctypes.c_float, I32, I32, I32, U64, V, V,
                                              ctypes.c_longlong, V, V, V, V, ctypes.c_uint32, I32, V, V]
            if hasattr(up, "duo_up_args_n_size"):
                up.duo_up_args_n_size.restype = I32
                up.duo_up_args_n_size.argtypes = []
                if up.duo_up_args_n_size() != ctypes.sizeof(_UpArgsN):
                    raise RuntimeError(f"/duo/libupst.so: UpArgsN takes {up.duo_up_args_n_size()} bytes there, "
                                       f"{ctypes.sizeof(_UpArgsN)} here: rebuild duo/build.sh")
                up.duo_up_staged3_n.restype = I32
                up.duo_up_staged3_n.argtypes = [V, ctypes.POINTER(_UpArgsN), I32]
                up.duo_up_staged4_n.restype = I32
                up.duo_up_staged4_n.argtypes = [V, ctypes.POINTER(_UpArgsN)]
            elif self.n_ranks > 2:
                raise RuntimeError("/duo/libupst.so lacks duo_up_staged3_n / duo_up_staged4_n: rebuild duo/build.sh")
            if LATE:                                                       # K31_LATE: the next receiver keeps y_r
                up.duo_up_set_yr.restype = None
                up.duo_up_set_yr.argtypes = [V]
            self.up = up
            # (window LTF) every receiver's input checksum mismatch into a ring in mapped host memory: [0] the count,
            # then up to 255 sequences (step x 256 + layer tag); the monitor logs them (K31_LS_MM_RING=0: none)
            self.mm_h = 0
            if os.environ.get("K31_LS_MM_RING", "1") == "1" and hasattr(up, "duo_up_set_mm_ring"):
                self.mm_h, mm_d = lnk.host_alloc(256 * 4)
                up.duo_up_set_mm_ring.restype = None
                up.duo_up_set_mm_ring.argtypes = [V]
                up.duo_up_set_mm_ring(mm_d)
            self.mm_seen = 0
        peer_ld = ", ".join(f"{_owner.rank_name(r)} {LOADING.get(m, 'unknown')}"
                            for r, m in zip(self.peer_ranks, self.peer_loadings))
        _LOG(f"K31_LS={self.role}: the sharded lockstep's MoE exchange ({self.n_ranks} ranks) with {self.peer} "
             f"({n} layers, {self.nch} chunk(s) of {'int8' if self.wire else 'BF16'} partials, slots of {self.slot} B); "
             f"this station owns {int(self.mine.sum())} of {self.mine.numel()} experts (split "
             f"{_split_desc(self.split, self.n_ranks)}, table {self.owner_cks:016x}); connected in "
             f"{time.time() - t0:.1f} s; proxy on core {core}"
             + (f" ({self.moved} other threads moved off it)" if CORE_ONLY else "")
             + f"; kernels load {LOADING.get(self.loading, 'unknown')} here, {peer_ld}")
        for (dn, gi), dd in self.devs.items():
            _LOG(f"K31_LS={self.role}: RDMA device {dn}, RoCE v2 GID index {gi}; {lnk.dd(dd)}")   # (K31_LS_DD)

    def _run_peers(self, fn) -> list:
        """Run fn(p) concurrently across all peers p in 0..n_peers-1; propagate the first error."""
        res = [None] * self.n_peers
        errs = []

        def worker(p):
            try:
                res[p] = fn(p)
            except Exception as ex:  # noqa: BLE001
                errs.append(ex)

        ths = [threading.Thread(target=worker, args=(p,)) for p in range(self.n_peers)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        if errs:
            raise errs[0]
        return res

    def _connect_peers(self) -> None:
        """Deadlock-free full-mesh TCP rendezvous: for each peer r, me < r dials and me > r accepts concurrently."""
        def conn(p):
            sp = self.peer_specs[p]
            r = sp["rank"]
            rname = _owner.rank_name(r)
            if self.me < r:
                return self.lnk.check(self.lnk.lk.duo_tcp_connect(sp["host"].encode(), int(sp["port"]), 1800),
                                      f"connect to {rname} at {sp['host']}:{sp['port']}")
            return self.lnk.check(self.lnk.lk.duo_tcp_accept(None, int(sp["port"]), 1800),
                                  f"accept {rname} on port {sp['port']}")
        try:
            self.socks = self._run_peers(conn)
        except Exception:
            for s in self.socks:
                if s is not None and s >= 0:
                    try:
                        os.close(s)
                    except OSError:
                        pass
            raise

    def _swap(self, mine: bytes) -> bytes:
        return bytes(mine) if self.loop else self.lnk.swap(self.sock, mine)

    def _swap_all(self, mines: list) -> list:
        if self.loop:
            return [bytes(m) for m in mines]
        return self._run_peers(lambda p: self.lnk.swap(self.socks[p], mines[p]))

    def _recv_n(self, st, peer_bases: list, T: int, H_: int, nch: int, wire: int, c: torch.Tensor, tag: int,
                cks, out: torch.Tensor, sr, hh: torch.Tensor, row0: int, stamp_mask: int, seq_col: int) -> int:
        hptr, hcols, ntok_p, r0, dump_p, dump_rows = self._dump_args(hh, row0) if hh is not None else (
            None, 0, None, 0, None, 0)
        ps = (ctypes.c_void_p * MAX_PEERS)(*[int(x) for x in peer_bases])
        args = self.duolink.XRecvNArgs(
            peers=ps, own=c.data_ptr(), my_cks=cks.data_ptr() if cks is not None else None,
            owner_p=self.plan_word.data_ptr(), out=out.data_ptr(), stamps=sr, status=self.status_d,
            seq_ctr=self.seq.data_ptr(), hsrc=hptr, nrows=ntok_p, dump=dump_p, seq=tag, my_owner=0,
            timeout_ns=_bound(), row0=r0, T=T, H=H_, nch=nch, wire=wire, hcols=hcols, dump_rows=dump_rows,
            stamp_mask=stamp_mask, seq_col=seq_col, n_ranks=self.n_ranks, me=self.me)
        return int(self.dk.duok_x_recv_n(st, ctypes.byref(args)))

    def _up_args_n(self, iw, c_own_ptr: int, peer_bases: list, shared: torch.Tensor, norm_w: torch.Tensor,
                   eps: float, T: int, tag: int, y: torch.Tensor, stamps_ptr, cks, stamp_mask: int = 0,
                   seq_col: int = -1, own_done=None, s_done=None, s_peers=None) -> _UpArgsN:
        ps = (ctypes.c_void_p * MAX_PEERS)(*[int(x) for x in peer_bases])
        sps = (ctypes.c_void_p * MAX_PEERS)(*[int(x) for x in s_peers]) if s_peers is not None else (
            ctypes.c_void_p * MAX_PEERS)()
        return _UpArgsN(
            w=iw.q.data_ptr(), scale=iw.s.data_ptr(), c_own=c_own_ptr, c_peers=ps, s_own=shared.data_ptr(),
            s_peers=sps, g=norm_w.data_ptr(), y=y.data_ptr(), stamps=stamps_ptr, status=self.status_d,
            seq_ctr=self.seq.data_ptr(), my_cks=cks.data_ptr() if cks is not None else None,
            owner_p=self.plan_word.data_ptr(), own_done=own_done, s_own_done=s_done, seq=tag, my_owner=0,
            timeout_ns=_bound(), eps=float(eps), T=T, N=shared.shape[1], K=H, stamp_mask=stamp_mask,
            seq_col=seq_col, n_ranks=self.n_ranks, me=self.me)

    def _cksum_mode(self) -> None:
        """K31_LS_CKSUM_V (a runtime flag; on by default): calls of more than 65,536 words (more than 9 rows: prompt
        chunks, decode calls of 10 rows and more) take k_cksum_v, 16-byte loads on a full grid, in place of k_cksum on 64
        blocks; the same two sums bit for bit. Set in the library when the flag changes; a graph keeps its capture's."""
        from . import flags
        want = 1 if flags.on("K31_LS_CKSUM_V", "1") else 0
        if want != getattr(self, "_ckv", -1) and hasattr(self.dk, "duok_cksum_mode"):
            self.dk.duok_cksum_mode(want)
            self._ckv = want

    def cksum_early(self, idx: int, h: torch.Tensor, row0: int = 0, call: int = 0) -> None:
        """The checksum of this call's h on a side stream from the MoE layer's start (h is ready there), so it runs
        beside the router and MegaMoE instead of on the exchange's path (L7: 3 us per layer, 0.28 ms per forward); the
        call's exchange waits for it. The fork and its join stay in the MoE layer (one graph segment)."""
        if not self.serving and not torch.cuda.is_current_stream_capturing():
            return
        self._cksum_mode()
        j = self.j[idx]
        main = torch.cuda.current_stream()
        if self.cks_stream is None:
            self.cks_stream = torch.cuda.Stream(device=main.device,     # (hook.py SIDE_PRIO)
                                                priority=-1 if os.environ.get("K31_SIDE_PRIO", "0") == "1" else 0)
        side = self.cks_stream
        side.wait_stream(main)
        hh = h.contiguous()
        with torch.cuda.stream(side):
            if self.stamps_p is not None:                                 # K31_LS_LEAN: [0] h ready, latched
                k = j * CALLS + int(call)
                rc = self.dk.duok_cksum_rows2(side.cuda_stream, hh.data_ptr(), hh.numel(), self.cks[j].data_ptr(),
                                              self.ntok.data_ptr(), hh.shape[-1], int(row0),
                                              self.stamps_p[k].data_ptr(), self.seq.data_ptr(), j + 1, STAMP_MASK)
            else:
                rc = self.dk.duok_cksum_rows(side.cuda_stream, hh.data_ptr(), hh.numel(), self.cks[j].data_ptr(),
                                             self.ntok.data_ptr(), hh.shape[-1], int(row0))
            ev = torch.cuda.Event()
            ev.record(side)
        if rc:
            raise RuntimeError(f"K31_LS: early checksum launch failed ({rc})")
        hh.record_stream(side)
        self.cks_pending = (j, hh.data_ptr(), int(row0), ev)

    def _cks_join(self, j: int, hh: torch.Tensor, row0: int, st) -> int:
        """This call's checksum: the early one's join when it is this call's (same layer, rows and first row), else
        computed here on the exchange's stream."""
        p = self.cks_pending
        self.cks_pending = None
        if p is not None and p[0] == j and p[1] == hh.data_ptr() and p[2] == int(row0):
            torch.cuda.current_stream().wait_event(p[3])
            return 0
        self._cksum_mode()
        return self.dk.duok_cksum_rows(st, hh.data_ptr(), hh.numel(), self.cks[j].data_ptr(), self.ntok.data_ptr(),
                                       hh.shape[-1], int(row0))

    def set_plan(self, plan_hash: int) -> None:
        """The residency plan's hash (0: none) into the plan word every message carries: owner-table checksum XOR it.
        Call it on the forward's stream between forwards (before the first forward after a decision tick); both
        stations change it at the same forward, or their receivers count owner-table mismatches (status [2])."""
        if LATE and int(plan_hash) != getattr(self, "plan_hash", None):     # (window LTF: when each station changes it)
            _LOG(f"K31_LS: the plan word changes at engine step {getattr(self, 'steps', -1)} (hash {int(plan_hash):#x})")
        self.plan_hash = int(plan_hash)
        self.plan_word.fill_(self._plan_value())

    def set_last(self, on: bool) -> None:
        """This station's switch bit in every message from here on (called on the forward's stream between forwards)."""
        self.set_ctl(0x80 if on else 0, 0x80)

    def set_ctl(self, bits: int, mask: int = 0xFF) -> None:
        """The control byte's bits under `mask`, in every message from here on (stream-ordered, as set_plan)."""
        ctl = ((self.ctl & ~mask) | (bits & mask)) & 0xFF
        if ctl != self.ctl:                                      # (asked before every forward, rarely new)
            self.ctl = ctl
            self.plan_word.fill_(self._plan_value())

    def _plan_value(self) -> int:
        return _signed64(((self.owner_cks ^ self.plan_hash) & 0x00FFFFFFFFFFFFFF) | (self.ctl << 56))

    def peer_bytes(self, f: int):
        """All P peers' control bytes in forward f's messages (tuple of length P, each int or None); None if none arrived."""
        ff = int(f)
        want = ff & 0xFFFFFF
        slot = ff & 3
        out = []
        any_ok = False
        for p in range(self.n_peers):
            e = int(self.status[12 + 4 * p + slot]) & 0xFFFFFFFF
            if (e >> 8) == want:
                out.append(e & 0xFF)
                any_ok = True
            else:
                out.append(None)
        return tuple(out) if any_ok else None

    def peer_byte(self, f: int):
        """Peer 0's control byte in forward f's messages, once that forward has finished; None if not recorded."""
        e = int(self.status[12 + (int(f) & 3)]) & 0xFFFFFFFF
        return e & 0xFF if (e >> 8) == (int(f) & 0xFFFFFF) else None

    def start_serving(self) -> None:
        """vLLM's start-up is over: from here on eager calls exchange too (start-up's eager warm-up steps ran
        locally: the two stations' start-ups need not meet; graphs captured the exchange). Both counters restart."""
        if LATE:                                      # (the late tier's flags and buffers, before the counter restarts)
            from . import latetier
            t = latetier.TIER[0]
            if t is not None and hasattr(t, "on_serving"):
                t.on_serving()
        self.seq.zero_()
        self.serving = True
        _LOG(f"K31_LS: serving; {self.line()}")
        threading.Thread(target=self._monitor, name="k31-ls-monitor", daemon=True).start()

    def _monitor(self) -> None:
        """Every 5 s: the status (host memory, no CUDA call), logged when it changed; a finished dump written out; with
        K31_LS_STAMPS=1 a snapshot of the stamps every K31_LS_STAMP_DUMP_S."""
        last = self.status.tolist()
        nxt = time.time() + STAMP_DUMP_S if STAMPS and STAMP_DUMP_S > 0 else None
        rows_last = self._rows_counts()
        nxt_chk = time.time() + 30
        nxt_kst = time.time() + max(KST_DUMP_S, 1.0)
        while True:
            time.sleep(5)
            if LATE and time.time() >= nxt_kst:             # K31_LATE_STAMPS: the late pieces' ring to DUMP_DIR
                nxt_kst = time.time() + max(KST_DUMP_S, 1.0)
                try:
                    from . import latetier
                    t = latetier.TIER[0]
                    if latetier.KSTAMPS and t is not None and hasattr(t, "kst_dump"):
                        role = "A" if self.me == 0 else "B"
                        t.kst_dump(os.path.join(DUMP_DIR if os.path.isdir(DUMP_DIR) else "/tmp", f"late-kst-{role}.bin"))
                except Exception as ex:  # noqa: BLE001
                    _LOG(f"K31_LATE_STAMPS: the ring could not be written ({type(ex).__name__}: {ex})")
                    nxt_kst = float("inf")
            if LATE and time.time() >= nxt_chk:              # (window LTF) K31_LATE_CHECK's records to DUMP_DIR
                nxt_chk = time.time() + 30
                try:
                    from . import latetier
                    t = latetier.TIER[0]
                    if latetier.CHECK and t is not None and hasattr(t, "check_dump"):
                        role = "A" if self.me == 0 else "B"
                        n = t.check_dump(os.path.join(DUMP_DIR if os.path.isdir(DUMP_DIR) else "/tmp",
                                                      f"late-check-{role}.bin"))
                        _LOG(f"K31_LATE_CHECK: {n} landing records written")
                except Exception as ex:  # noqa: BLE001
                    _LOG(f"K31_LATE_CHECK: the records could not be written ({type(ex).__name__}: {ex})")
                    nxt_chk = float("inf")
            if nxt is not None and time.time() >= nxt:
                nxt = time.time() + STAMP_DUMP_S if self._dump_stamps() else None
            s7 = int(self.status[7])                 # the first mismatch, kept here: a dump re-arms [7] (L6 logged 0)
            if s7 and self.first_mm is None:
                self.first_mm = s7
            elif int(self.status[1]) == 0:
                self.first_mm = None                 # (the counts were reset)
            if self.dump_h and ctypes.c_uint64.from_address(self.dump_h).value == DUMP_MAGIC:
                self._write_dump()
            s = self.status.tolist()
            rows_now = self._rows_counts()
            if getattr(self, "mm_h", 0):                                 # (window LTF) the receivers' mismatches
                ring = (ctypes.c_uint32 * 256).from_address(self.mm_h)
                n = min(int(ring[0]), 255)
                if n > self.mm_seen:
                    new_ = [int(ring[1 + i]) for i in range(self.mm_seen, n)]
                    self.mm_seen = n
                    _LOG("K31_LS: input mismatches at step/layer tag " + " ".join(f"{v >> 8}/{v & 255}" for v in new_)
                         + (f" ({int(ring[0])} in all)" if int(ring[0]) > 255 else ""))
            if s[:10] != last[:10] or rows_now != rows_last:          # ([12]-[15] change with every forward; the
                _LOG(f"K31_LS: {self.line(s)}")                       # prompt rows' counts: a fresh line within 5 s
                last, rows_last = s, rows_now                         # of a split piece, for the windows' readers)

    def _rows_counts(self):
        """K31_PROMPT_ROWS_SPLIT's counts (blocks, messages, pieces, refusals), or None without it."""
        if getattr(self, "rows", None) is None:
            return None
        from . import prows
        return (self.rows.n["blocks"], self.rows.n["msgs"], self.rows.n["waits"]) + prows.counts()

    def _dump_stamps(self) -> bool:
        """One snapshot of stamps_s / stamps_r appended to DUMP_DIR/ls-stamps-ROLE.bin (False after a failure: logged
        once, no more tried)."""
        try:
            sa = self.stamps_s.cpu().numpy()
            sr = self.stamps_r.cpu().numpy()
            cnt = getattr(self, "counts", None)                 # round 9 stage 0's per-call counts (hook.py), if on
            cn = cnt.cpu().numpy() if cnt is not None else None
            ccols = int(cn.shape[1]) if cn is not None and cn.shape[0] == sa.shape[0] else 0
            role = _owner.rank_name(self.me)
            path = os.path.join(DUMP_DIR if os.path.isdir(DUMP_DIR) else "/tmp", f"ls-stamps3-{role}.bin")
            with open(path, "ab") as f:            # (v3: the header adds nch and the counts' columns; counts last)
                f.write(struct.pack("<dqqqqqq", time.time(), self.steps, self.calls, sa.shape[0], sa.shape[1],
                                    self.nch, ccols))
                f.write(sa.tobytes())
                f.write(sr.tobytes())
                if ccols:
                    f.write(cn.astype("int64").tobytes())
            if self.stamps_p is not None:
                self._dump_phase()
            if KDA_HEADS and self.stamps_k is not None:
                self._dump_rows(self.stamps_k, "ls-kda")
            return True
        except Exception as ex:  # noqa: BLE001
            _LOG(f"K31_LS: the stamps snapshot failed ({type(ex).__name__}: {ex}); no more are taken")
            return False

    def _write_dump(self) -> None:
        hd = (ctypes.c_uint64 * 16).from_address(self.dump_h)
        seq, rows, hcols = hd[1], hd[5], hd[10]
        if self.first_mm is None:
            self.first_mm = int(seq)
        n = 128 + rows * hcols * 2
        role = _owner.rank_name(self.me)
        path = os.path.join(DUMP_DIR if os.path.isdir(DUMP_DIR) else "/tmp",
                            f"ls-dump-{role}-s{seq >> 8}-t{seq & 255}.bin")
        try:
            with open(path, "wb") as f:
                f.write(ctypes.string_at(self.dump_h, n))
            _LOG(f"K31_LS: the input of the mismatching call at step {seq >> 8} layer tag {seq & 255} ({hd[2]} rows, "
                 f"the step's real rows {hd[3]}, this call's first row {hd[4]}, {rows} dumped) written to {path}")
        except OSError as ex:
            _LOG(f"K31_LS: the mismatch dump could not be written to {path}: {ex}")
        self.dumped += 1
        hd[0] = 0
        if self.dumped < DUMPS:                                             # re-armed: the next mismatch dumps too
            self.status[7] = 0

    def step(self, ntok: int = 1) -> None:
        """Once per engine step (execute_model), for the log only: the counter that tags the messages advances in the
        forward itself (exchange)."""
        if self.serving and ntok > 0:
            self.steps += 1
            self.ntok.fill_(int(ntok))
        if self.serving and self.count_steps:
            self.seq.add_(1)

    def mask(self, idx: int, ids: torch.Tensor) -> torch.Tensor:
        """The picks of experts this station does not own dropped (id -1) in place; the weights stay (global ranks)."""
        from . import vstub
        j = self.j[idx]
        if not ids.is_contiguous():
            keep = (self.mine[j][ids.clamp_min(0).long()] != 0) & (ids >= 0)
            return torch.where(keep, ids, torch.full_like(ids, -1))
        n = ids.numel()
        vstub._own_mask_k[(1,)](ids, self.mine[j], n, BLOCK=max(16, 1 << (n - 1).bit_length()), num_warps=4)
        return ids

    def _dump_args(self, hh: torch.Tensor, row0: int):
        """duok_x_recv2's dump arguments: h, its columns, the step's real rows, this call's first row, the buffer."""
        cols = hh.shape[-1]
        rows = min(DUMP_ROWS, (self.dump_bytes - 128) // (cols * 2)) if self.dump_d else 0
        return (hh.data_ptr() if rows else None, cols, self.ntok.data_ptr(), int(row0), self.dump_d or None, rows)

    def exchange(self, idx: int, c_own: torch.Tensor, h: torch.Tensor, row0: int = 0, call: int = 0,
                 split: bool = False) -> torch.Tensor:
        """bf16(Q(C_A) + Q(C_B)) [T, 3584] for this layer: this station's partial sent, the peer's received (with the
        checksums of h and of the owner table checked against the peer's). split (K31_PROMPT_GRAPHS, calls of more than
        T_MAX rows): the send now; returns (the rows, a function that launches the receive into them, or None)."""
        if not self.serving and not torch.cuda.is_current_stream_capturing():
            return (c_own, None) if split else c_own                       # start-up's eager steps: local only
        j = self.j[idx]
        if call >= CALLS:
            raise RuntimeError(f"K31_LS: call {call} of a layer (at most {CALLS}: K31_LS_CALLS)")
        sent, self.joint_sent = self.joint_sent == idx, None               # (K31_LS_JOINT_LEAN: joint_send's finish)
        if j == 0 and call == 0 and not sent:
            self._advance()                                                # a forward begins (captured in graphs)
        T = c_own.shape[0]
        if T > TBIG or c_own.shape[1] != H:
            raise RuntimeError(f"K31_LS: a partial of {tuple(c_own.shape)} (up to {TBIG} x {H}: K31_LS_TBIG)")
        st = torch.cuda.current_stream().cuda_stream
        c = c_own.contiguous()
        hh = h.contiguous()
        cks = self.cks[j]
        rc = self._cks_join(j, hh, row0, st)                               # (row0: this call's first row)
        out = torch.empty_like(c)
        if T <= T_MAX:                                                     # this layer's own slots
            off = (j * CALLS + call) * self.per_layer                   # this call's own slots
            k = j * CALLS + call
            ss = self.stamps_s[k].data_ptr() if STAMPS else None
            sr = self.stamps_r[k].data_ptr() if STAMPS else None
            rc |= self.dk.duok_x_send3(st, c.data_ptr(), T, H, self.nch, self.wire, self.arena + off, off,
                                       self.bells_d, self.bell_stride, RING_ARG, self.ringst.data_ptr(), j + 1,
                                       cks.data_ptr(), self.plan_word.data_ptr(), ss,
                                       self.seq.data_ptr(), off, self.cnt.data_ptr(), _bound(), self.status_d,
                                       *self.stamp_args)
            if self.n_ranks == 2:
                rc |= self.dk.duok_x_recv3(st, self.arena + self.region + off, T, H, self.nch, self.wire, c.data_ptr(),
                                           j + 1, cks.data_ptr(), self.plan_word.data_ptr(), out.data_ptr(), sr,
                                           _bound(), self.status_d, self.seq.data_ptr(), *self._dump_args(hh, row0),
                                           *self.stamp_args)
            else:
                pb = [self.arena + (1 + p) * self.region + off for p in range(self.n_peers)]
                rc |= self._recv_n(st, pb, T, H, self.nch, self.wire, c, j + 1, cks, out, sr, hh, row0,
                                   *self.stamp_args)
        elif sent:                                                         # one message, in the same slot: receive it
            off = (j % 2) * self.big_slot
            if self.n_ranks == 2:
                rc |= self.dk.duok_x_recv3(st, self.big + self.big_region + off, T, H, 1, 0, c.data_ptr(), 128 + j + 1,
                                           cks.data_ptr(), self.plan_word.data_ptr(), out.data_ptr(), None, _bound(),
                                           self.status_d, self.seq.data_ptr(), *self._dump_args(hh, row0), 0, -1)
            else:
                pb = [self.big + (1 + p) * self.big_region + off for p in range(self.n_peers)]
                rc |= self._recv_n(st, pb, T, H, 1, 0, c, 128 + j + 1, cks, out, None, hh, row0, 0, -1)
        else:                                                              # a prompt chunk: slot j % 2 of the big ones
            off = (j % 2) * self.big_slot
            if j == 0 and hasattr(self.dk, "duok_x_blocks"):               # (K31_LS_X_BLOCKS, a runtime flag)
                from . import flags
                self.dk.duok_x_blocks(int(flags.num("K31_LS_X_BLOCKS", 0)))
            wire = 1 if WIRE_BIG and T > WIRE_BIG_ROWS else self.wire
            rc |= self.dk.duok_x_send3(st, c.data_ptr(), T, H, self.nch, wire, self.big + off, off,
                                       self.bells_big_d, self.bell_stride, RING_ARG, self.ringst_big.data_ptr(),
                                       128 + j + 1, cks.data_ptr(), self.plan_word.data_ptr(), None,
                                       self.seq.data_ptr(), off, self.cnt[self.nch:].data_ptr(), _bound(),
                                       self.status_d, 0, -1)

            def receive():
                if self.n_ranks == 2:
                    return self.dk.duok_x_recv3(st, self.big + self.big_region + off, T, H, self.nch, wire, c.data_ptr(),
                                                128 + j + 1, cks.data_ptr(), self.plan_word.data_ptr(), out.data_ptr(),
                                                None, _bound(), self.status_d, self.seq.data_ptr(),
                                                *self._dump_args(hh, row0), 0, -1)
                pb = [self.big + (1 + p) * self.big_region + off for p in range(self.n_peers)]
                return self._recv_n(st, pb, T, H, self.nch, wire, c, 128 + j + 1, cks, out, None, hh, row0, 0, -1)
            if split:
                if rc:
                    raise RuntimeError(f"K31_LS: exchange launch failed ({rc})")
                self.calls += 1
                return out, receive
            rc |= receive()
        if rc:
            raise RuntimeError(f"K31_LS: exchange launch failed ({rc})")
        self.calls += 1
        return (out, None) if split else out

    def exchange_up_many(self, idx: int, c_own: torch.Tensor, h: torch.Tensor, sh: torch.Tensor, norm_w: torch.Tensor,
                         iw, eps: float, half: bool = False):
        """K31_LS_MANY_UP: sh += up(rms_norm(bf16(C_A + C_B))) [T, 7168] for a decode batch whose partial its joint finish
        has sent (K31_LS_JOINT_LEAN), the peer's taken straight from its landing slot; sh complete. half: sh holds this
        station's shared expert, the peer's is taken from its slot too (shared_half_many). None: the batch takes exchange()
        and the transform (both stations decide alike)."""
        from . import upmany
        T = c_own.shape[0]
        if self.joint_sent != idx or not upmany.takes(iw, T) or c_own.dim() != 2 or not c_own.is_contiguous() or \
                sh.dim() != 2 or not sh.is_contiguous() or sh.dtype != torch.bfloat16 or tuple(sh.shape) != (T, iw.N) or \
                norm_w.dtype != torch.bfloat16:
            return None
        self.joint_sent = None
        j = self.j[idx]
        rc = self._cks_join(j, h.contiguous(), 0, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"K31_LS_MANY_UP: the checksum's launch failed ({rc})")
        off = (j % 2) * self.big_slot
        if self.n_ranks == 2:
            xs = self.xs + self.xs_region + self.xs_many + (j % 2) * self.xs_many_slot if half else None   # (its landing slot)
            upmany.run(c_own, self.big + self.big_region + off, norm_w, sh, iw, eps, self.cks[j], self.plan_word,
                       self.seq, 128 + j + 1, self.status_d, _bound(), s_peer=xs)
        else:
            pb = [self.big + (1 + p) * self.big_region + off for p in range(self.n_peers)]
            xsl = [self.xs + (1 + p) * self.xs_region + self.xs_many + (j % 2) * self.xs_many_slot
                   for p in range(self.n_peers)] if half else None
            upmany.run_n(c_own, pb, norm_w, sh, iw, eps, self.cks[j], self.plan_word, self.seq, 128 + j + 1,
                         self.status_d, _bound(), self.n_ranks, self.me, s_peers=xsl)
        self.calls += 1
        return sh

    def exchange_up(self, idx: int, c_own: torch.Tensor, h: torch.Tensor, shared: torch.Tensor, norm_w: torch.Tensor,
                    iw, eps: float, row0: int = 0, call: int = 0) -> torch.Tensor:
        """K31_LS_UPST: shared + up(rms_norm(bf16(C_A + C_B))) [T, 7168] for a decode block of up to 6 rows, the peer's
        partial consumed by the staged up-projection straight from its landing slot (one BF16 chunk)."""
        if not self.serving and not torch.cuda.is_current_stream_capturing():
            return None                                                    # start-up: the caller's local path
        j = self.j[idx]
        if call >= CALLS:
            raise RuntimeError(f"K31_LS: call {call} of a layer (at most {CALLS}: K31_LS_CALLS)")
        if j == 0 and call == 0:
            self._advance()                                                # a forward begins (captured in graphs)
        T = c_own.shape[0]
        st = torch.cuda.current_stream().cuda_stream
        c = c_own.contiguous()
        hh = h.contiguous()
        cks = self.cks[j]
        rc = self._cks_join(j, hh, row0, st)                               # (row0: this call's first row)
        off = (j * CALLS + call) * self.per_layer                       # this call's own slots
        rc |= self.dk.duok_x_send3(st, c.data_ptr(), T, H, 1, 0, self.arena + off, off, self.bells_d,
                                   self.bell_stride, RING_ARG, self.ringst.data_ptr(), j + 1,
                                   cks.data_ptr(), self.plan_word.data_ptr(), None, self.seq.data_ptr(), off,
                                   self.cnt.data_ptr(), _bound(), self.status_d, 0, -1)
        y = torch.empty_like(shared)
        sh = shared.contiguous()
        if self.n_ranks == 2:
            rc |= self.up.duo_up_staged2(st, iw.q.data_ptr(), iw.s.data_ptr(), c.data_ptr(),
                                         self.arena + self.region + off, sh.data_ptr(), None, norm_w.data_ptr(),
                                         float(eps), T, sh.shape[1], H, j + 1, y.data_ptr(), None, None, None, _bound(),
                                         self.status_d, 0, None, self.seq.data_ptr(), cks.data_ptr(),
                                         self.plan_word.data_ptr())
        else:
            pb = [self.arena + (1 + p) * self.region + off for p in range(self.n_peers)]
            ua = self._up_args_n(iw, c.data_ptr(), pb, sh, norm_w, eps, T, j + 1, y, None, cks)
            rc |= self.up.duo_up_staged3_n(st, ctypes.byref(ua), 0)
        if rc:
            raise RuntimeError(f"K31_LS_UPST: launch failed ({rc})")
        self.ups += 1
        return y

    # ------------------------------------------------------------------------------------------- K31_LS_LEAN
    def lean_send(self, idx: int, call: int, row0: int, T: int):
        """K31_LS_LEAN, where a call's band finish is about to be enqueued (on the forward's stream, before the finish's
        stream forks): None if the call keeps the chunked exchange (no early checksum of this call's h pending, more
        than LEAN_ROWS rows, start-up's eager steps); else (the finish's LsSend arguments, the early checksum's event, which
        the finish's stream must wait for). The forward's first call advances the counter here (exchange() does it on
        the chunked path), and the call is marked sent: its exchange site must take exchange_lean (lean_take).
        Both stations decide alike: the same switches, rows and serving state."""
        if not self.lean_call(T, call):
            return None
        j = self.j[idx]
        p = self.cks_pending
        if p is None or p[0] != j or p[2] != int(row0):
            return None                                                    # (the trailer needs the call's checksums of
        ev = p[3]                                                          # h, started early: hook.py always does)
        if j == 0 and call == 0:
            self._advance()                                                # a forward begins (captured in graphs)
        off = (j * CALLS + call) * self.per_layer
        k = j * CALLS + call
        a = _LsSend(self.arena + off, self.bells_d + self.nch * self.bell_stride, self.ringst_lean.data_ptr(),
                    self.cks[j].data_ptr(), self.plan_word.data_ptr(), self.seq.data_ptr(),
                    self.stamps_p[k].data_ptr() if self.stamps_p is not None else None, self.status_d,
                    off, _bound(), off, RING_ARG, j + 1, STAMP_MASK if self.stamps_p is not None else 0)
        self.lean_sent = (idx, call)
        return a, ev

    def joint_send(self, idx: int, T: int):
        """K31_LS_JOINT_LEAN, where a decode batch's joint finish of T rows is about to be enqueued (on the forward's
        stream, before the finish's stream forks): (the finish's LsSend arguments, the early checksum's event, which
        the finish's stream must wait for), or None: the batch keeps exchange()'s send. The message takes the layer's
        big slot, as exchange()'s would; the layer's exchange() then only receives. Both stations decide alike."""
        if not JOINT_LEAN or not T_MAX < T <= TBIG or not self.live():
            return None
        j = self.j[idx]
        p = self.cks_pending
        if p is None or p[0] != j or p[2] != 0:
            return None
        if j == 0:
            self._advance()                                                # a forward begins (captured in graphs)
        off = (j % 2) * self.big_slot
        a = _LsSend(self.big + off, self.bells_big_d, self.ringst_big.data_ptr(), self.cks[j].data_ptr(),
                    self.plan_word.data_ptr(), self.seq.data_ptr(), None, self.status_d, off, _bound(), off, RING_ARG,
                    128 + j + 1, 0)
        self.joint_sent = idx
        return a, p[3]

    def lean_call(self, T: int, call: int = 0) -> bool:
        """K31_LS_LEAN: whether a call of T rows takes the lean path when its finish allows (both stations alike)."""
        return LEAN and 1 <= T <= LEAN_ROWS and call < CALLS and (self.serving or torch.cuda.is_current_stream_capturing())

    def _advance(self) -> None:
        """The forward's first call: the counter advances once (begin() may have done it already)."""
        if self.count_steps:
            return
        if self.begun:
            self.begun = False
        else:
            self.seq.add_(1)

    def begin_rows(self) -> None:
        """K31_PROMPT_ROWS_SPLIT: a forward's first split attention layer comes before its first MoE exchange: the
        counter advances there (on the forward's stream, as begin() does), so the rows' messages carry this forward's
        number; the first exchange then leaves it (_advance)."""
        if not self.count_steps:
            self.seq.add_(1)
            self.begun = True

    def begin(self, idx: int, call: int, T: int) -> None:
        """K31_LS_SHARED_HALF, at the start of a MoE call before the shared side stream forks: the forward's first call
        advances the counter here, so the shared rows' send on the side stream tags the right forward."""
        if SHARED_HALF and self.j[idx] == 0 and call == 0 and not self.count_steps and self.lean_call(T, call):
            self.seq.add_(1)
            self.begun = True

    def shared_half(self, mlp, idx: int, call: int, h: torch.Tensor) -> torch.Tensor:
        """K31_LS_SHARED_HALF, on the shared side stream: this station's shared expert of the layer (S_own [T, 7168]),
        then its rows sent to the peer's Xs slot of this call (a second message, its own doorbell)."""
        from . import shhalf
        hf = self.halves.get(id(mlp))
        if hf is None:
            hf = self.halves[id(mlp)] = shhalf.make(mlp, self.me, self.n_ranks)
        self.half = hf
        j = self.j[idx]
        off = (j * CALLS + call) * self.xs_slot
        if getattr(hf, "sends", False):                    # K31_SHARED_I8_RING: the int8 down's last block sends
            self.xs_sent += 1
            return hf(h, send=self._xs_send(j, off))
        s = hf(h).contiguous()
        T = s.shape[0]
        st = torch.cuda.current_stream().cuda_stream
        rc = self.dk.duok_x_send3(st, s.data_ptr(), T, HS, 1, 0, self.xs + off, off,
                                  self.bells_d + (self.nch + 1) * self.bell_stride, self.bell_stride, RING_ARG,
                                  self.ringst_xs.data_ptr(), j + 1, None, self.plan_word.data_ptr(), None,
                                  self.seq.data_ptr(), off, self.cnt_xs.data_ptr(), _bound(), self.status_d, 0, -1)
        if rc:
            raise RuntimeError(f"K31_LS_SHARED_HALF: the shared rows' send failed ({rc})")
        self.xs_sent += 1
        return s

    def many_half(self, T: int) -> bool:
        """K31_LS_MANY_HALF: whether a decode batch of T rows computes the shared experts by halves (both stations alike):
        int8 rows (K31_SHARED_I8), the joint finish's lean send, 9 - 24 rows."""
        from . import i8tc, shhalf
        return i8tc.HALF and shhalf.I8 and SHARED_HALF and JOINT_LEAN and T_MAX < T <= shhalf.HalfMany.MAXT and self.live()

    def begin_many(self, idx: int, T: int) -> None:
        """begin() for a decode batch: its first layer's shared rows leave before the finish advances the counter."""
        if self.j[idx] == 0 and not self.count_steps and self.many_half(T):
            self.seq.add_(1)
            self.begun = True

    def shared_half_many(self, mlp, idx: int, h: torch.Tensor) -> torch.Tensor:
        """K31_LS_MANY_HALF, on the shared side stream: shared_half for a decode batch (T rows in the layer's big Xs slot)."""
        from . import shhalf
        hf = self.halves.get(("many", id(mlp)))
        if hf is None:
            hf = self.halves[("many", id(mlp))] = shhalf.HalfMany(mlp, self.me, self.n_ranks)
        j = self.j[idx]
        off = self.xs_many + (j % 2) * self.xs_many_slot
        if shhalf.RING:                                    # K31_SHARED_I8_RING: the down's last block sends the rows
            self.xs_sent += 1
            return hf(h, send=self._xs_send(j, off, 128 + j + 1))
        s = hf(h)
        rc = self.dk.duok_x_send3(torch.cuda.current_stream().cuda_stream, s.data_ptr(), s.shape[0], HS, 1, 0,
                                  self.xs + off, off, self.bells_d + (self.nch + 1) * self.bell_stride, self.bell_stride,
                                  RING_ARG, self.ringst_xs.data_ptr(), 128 + j + 1, None, self.plan_word.data_ptr(), None,
                                  self.seq.data_ptr(), off, self.cnt_xs.data_ptr(), _bound(), self.status_d, 0, -1)
        if rc:
            raise RuntimeError(f"K31_LS_MANY_HALF: the shared rows' send failed ({rc})")
        self.xs_sent += 1
        return s

    def recv_shared_many(self, idx: int, s_own: torch.Tensor) -> torch.Tensor:
        """K31_LS_MANY_HALF where the receive in one kernel does not take the batch: canonical bf16(sum_r S_r)."""
        j = self.j[idx]
        off = self.xs_many + (j % 2) * self.xs_many_slot
        so, out = s_own.contiguous(), torch.empty_like(s_own)
        st = torch.cuda.current_stream().cuda_stream
        if self.n_ranks == 2:
            rc = self.dk.duok_x_recv3(st, self.xs + self.xs_region + off, so.shape[0], HS, 1, 0, so.data_ptr(),
                                      128 + j + 1, None, self.plan_word.data_ptr(), out.data_ptr(), None,
                                      _bound(), self.status_d, self.seq.data_ptr(), None, 0, None, 0, None, 0, 0, -1)
        else:
            pb = [self.xs + (1 + p) * self.xs_region + off for p in range(self.n_peers)]
            rc = self._recv_n(st, pb, so.shape[0], HS, 1, 0, so, 128 + j + 1, None, out, None, None, 0, 0, -1)
        if rc:
            raise RuntimeError(f"K31_LS_MANY_HALF: the shared rows' receive failed ({rc})")
        return out

    def _xs_send(self, j: int, off: int, tag: int = None):
        """The message of the half's rows, for the down's last block (K31_SHARED_I8_RING)."""
        from . import shhalf
        return shhalf.ShSend(
            slot=self.xs + off, bell=self.bells_d + (self.nch + 1) * self.bell_stride, ringst=self.ringst_xs.data_ptr(),
            plan=self.plan_word.data_ptr(), seq_ctr=self.seq.data_ptr(), cnt=self.cnt_xs.data_ptr(), status=self.status_d,
            dst_base=off, timeout_ns=_bound(), src_off=off, ring_k=RING_ARG, tag=j + 1 if tag is None else tag)

    # ------------------------------------------------------------------------------------------- K31_HQ
    def hq_half(self, mlp):
        """The layer's shared half if its down sends for itself (int8 rows, K31_SHARED_I8_RING) and K31_HQ supports its
        unit count (3072 for N=2, 2048 for N=3), else None."""
        from . import hq, shhalf
        hf = self.halves.get(id(mlp))
        if hf is None:
            hf = self.halves[id(mlp)] = shhalf.make(mlp, self.me, self.n_ranks)
        if not getattr(hf, "sends", False) or getattr(hf, "U", shhalf.U) not in hq.SUPPORTED_NU:
            return None
        return hf

    def hq_args(self, idx: int) -> dict:
        """What the merged kernel of layer idx's first call does for the lockstep: h's checksum (cksum_early's), the stamp of
        h's readiness, the word that says its latent rows are out."""
        j = self.j[idx]
        if self.hq_word is None:
            self.hq_word = torch.zeros(1024, dtype=torch.int64, device=self.seq.device)
        return dict(cks=self.cks[j], nrows=self.ntok, words=(self.hq_word.data_ptr() + 8 * 16 * (j % 64),
                                                             self.seq.data_ptr(), j + 1),
                    stamps=self.stamps_p[j * CALLS].data_ptr() if self.stamps_p is not None else None,
                    stamp_mask=STAMP_MASK if self.stamps_p is not None else 0)

    def stamp_row(self, idx: int):
        """(the address of layer idx's first call's row of the phase stamps, their mask), or None without them."""
        return None if self.stamps_p is None else (self.stamps_p[self.j[idx] * CALLS].data_ptr(), STAMP_MASK)

    def hq_done(self, idx: int, h: torch.Tensor, ev) -> None:
        """The checksum of h is there once ev is (cksum_early's, by the merged kernel)."""
        self.cks_pending = (self.j[idx], h.data_ptr(), 0, ev)

    def half_down(self, hf, idx: int, act: torch.Tensor, late=False):
        """shared_half's second part for layer idx's first call, on the shared side stream: the down from the merged
        kernel's act, which sends its rows. -> (the rows, the address of the word that gets the call's sequence once they
        are there). late (K31_HQ_LATE): the up-projection polls that word, and is launched once this kernel's blocks run. 2
        (K31_HQ_DOWN): on the forward's stream, the merged kernel's programmatic dependent."""
        from . import hq
        j = self.j[idx]
        if self.hq_done_w is None:
            self.hq_done_w = torch.zeros(1024, dtype=torch.int64, device=self.seq.device)
        self.xs_sent += 1
        done = self.hq_done_w.data_ptr() + 8 * 16 * (j % 64)
        return hq.down(hf, act, send=self._xs_send(j, j * CALLS * self.xs_slot), done=done, early=late), done

    def recv_shared(self, idx: int, call: int, s_own: torch.Tensor) -> torch.Tensor:
        """K31_LS_SHARED_HALF where the staged up-projection does not receive the call: canonical bf16(sum_r S_r)
        [T, 7168] from the peers' rows in this call's Xs slot."""
        j = self.j[idx]
        T = s_own.shape[0]
        off = (j * CALLS + call) * self.xs_slot
        out = torch.empty_like(s_own)
        so = s_own.contiguous()
        st = torch.cuda.current_stream().cuda_stream
        if self.n_ranks == 2:
            rc = self.dk.duok_x_recv3(st, self.xs + self.xs_region + off, T, HS, 1, 0,
                                      so.data_ptr(), j + 1, None, self.plan_word.data_ptr(), out.data_ptr(), None,
                                      _bound(), self.status_d, self.seq.data_ptr(), None, 0, None, 0, None, 0, 0, -1)
        else:
            pb = [self.xs + (1 + p) * self.xs_region + off for p in range(self.n_peers)]
            rc = self._recv_n(st, pb, T, HS, 1, 0, so, j + 1, None, out, None, None, 0, 0, -1)
        if rc:
            raise RuntimeError(f"K31_LS_SHARED_HALF: the shared rows' receive failed ({rc})")
        return out

    # ------------------------------------------------------------------------------------------- K31_LATE
    def lean_landing(self, idx: int, call: int) -> int:
        """The address of the peer's partial of (layer idx, call) as it landed (K31_LS_LEAN's slot: plain [T, 3584] BF16
        rows, or the flow layout when k_up_flow received it); it stays put until the next forward's message."""
        return self.arena + self.region + (self.j[idx] * CALLS + call) * self.per_layer

    def tear(self, n: int, skip: int = 64) -> int:
        """2.0, tests only (K31_LS_TEAR): the n-th message from now on to the peer's slot of the last MoE layer's
        first call (its lean slot; a chunked call's first chunk) leaves without its first `skip` bytes (duolink.cc
        duo_proxy_tear), so that slot lands torn in the peer: the previous forward's bytes under a fresh trailer. Two
        stations only. Returns the slot's offset."""
        if self.n_ranks != 2 or self.loop:
            raise RuntimeError("K31_LS_TEAR: two stations only (tests)")
        f = getattr(self.lnk.lk, "duo_proxy_tear", None)
        if f is None:
            raise RuntimeError("K31_LS_TEAR: libduolink.so lacks duo_proxy_tear (rebuild duo/build.sh)")
        off = ((len(self.layers) - 1) * CALLS + 0) * self.per_layer
        f(self.proxy, off, int(skip), int(n))
        _LOG(f"K31_LS_TEAR (tests only): this station's message {n} from now to the peer's last-layer slot (offset {off}) "
             f"leaves without its first {skip} bytes")
        return off

    def late_slot(self, idx: int, call: int) -> int:
        """K31_LATE_SENDFUSE: the device address of (layer idx, call)'s late send slot, where the take writes the
        message's rows itself ([T, 3584] BF16, the transport's payload; late_send(..., fused=True) then rings it)."""
        return self.lt + (self.j[idx] * CALLS + call) * self.lt_slot

    def late_send(self, idx: int, call: int, v: torch.Tensor, stream, fused: bool = False) -> None:
        """K31_LATE: this station's late rows of (layer idx, call), v [T, 3584] BF16 (the pool's rows or zeros:
        late_take), to the peer's late slot of the call (a message of their own, on its own doorbell). fused: the rows
        are in the slot already (late_slot; K31_LATE_SENDFUSE): only the trailer and the ring (v gives T)."""
        j = self.j[idx]
        off = (j * CALLS + call) * self.lt_slot
        rc = self.dk.duok_x_send3(stream.cuda_stream, None if fused else v.data_ptr(), v.shape[0], H, 1, 0, self.lt + off, off,
                                  self.bells_d + (self.nch + 3 + KDA_MSGS) * self.bell_stride, self.bell_stride, RING_ARG,
                                  self.ringst_lt.data_ptr(), j + 1, None, self.plan_word.data_ptr(), None,
                                  self.seq.data_ptr(), off, self.cnt_lt.data_ptr(), _bound(), self.status_d, 0, -1)
        if rc:
            raise RuntimeError(f"K31_LATE: the late rows' send failed ({rc})")
        self.lt_sent += 1

    def late_recv(self, idx: int, call: int, v_own: torch.Tensor, out: torch.Tensor, stream) -> None:
        """K31_LATE: out = bf16(v_own + v_peer) [T, 3584], the peer's late rows of (layer idx, call) from this station's
        late slot (a one-chunk receive; one float add, so both stations sum the same two rows to the same bits)."""
        j = self.j[idx]
        off = (j * CALLS + call) * self.lt_slot
        rc = self.dk.duok_x_recv3(stream.cuda_stream, self.lt + self.lt_region + off, v_own.shape[0], H, 1, 0,
                                  v_own.data_ptr(), j + 1, None, self.plan_word.data_ptr(), out.data_ptr(), None,
                                  _bound(), self.status_d, self.seq.data_ptr(), None, 0, None, 0, None, 0, 0, -1)
        if rc:
            raise RuntimeError(f"K31_LATE: the late rows' receive failed ({rc})")

    # ------------------------------------------------------------------------------------------- K31_LS_KDA_HEADS
    def live(self) -> bool:
        """Whether a forward launched now exchanges with the peer (start-up's eager steps do not)."""
        return self.serving or torch.cuda.is_current_stream_capturing()

    def kda_send(self, idx: int, T: int, whole: bool = False):
        """The KDA layer idx's messages of T rows (up to KDA_ROWS) from its send slot (kda_rows): the fields of kdacore.cu's
        arguments that make the core send them. whole: the rows, BF16, lie end to end and leave as one message (the DSA
        chain's value kernel)."""
        off = (idx % KDA_SLOTS) * self.kda_slot
        self.kda_sent += 1
        f = dict(
            bell=self.bells_d + (self.nch + 2) * self.bell_stride, ringst=self.ringst_kda.data_ptr(),
            cnt=self.cnt_kda.data_ptr(), plan=self.plan_word.data_ptr(), seq_ctr=self.seq.data_ptr(), tag=idx + 1,
            status=self.status_d, timeout_ns=TIMEOUT_NS, dst_base=off, src_off=off, ring_k=RING_ARG,
            payload=T * self.kda_kh * 2,
            stamp_mask=STAMP_MASK, rstamp=self.stamps_k[idx, 6:].data_ptr() if self.stamps_k is not None else None)
        if not whole:
            f.update(payload=T * KDA_COLS * 2, bell_stride=self.bell_stride, out_g=T * KDA_COLS + 32, f16=1)
        return f

    def kda_rows(self, idx: int) -> int:
        """The address of this station's own rows of the KDA layer idx (its send slot), by message (kda_send's out_g)."""
        return self.kda + (idx % KDA_SLOTS) * self.kda_slot

    def kda_recv(self, idx: int, T: int, whole: bool = False):
        """The peer's messages of the KDA layer idx: (its landing slot's address, the fields of i8rows.cu's arguments
        that make o_proj wait for them). whole: as kda_send's."""
        land = self.kda + self.kda_region + (idx % KDA_SLOTS) * self.kda_slot
        g = T * KDA_COLS + 32
        rows = dict(trailer=land + T * KH * 2) if whole else dict(trailer=land + T * KDA_COLS * 2, xg=g, tg=2 * g, f16=1)
        return land, dict(rows, seq_ctr=self.seq.data_ptr(), plan=self.plan_word.data_ptr(),
                          tag=idx + 1, timeout_ns=_bound(), status=self.status_d, stamp_mask=STAMP_MASK,
                          stamps=self.stamps_k[idx].data_ptr() if self.stamps_k is not None else None)

    def kda_recv_n(self, idx: int, T: int, whole: bool = False):
        """Multi-peer KDA/DSA o_proj inputs in canonical global rank order 0..n_ranks-1:
        (xs, trailers, rb0, nrb, ldx, meta) for i8rows.linear_n."""
        off = (idx % KDA_SLOTS) * self.kda_slot
        xs, trailers, rb0, nrb, ldx = [], [], [], [], []
        for r, (h0, nh) in enumerate(self.kda_ranges):
            kh = nh * 128
            rb0.append(h0 // 8)
            nrb.append(nh // 8)
            ldx.append(kh if whole else KDA_COLS)
            if r == self.me:
                xs.append(self.kda + off)
                trailers.append(0)
            else:
                p = r if r < self.me else r - 1
                land = self.kda + (1 + p) * self.kda_region + off
                xs.append(land)
                trailers.append(land + T * (kh if whole else KDA_COLS) * 2)
        if whole:
            rows = dict(xg=KDA_COLS, tg=0, f16=0)
        else:
            g = T * KDA_COLS + 32
            rows = dict(xg=g, tg=2 * g, f16=1)
        meta = dict(rows, seq_ctr=self.seq.data_ptr(), plan=self.plan_word.data_ptr(),
                    tag=idx + 1, timeout_ns=_bound(), status=self.status_d, stamp_mask=STAMP_MASK,
                    stamps=self.stamps_k[idx].data_ptr() if self.stamps_k is not None else None)
        return xs, trailers, rb0, nrb, ldx, meta

    def kda_exchange(self, idx: int, own: torch.Tensor) -> torch.Tensor:
        """For N = 2: the peer's rows [T, KH] for this station's rows `own` [T, KH] BF16.
        For N > 2: the gathered full rows [T, 96 * 128] BF16 across all ranks for this station's `own` [T, kda_kh]."""
        T = own.shape[0]
        if T > KDA_BIG:
            raise RuntimeError(f"K31_LS_KDA_HEADS: {T} decode rows in one forward (K31_LS_KDA_BIG={KDA_BIG})")
        off = self.kda_big + (idx % 2) * self.kda_big_slot
        st = torch.cuda.current_stream().cuda_stream
        c = own.contiguous()
        if self.n_ranks == 2:
            out = torch.empty_like(c)
            zero = torch.zeros_like(c)
            rc = self.dk.duok_x_send3(st, c.data_ptr(), T, KH, 1, 0, self.kda + off, off,
                                      self.bells_d + (self.nch + 2 + KDA_MSGS) * self.bell_stride, self.bell_stride, RING_ARG,
                                      self.ringst_kda[KDA_MSGS].data_ptr(), 128 + idx + 1, None, self.plan_word.data_ptr(),
                                      None, self.seq.data_ptr(), off, self.cnt_kda[KDA_MSGS:].data_ptr(), _bound(),
                                      self.status_d, 0, -1)
            rc |= self.dk.duok_x_recv3(st, self.kda + self.kda_region + off, T, KH, 1, 0, zero.data_ptr(), 128 + idx + 1,
                                       None, self.plan_word.data_ptr(), out.data_ptr(), None, _bound(), self.status_d,
                                       self.seq.data_ptr(), None, 0, None, 0, None, 0, 0, -1)
        else:
            big_k = self.kda_max_msgs
            rc = self.dk.duok_x_send3(st, c.data_ptr(), T, self.kda_kh, 1, 0, self.kda + off, off,
                                      self.bells_d + (self.nch + 2 + big_k) * self.bell_stride, self.bell_stride, RING_ARG,
                                      self.ringst_kda[big_k].data_ptr(), 128 + idx + 1, None, self.plan_word.data_ptr(),
                                      None, self.seq.data_ptr(), off, self.cnt_kda[big_k:].data_ptr(), _bound(),
                                      self.status_d, 0, -1)
            out = torch.empty((T, 96 * 128), dtype=torch.bfloat16, device=c.device)
            pb = [self.kda + (1 + p) * self.kda_region + off for p in range(self.n_peers)]
            ps = (ctypes.c_void_p * MAX_PEERS)(*[int(x) for x in pb])
            col0 = (ctypes.c_int * MAX_RANKS)(*[h0 * 128 for h0, _ in self.kda_ranges])
            cols = (ctypes.c_int * MAX_RANKS)(*[nh * 128 for _, nh in self.kda_ranges])
            ga = self.duolink.GatherArgsN(
                peers=ps, own=c.data_ptr(), owner_p=self.plan_word.data_ptr(), out=out.data_ptr(),
                status=self.status_d, seq_ctr=self.seq.data_ptr(), seq=128 + idx + 1, my_owner=0,
                timeout_ns=_bound(), col0=col0, cols=cols, T=T, H_total=96 * 128, n_ranks=self.n_ranks, me=self.me)
            rc |= int(self.dk.duok_x_gather_n(st, ctypes.byref(ga)))
        if rc:
            raise RuntimeError(f"K31_LS_KDA_HEADS: the rows' exchange failed to launch ({rc})")
        self.kda_bigs += 1
        return out

    def lean_take(self, idx: int, call: int) -> bool:
        """K31_LS_LEAN, at the call's exchange site: whether its finish sent it (then exchange_lean must receive it)."""
        if self.lean_sent is not None and self.lean_sent == (idx, call):
            self.lean_sent = None
            return True
        return False

    def exchange_lean(self, idx: int, c_own: torch.Tensor, h: torch.Tensor, shared: torch.Tensor = None,
                      norm_w: torch.Tensor = None, iw=None, eps: float = 0.0, row0: int = 0, call: int = 0,
                      xs: bool = False, own_done: int = 0, s_done: int = 0):
        """K31_LS_LEAN: the receiving half of a call whose band finish sent this station's partial (one message, the
        staged up-projection's slot format). With the up-projection's operands: shared + up(rms_norm(bf16(C_A + C_B)))
        [T, 7168] from k_up_rows, which polls the landing slot itself (the main stream holds the shared rows and the
        finish). Without them: bf16(C_A + C_B) [T, 3584] from a one-chunk receive, for the caller's own transform.
        own_done (K31_LS_UP_AHEAD, the address of the band state's word that the finish sets to the call's sequence
        once its rows are complete): the finish is the last thing on this stream, every other wait behind it, and
        k_up_rows is launched as its programmatic dependent: nothing may be launched or waited for in between.
        s_done (with own_done, K31_LS_UP_WARM=3): the address of a word that will hold the call's sequence (the value
        own_done's word gets) once `shared` is complete: the kernel waits for it, not the stream."""
        j = self.j[idx]
        T = c_own.shape[0]
        st = torch.cuda.current_stream().cuda_stream
        c = c_own.contiguous()
        hh = h.contiguous()
        cks = self.cks[j]
        if own_done:
            if c is not c_own and c.data_ptr() != c_own.data_ptr():
                raise RuntimeError("K31_LS_UP_AHEAD: the routed partial is not contiguous (a copy would run before the "
                                   "finish has completed it)")
            self.cks_pending = None                                        # (the finish's stream waited for it)
            rc = 0
        else:
            rc = self._cks_join(j, hh, row0, st)                           # (the receiver's own checksum of h)
        off = (j * CALLS + call) * self.per_layer
        k = j * CALLS + call
        if own_done:
            y = torch.empty_like(shared)
            ps = self.stamps_p[k].data_ptr() + 4 * 8 if self.stamps_p is not None else None
            c_own_ptr = self.arena + off if self.up_flow else c.data_ptr()
            if self.n_ranks == 2:
                xsl = self.xs + self.xs_region + (j * CALLS + call) * self.xs_slot if xs else None   # the peer's half
                rc = self.up.duo_up_staged4(st, iw.q.data_ptr(), iw.s.data_ptr(), c_own_ptr,
                                            self.arena + self.region + off, shared.data_ptr(), xsl, norm_w.data_ptr(),
                                            float(eps), T, shared.shape[1], H, j + 1, y.data_ptr(), ps, _bound(),
                                            self.status_d, self.seq.data_ptr(), cks.data_ptr(),
                                            self.plan_word.data_ptr(), STAMP_MASK if ps is not None else 0,
                                            11 if ps is not None else -1, own_done, s_done or None)
            else:
                pb = [self.arena + (1 + p) * self.region + off for p in range(self.n_peers)]
                xsl = [self.xs + (1 + p) * self.xs_region + (j * CALLS + call) * self.xs_slot
                       for p in range(self.n_peers)] if xs else None
                ua = self._up_args_n(iw, c_own_ptr, pb, shared, norm_w, eps, T, j + 1, y, ps, cks,
                                     STAMP_MASK if ps is not None else 0, 11 if ps is not None else -1,
                                     own_done=own_done, s_done=s_done or None, s_peers=xsl)
                rc = self.up.duo_up_staged4_n(st, ctypes.byref(ua))
            self.ups += 1
        elif shared is not None and iw is not None and norm_w is not None:
            y = torch.empty_like(shared)
            sh = shared.contiguous()
            ps = self.stamps_p[k].data_ptr() + 4 * 8 if self.stamps_p is not None else None
            if self.n_ranks == 2:
                xsl = self.xs + self.xs_region + (j * CALLS + call) * self.xs_slot if xs else None   # the peer's half
                rc |= self.up.duo_up_staged3(st, iw.q.data_ptr(), iw.s.data_ptr(), c.data_ptr(),
                                             self.arena + self.region + off, sh.data_ptr(), xsl, norm_w.data_ptr(),
                                             float(eps), T, sh.shape[1], H, j + 1, y.data_ptr(), None, None, ps,
                                             _bound(), self.status_d, 0, None, self.seq.data_ptr(), cks.data_ptr(),
                                             self.plan_word.data_ptr(), STAMP_MASK if ps is not None else 0,
                                             11 if ps is not None else -1)
            else:
                pb = [self.arena + (1 + p) * self.region + off for p in range(self.n_peers)]
                xsl = [self.xs + (1 + p) * self.xs_region + (j * CALLS + call) * self.xs_slot
                       for p in range(self.n_peers)] if xs else None
                ua = self._up_args_n(iw, c.data_ptr(), pb, sh, norm_w, eps, T, j + 1, y, ps, cks,
                                     STAMP_MASK if ps is not None else 0, 11 if ps is not None else -1, s_peers=xsl)
                rc |= self.up.duo_up_staged3_n(st, ctypes.byref(ua), 0)
            self.ups += 1
        else:
            y = torch.empty_like(c)
            if self.n_ranks == 2:
                rc |= self.dk.duok_x_recv3(st, self.arena + self.region + off, T, H, 1, 0, c.data_ptr(), j + 1,
                                           cks.data_ptr(), self.plan_word.data_ptr(), y.data_ptr(), None, _bound(),
                                           self.status_d, self.seq.data_ptr(), *self._dump_args(hh, row0), 0, -1)
            else:
                pb = [self.arena + (1 + p) * self.region + off for p in range(self.n_peers)]
                rc |= self._recv_n(st, pb, T, H, 1, 0, c, j + 1, cks, y, None, hh, row0, 0, -1)
        if rc:
            raise RuntimeError(f"K31_LS_LEAN: receive launch failed ({rc})")
        self.calls += 1
        self.leans += 1
        return y

    def _dump_phase(self) -> None:
        """K31_LS_LEAN's phase stamps (duo/lsphase.py pairs the stations' latched rows by the sequence)."""
        self._dump_rows(self.stamps_p, "ls-phase")

    def _dump_rows(self, stamps: torch.Tensor, name: str) -> None:
        """One snapshot of an int64 array appended to DUMP_DIR/NAME-ROLE.bin (header <dqq: time, rows, columns)."""
        sp = stamps.cpu().numpy()
        role = _owner.rank_name(self.me)
        path = os.path.join(DUMP_DIR if os.path.isdir(DUMP_DIR) else "/tmp", f"{name}-{role}.bin")
        with open(path, "ab") as f:
            f.write(struct.pack("<dqq", time.time(), sp.shape[0], sp.shape[1]))
            f.write(sp.astype("int64").tobytes())

    def line(self, s=None) -> str:
        s = self.status.tolist() if s is None else s
        last = ""
        if s[0]:
            e, f = s[5] & 0xFFFFFFFF, s[6] & 0xFFFFFFFF
            last = (f" (the last expected step {e >> 8} layer tag {e & 255}, its landing slot held step {f >> 8} "
                    f"layer tag {f & 255})")
        first = ""
        if s[1]:
            m = (self.first_mm if self.first_mm is not None else s[7]) & 0xFFFFFFFF
            first = f" (the first at step {m >> 8} layer tag {m & 255})"
        kda = f"; KDA by heads: {self.kda_sent} messages, {self.kda_bigs} long ones" if KDA_HEADS else ""
        if LATE:
            kda += f"; late rows: {self.lt_sent} messages"
        if getattr(self, "rows", None) is not None:
            from . import prows
            kda += f"; {self.rows.line()} ({prows.line()})"
        return (f"lockstep: {self.calls} exchanges ({self.ups} into the staged up-projection, {self.leans} sent by "
                f"the band finish){kda}, {s[0]} timeouts{last}, "
                f"{s[1]} input checksum mismatches{first}, {s[2]} owner table mismatches, sends that waited for the proxy "
                f"{s[4]} (gave up {s[3]}), proxy failures {self.lnk.lk.duo_proxy_failed(self.proxy)}; "
                f"{self.steps} engine steps")
