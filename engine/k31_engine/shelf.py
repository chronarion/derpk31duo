"""The lo2 shelf (K31_SHELF=1; derpk31duo 1.6, on by default in the duo's profile: SHELF_GB=auto, up to 52 GiB;
a design review rounds 18C 3.1 and 18D 4.1 item 2; docs/prefill.md "The lo2 shelf").

A staged expert is served from its hi2 record: the two high bits of each official 4-bit code, its scales lowered by one
(2-bit). Its lo2 record holds the rest, the two low bits and the official scales; the two together are Moonshot's exact
MXFP4 row (stager2.merge). Promotions read lo2 records from the model drive. The shelf keeps some of them in pinned host
memory beside the bank:

  which      this station's own experts that at start have neither a row in GPU memory nor a slot in the RTX's band
             (the bank-only experts), in the layers where a 2-bit expert costs the most, filled in this order
             (K31_SHELF_LAYERS): 72-83, 84-92, 48-59 (51.6 GiB on a duo station, 14.0 of the 18.8 weighted points:
             the most points a GiB [18C, calc]), then 60-71 (21.2 GiB more);
  how many   whole layers in that order while they fit the size, the next one cut to what is left (its experts by the
             rank file's order, most used first), the layers after it none;
  size       K31_SHELF_GB GiB (k31.sh's SHELF_GB); with K31_SHELF_AUTO=1 (SHELF_GB=auto) at most that much, and no more
             than leaves K31_SHELF_RESERVE_GB (20, as the KV store's) of the host's available memory and 4 GiB of the
             engine container's room. Without it exactly that size, or the start stops with a plain message;
  when       once vLLM's start-up is over (the KV cache, the drafter's pinned keys and values and the CUDA graphs are in
             place: the host's available memory is then what serving will have), before the first request: the
             store's L<idx>.lo2 records read as the bank is filled (storeio.read_records, O_DIRECT) and pinned
             (cudaHostRegister). About 4-9 s for 52 GiB [est: the bank fills' 9-18 GB/s].

In a prompt piece with the static plan (K31_PROMPT_STATIC) the copy lane's pool (celane.Pool) carries, in each shelf
layer, the lo2 records of the best-scored shelf experts the piece stages, up to K31_PROMPT_SHELF_GB (a runtime flag, 0.8
GB a layer: 86 records), beside their hi2 records, and lands them with one bulk merge a unit (stager2.merge_map) where the
expand would write the 2-bit rows: MegaMoE reads the exact rows. "Best-scored": the plan's integer scores as of the last
decision (Residency.last_scores; ties and the time before any decision by the rank file's order). The carried records
lead the layer's staging order (K31_PROMPT_SHELF_AT=last puts them at its end), so a unit's expands and merges each
cover one run of rows: one launch each.

Rider (K31_SHELF_PROMOTE=1, the default with the shelf; a runtime flag): a promotion of a shelf expert copies its lo2
record from the shelf instead of reading it from the drive.

Bits across the two stations: none of this is replicated. A station computes its own experts and sends the sum; which
precision it used never reaches a replicated decision (residency.py's K31_RES_PROMPT_SAME note: the plan hash covers the
plan's state alone). Nothing here writes the plan, the maps, the scores or the exchange's words: the stations agree bit
for bit as before, each with its own shelf (sized to its own host). Run to run: the shelf is a function of the start
maps, the rank file and the size; a piece's choice a function of the maps and the plan's integer scores.
"""
from __future__ import annotations

import mmap
import os
import sys
import time

import numpy as np

from . import flags

GIB = 1 << 30
GB = 1e9
E = 896
ON = os.environ.get("K31_SHELF", "0") == "1"
CAP_GB = float(os.environ.get("K31_SHELF_GB", "52") or 0)
AUTO = os.environ.get("K31_SHELF_AUTO", "0") == "1"
AUTO_GB = float(os.environ.get("K31_SHELF_AUTO_GB", "52") or 0)     # (the full automatic shelf: k31.sh's cap before
                                                                    # its room check; the plain line below)
LAYERS_SPEC = os.environ.get("K31_SHELF_LAYERS", "72-83,84-92,48-59,60-71")
RESERVE_GB = float(os.environ.get("K31_SHELF_RESERVE_GB", os.environ.get("K31_KV_HOST_RESERVE_GB", "20")) or 0)
CG_MARGIN = 4 << 30
READERS = max(1, int(os.environ.get("K31_SHELF_READERS", os.environ.get("K31_BANK_READERS", "12")) or 1))
PIECE = max(1, int(os.environ.get("K31_SHELF_PIECE", os.environ.get("K31_BANK_PIECE", "4")) or 1))
BUDGET_GB = 0.8                  # K31_PROMPT_SHELF_GB's default: lo2 bytes a layer a prompt piece may carry
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


class Layer:
    """One layer's shelf: the lo2 records of `experts` (ascending, as the store and the bank order them) in pinned host
    memory, record s at ptr + s x RL; slot[e] = s, or -1 when expert e is not on the shelf; rank[e] = e's place in the
    rank file's order (the tie-break)."""

    def __init__(self, idx: int, experts, RL: int, rank_pos):
        self.idx = idx
        self.experts = np.asarray(sorted(int(e) for e in experts), dtype=np.int64)
        self.slot = np.full(E, -1, dtype=np.int64)
        self.slot[self.experts] = np.arange(len(self.experts), dtype=np.int64)
        self.rank = np.asarray(rank_pos, dtype=np.int64)
        self.RL = int(RL)
        self.buf = None                   # the anonymous mmap (kept alive with the shelf)
        self.cpu = None                   # torch uint8 [n, RL] over it (pinned)
        self.ptr = 0                      # its address (registered with CUDA: the copy engines read it in place)

    @property
    def n(self) -> int:
        return int(len(self.experts))

    @property
    def nbytes(self) -> int:
        return self.n * self.RL

    def addr(self, s: int) -> int:
        return self.ptr + int(s) * self.RL


LAYERS: dict = {}                         # layer idx -> Layer (filled ones)
STATS = {"layers": 0, "staged": 0, "chosen": 0, "merged": 0, "lo_ahead": 0, "lo_copied": 0, "lo_dropped": 0,
         "lo_short": 0, "promote_shelf": 0}
_LAST_LOG = [0]


# --------------------------------------------------------------------------------------- the shelf's members (pure)
def layer_order(spec: str, have=None) -> list:
    """K31_SHELF_LAYERS ("72-83,84-92,48-59,60-71": ranges and single layers, in the order they are filled) -> the
    layers in that order, each once; with `have`, only those."""
    out, seen = [], set()
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        try:
            lo, hi = int(a), int(b) if b else int(a)
        except ValueError:
            raise ValueError(f"K31_SHELF_LAYERS={spec}: '{part}' is not a layer or a range of layers (72-83)")
        if hi < lo:
            raise ValueError(f"K31_SHELF_LAYERS={spec}: the range '{part}' runs backwards")
        for i in range(lo, hi + 1):
            if i not in seen and (have is None or i in have):
                seen.add(i)
                out.append(i)
    return out


def members(bank, hbm, band, rank=None) -> list:
    """A layer's shelf experts, best first: those of `bank` (the layer's bank records) with neither a row (`hbm`) nor a
    band slot (`band`), in the order of `rank` (the rank file's list for the layer, most used first); experts the list
    leaves out after it, by number."""
    out = set(int(e) for e in bank) - set(int(e) for e in hbm) - set(int(e) for e in band)
    first = []
    if rank is not None:
        seen = set()
        for e in rank:
            e = int(e)
            if e in out and e not in seen:
                seen.add(e)
                first.append(e)
    return first + sorted(out - set(first))


def rank_positions(order) -> np.ndarray:
    """int64 [896]: each expert's place in `order` (a layer's members, best first); experts not in it after them."""
    pos = np.full(E, len(order), dtype=np.int64) + np.arange(E, dtype=np.int64)
    for i, e in enumerate(order):
        pos[int(e)] = i
    return pos


def cut(order, counts: dict, rec_bytes: int, budget: int) -> dict:
    """{layer: records} of a shelf of `budget` bytes: the layers of `order` whole while they fit, the next one cut to
    what is left (its first records), none after it. Layers without members are passed over."""
    out, left = {}, int(budget)
    for idx in order:
        c = int(counts.get(idx, 0))
        if c <= 0:
            continue
        n = min(c, max(0, left) // int(rec_bytes))
        if n <= 0:
            break
        out[idx] = n
        left -= n * int(rec_bytes)
        if n < c:
            break
    return out


def room(cap_bytes: int, mi=None, cg="read", reserve_gb: float = None):
    """(bytes the shelf may take now, why): up to cap_bytes, leaving reserve_gb (K31_SHELF_RESERVE_GB) GiB of the host's
    available memory and 4 GiB of the engine container's room. mi: /proc/meminfo's numbers in bytes (read when None);
    cg: (limit, room) of the container, None for no limit, "read" to read them."""
    from . import kvtier
    reserve_gb = RESERVE_GB if reserve_gb is None else reserve_gb
    mi = kvtier.meminfo() if mi is None else mi
    cg = kvtier.cgroup_room() if cg == "read" else cg
    avail = int(mi.get("MemAvailable", 0))
    fit = avail - int(reserve_gb * GIB)
    why = f"{avail / GIB:.1f} GiB of host memory available, {reserve_gb:g} GiB kept free"
    if cg is not None:
        fit = min(fit, int(cg[1]) - CG_MARGIN)
        why += f"; {cg[1] / GIB:.1f} GiB of room under the engine's memory limit ({cg[0] / GIB:.0f} GiB), 4 GiB kept free"
    return max(0, min(int(cap_bytes), fit)), why


# ------------------------------------------------------------------------------------------ a piece's choice (pure)
def budget_records(RL: int) -> int:
    """K31_PROMPT_SHELF_GB (GB of lo2 records a layer a prompt piece may carry; runtime flag, 0.8) in records."""
    gb = flags.num("K31_PROMPT_SHELF_GB", BUDGET_GB)
    return max(0, int(float(gb) * GB // int(RL))) if RL else 0


def at_last() -> bool:
    return flags.get("K31_PROMPT_SHELF_AT", "first") == "last"


def choose(lay: Layer, slots, owners, scores, n_max: int) -> dict:
    """{bank slot: shelf slot} of the records a piece carries lo2 for: of `slots` (bank slots the piece stages; owners:
    the expert each holds, -1 none), the shelf experts with the n_max greatest scores (scores: [896] of the layer, or
    None), ties and no scores by the rank order."""
    if lay is None or n_max <= 0 or len(slots) == 0:
        return {}
    arr = np.asarray(slots, dtype=np.int64)
    own = np.asarray(owners, dtype=np.int64)
    s = np.where(own >= 0, lay.slot[np.maximum(own, 0)], -1)
    cand = np.nonzero(s >= 0)[0]
    if cand.size > n_max:
        rk = lay.rank[own[cand]]
        if scores is not None:
            sc = np.asarray(scores)[own[cand]]
            neg = -(sc.astype(np.float64) if sc.dtype.kind == "f" else sc.astype(np.int64))
            order = np.lexsort((rk, neg))            # the greatest score first, then the rank order
        else:
            order = np.argsort(rk, kind="stable")
        cand = np.sort(cand[order[:n_max]])
    return {int(arr[i]): int(s[i]) for i in cand}


def on_shelf(lay: Layer, owners) -> int:
    """How many of the experts `owners` (-1: none) are on the layer's shelf."""
    own = np.asarray(owners, dtype=np.int64)
    return int(((own >= 0) & (lay.slot[np.maximum(own, 0)] >= 0)).sum()) if lay is not None else 0


def arrange(cand, lo: dict, last: bool = False) -> list:
    """The layer's staging order (bank slots) with the carried records (keys of lo) first (or last), each group in the
    order it had."""
    if not lo:
        return list(cand)
    a = [b for b in cand if b in lo]
    o = [b for b in cand if b not in lo]
    return o + a if last else a + o


# ------------------------------------------------------------------------------------------------- the engine's side
def layer_of(idx: int):
    return LAYERS.get(idx)


def pick(st, cand, resv, j=None, count: bool = False):
    """{bank slot: shelf slot} for layer st's records `cand` (bank slots in staging order) in this piece, or {}: the
    shelf is off, has nothing of this layer, or the budget is 0. count: (that, how many of cand are on the shelf)."""
    lay = LAYERS.get(st.idx)
    n_max = budget_records(lay.RL) if lay is not None and lay.ptr else 0
    if n_max <= 0 or len(cand) == 0:
        return ({}, 0) if count else {}
    r = resv[0] if resv else None
    arr = np.asarray(cand, dtype=np.int64)
    if r is not None:
        if j is None:
            from .celane import _layer_j
            j = _layer_j(r, st.idx)
        if j is None:
            return ({}, 0) if count else {}
        own = r.bank_owner[j, arr]
        ls = getattr(r, "last_scores", None)
        scores = ls[j] if ls is not None else None
    else:
        bank = np.asarray(st.bank, dtype=np.int64)
        own = np.where(arr < len(bank), bank[np.minimum(arr, max(len(bank) - 1, 0))], -1)
        scores = None
    lo = choose(lay, arr, own, scores, n_max)
    return (lo, on_shelf(lay, own)) if count else lo


def record(idx: int, e: int):
    """The rider (K31_SHELF_PROMOTE, on by default): expert e's lo2 record on layer idx's shelf (a pinned uint8 tensor
    of RL bytes), or None."""
    lay = LAYERS.get(idx)
    if lay is None or lay.cpu is None or not flags.on("K31_SHELF_PROMOTE", "1"):
        return None
    s = int(lay.slot[int(e)])
    return lay.cpu[s] if s >= 0 else None


def note(chosen: int, merged: int) -> None:
    """A shelf layer's prompt rounds: records chosen, rows merged (the shelf experts staged: Pool.order)."""
    STATS["layers"] += 1
    STATS["chosen"] += chosen
    STATS["merged"] += merged


def log_line() -> str:
    s = STATS
    rl = next(iter(LAYERS.values())).RL if LAYERS else 0
    return (f"lo2 shelf: {s['merged']} rows merged exact in {s['layers']} layer calls ({s['merged'] * rl / GB:.1f} GB of "
            f"lo2 carried; {s['chosen']} chosen of {s['staged']} shelf experts staged; lo2 copied ahead and used "
            f"{s['lo_ahead']} of {s['lo_copied']}, dropped {s['lo_dropped']}, no scratch slot {s['lo_short']}); "
            f"promotions that took their lo2 from the shelf: {s['promote_shelf']}")


# --------------------------------------------------------------------------------------------- start: fill and pin
def _rank_lists(path: str) -> dict:
    """{layer: [experts, most used first]} from the rank file (K31_RANK), {} without one."""
    if not path or not os.path.exists(path):
        return {}
    import json
    raw = json.load(open(path))
    return {int(k): [int(e) for e in v] for k, v in raw.get("layers", raw).items()}


def plan(layers: dict, rank: dict, order: list) -> dict:
    """{layer: members best first} of the layers in `order` (layers: idx -> object with bank, hbm, band)."""
    out = {}
    for idx in order:
        st = layers.get(idx)
        if st is None:
            continue
        out[idx] = members(getattr(st, "bank", []) or [], getattr(st, "hbm", []) or [], getattr(st, "band", []) or [],
                           rank.get(idx))
    return out


def size_for(total: int, cap_bytes: int, auto: bool, mi=None, cg="read"):
    """(bytes, why): the shelf's size for `total` bytes of members. Raises RuntimeError (a plain message) when an exact
    size does not fit."""
    want = min(int(total), int(cap_bytes))
    fit, why = room(want, mi=mi, cg=cg)
    if auto:
        return fit, f"sized automatically, the most that fits up to {cap_bytes / GIB:.0f} GiB: {why}"
    if fit < want:
        n = int(fit // GIB)
        raise RuntimeError(f"K31_SHELF: the lo2 shelf (SHELF_GB={cap_bytes / GIB:g}: {want / GIB:.1f} GiB) does not fit "
                           f"in host memory now: {why}. SHELF_GB={n} or less fits; SHELF_GB=auto sizes it to the host, "
                           f"SHELF_GB=0 turns it off.")
    return want, f"SHELF_GB={cap_bytes / GIB:g}: {why}"


def fill(layers: dict, layout: dict, store: str, rank_path: str = None, selfcheck: bool = False, mi=None,
         cg="read") -> dict:
    """The start: members, size, reads and pins. layers: idx -> LayerState (bank, hbm, band, idx). Returns
    {layer: Layer} (also kept in LAYERS) and logs one line."""
    import torch
    from . import storeio
    t0 = time.time()
    RL = int(layout.get("lo2_record_bytes", layout["record_bytes"]))
    order = layer_order(LAYERS_SPEC, set(layers))
    have = [i for i in order if os.path.exists(os.path.join(store, f"L{i:02d}.lo2"))]
    if len(have) < len(order):
        miss = [i for i in order if i not in have]
        _LOG(f"lo2 shelf: no lo2 file for layers {miss[:8]}{'...' if len(miss) > 8 else ''} in {store}: left out")
    rank = _rank_lists(rank_path if rank_path is not None else os.environ.get("K31_RANK", ""))
    mem = plan(layers, rank, have)
    counts = {i: len(v) for i, v in mem.items()}
    total = sum(counts.values()) * RL
    size, why = size_for(total, int(CAP_GB * GIB), AUTO, mi=mi, cg=cg)
    take = cut(have, counts, RL, size)
    nbytes = 0
    for idx, n in take.items():
        lay = Layer(idx, mem[idx][:n], RL, rank_positions(mem[idx]))
        lay.buf, t = host_rows(lay.n, RL)
        path = os.path.join(store, f"L{idx:02d}.lo2")
        storeio.read_records(path, t.numpy(), lay.experts.tolist(), RL, READERS, PIECE)
        if selfcheck and not LAYERS:                 # the first layer: three records again, one plain read each
            fd = os.open(path, os.O_RDONLY)
            try:
                for i in sorted({0, lay.n // 2, lay.n - 1}):
                    buf = os.pread(fd, RL, int(lay.experts[i]) * RL)
                    if len(buf) != RL or not np.array_equal(np.frombuffer(buf, dtype=np.uint8), t[i].numpy()):
                        raise RuntimeError(f"K31_SHELF: layer {idx}'s lo2 record of expert {int(lay.experts[i])} "
                                           f"differs from a plain read")
            finally:
                os.close(fd)
        pin(t, f"layer {idx}'s lo2 shelf")
        lay.cpu, lay.ptr = t, t.data_ptr()
        LAYERS[idx] = lay
        nbytes += lay.nbytes
    full = [i for i, n in take.items() if n == counts[i]]
    part = [i for i, n in take.items() if n < counts[i]]
    dt = time.time() - t0
    _LOG(f"lo2 shelf: {sum(take.values())} records of {RL:,} bytes = {nbytes / GIB:.1f} GiB pinned in {dt:.1f} s "
         f"({nbytes / max(dt, 1e-9) / GB:.1f} GB/s): layers {_spans(full)}"
         + (f", layer {part[0]} in part ({take[part[0]]} of {counts[part[0]]})" if part else "")
         + f" of the {len(have)} shelf layers' {sum(counts.values())} bank-only experts ({total / GIB:.1f} GiB); {why}"
         + (f"; {_avail() / GIB:.1f} GiB available after" if mi is None else ""))
    short = shortfall(nbytes, total, RL, full, part, AUTO, AUTO_GB)
    if short:
        _LOG(short)
    return LAYERS


def shortfall(nbytes: int, total: int, rec: int, full: list, part: list, auto: bool, auto_gb: float) -> str:
    """An automatic shelf that holds less than the full one (the members' bytes up to auto_gb GiB) by a record or more:
    a plain line saying what it holds and what that means; "" otherwise."""
    want = min(int(total), int(auto_gb * GIB))
    if not auto or nbytes + int(rec) > want:
        return ""
    tail = "; long prompts gain less closeness; free host memory for the full shelf, or SHELF_GB=0 turns it off"
    if nbytes <= 0:
        return f"lo2 shelf: none of {auto_gb:g} GiB fits in host memory now{tail}"
    where = (f"layers {_spans(full)}" if full else "no whole layer") + (f", layer {part[0]} in part" if part else "")
    return f"lo2 shelf: {nbytes / GIB:.1f} GiB of {auto_gb:g}: {where}{tail}"


def host_rows(n: int, rec: int):
    """(the mapping, a uint8 [max(n, 1), rec] tensor over it): anonymous memory, page-aligned (torch's pinned allocator
    would round each layer up to a power of two)."""
    import torch
    buf = mmap.mmap(-1, max(n, 1) * rec)
    return buf, torch.frombuffer(buf, dtype=torch.uint8).view(max(n, 1), rec)


def pin(t, what: str) -> None:
    """Register t's memory with CUDA (portable, mapped): the copy engines read it in place."""
    import torch
    if int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel(), 0x3)) != 0:
        raise RuntimeError(f"K31_SHELF: could not pin {what} ({t.numel() / GIB:.1f} GiB)")


def _avail() -> int:
    from . import kvtier
    return int(kvtier.meminfo().get("MemAvailable", 0))


def _spans(xs) -> str:
    """[72, 73, 74, 80] -> '72-74, 80' (in the given order: runs of consecutive layers)."""
    if not xs:
        return "none"
    out, a, b = [], xs[0], xs[0]
    for x in xs[1:]:
        if x == b + 1:
            b = x
            continue
        out.append(f"{a}-{b}" if b > a else f"{a}")
        a = b = x
    out.append(f"{a}-{b}" if b > a else f"{a}")
    return ", ".join(out)


def start(layers: dict, layout: dict, store: str, selfcheck: bool = False) -> None:
    """hook: vLLM's start-up is over (compile_or_warm_up_model): fill the shelf once (K31_SHELF=1)."""
    if not ON or LAYERS or layout is None:
        return
    fill(layers, layout, store, selfcheck=selfcheck)
