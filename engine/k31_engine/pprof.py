"""K31_PROMPT_PROF=1 (runtime flag, flags.py; off by default): where a prompt chunk's time goes, read on the GPU's own
clock without a profiler.

A prompt forward (an eager step of more than 16 rows) marks five points of every MoE layer on the main stream with
timed CUDA events:
  0  the layer's expert step begins (attention, norms, router and latent down-projection are queued before it)
  1  after the residency's in-forward tick (host work; the stream idles through it)
  2  after the plan and the layer's host sync (the staging rounds start here)
  3  after the last round's MegaMoE call
  4  the expert step ends (band result added, cut picks' means added)
and the step's first and last points; under the lockstep (K31_LS) also 5 and 6, around the layer's exchange (within
"dense": the line gives its share and its spread over the layers). At the end of the step the stream is synchronized once (this mode only) and one
line is logged per step:
  rows, the step's time on the stream, and its split: dense (point 4 of one layer to point 0 of the next: the previous
  layer's tail, this layer's attention and dense front), tick (0 -> 1), plan (1 -> 2), rounds (2 -> 3), tail (3 -> 4);
  the layers' rounds and staged records; the host's wall time since the previous prompt step began; the mean time of
  a layer's first, second and later rounds (plan's end or previous round's end to the round's MegaMoE call's end) on
  the stream and on the host (the time the host took to queue the round); the host's clock between the phase points
  (when it queued them: where the host's total is far below the stream's, the host runs ahead and the GPU or the link
  sets the pace; where they agree, the host does); the step's peak of torch's allocator (allocated, reserved) and the
  device's free memory after it.
K31_PROMPT_PROF_TIERS=1 (runtime, with the timer): the step's picks by the tier that serves them (resident row, bank
record, RTX band, nobody = the expert's mean), as counts and as routing weight: what a prompt's first chunk gets
against its later ones. Adds about twenty small kernels per layer, so the phase times are a little longer with it.
Every K31_PROMPT_PROF_SUM steps (default 0 = never) a summary by layer class is logged too: layers whose expert step
ran a residency sub-tick ("sub") or not ("off"), each split into DSA and KDA layers, with their exchanges' spans and
their first rounds' wait for copies.
The rounds in more detail (the copy-engine lane's rounds, celane.rounds_pool): on the expand's stream a mark where it
starts on the round (after the previous round's MegaMoE call), one after its waits for the round's copies, one after
the expand; on the forward's stream one before the round's MegaMoE call. The line gives, per round position, the wait
for copies, the expand, the gap to the call and the call's own time. The residency's sub-ticks (det_prompt_sub): the
promotions landed in the forward (the most at one sub-tick, those put off by K31_RES_PROMPT_SUB_LAND, the reads
started), and the time of their work on the residency's stream (merges; then the map writes).
The marks cost one event record each (about 460 per forward); the synchronize at the end of a step is the mode's only
change to the forward's timing (a prompt step ends with nothing queued behind it, so it moves no work).
"""
import sys
import time

import torch

from . import flags

_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"on": False, "marks": [], "rows": 0, "t0": None, "prev_t0": None, "rounds": 0, "records": 0, "steps": 0,
            "first": None, "sum": {}}
NAMES = ("tick", "plan", "rounds", "tail")


def on() -> bool:
    return _S["on"]


def step_begin(rows: int) -> None:
    """Called before a step's forward: arms the marks for a prompt step when the flag is on."""
    want = rows > 16 and flags.on("K31_PROMPT_PROF")
    _S["on"] = want
    if not want:
        _S["prev_t0"] = None
        return
    _S["marks"] = []
    _S["rmarks"] = []
    _S["xmarks"] = []                                    # (layer, round, k, event): the expand's stream, k = 0 1 2
    _S["cmarks"] = []                                    # (layer, round, event): before the round's MegaMoE call
    _S["subs"] = []                                      # the residency's sub-ticks (sub())
    _S["tier"] = None
    _S["tier_l"] = []
    _S["rows"] = rows
    _S["rounds"] = _S["records"] = 0
    _S["t0"] = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats()             # the step's own peak (torch's allocator)
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(torch.cuda.current_stream())
        _S["first"] = ev
    except Exception as ex:                              # noqa: BLE001  (a timer must never stop a step)
        _S["on"] = False
        _LOG(f"prompt prof: off for this step ({type(ex).__name__}: {ex})")


def mark(layer: int, point: int) -> None:
    try:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(torch.cuda.current_stream())
        _S["marks"].append((layer, point, ev, time.perf_counter()))
    except Exception:                                    # noqa: BLE001
        _S["on"] = False


def round_mark(layer: int, r: int) -> None:
    """After round r's MegaMoE call of a layer is queued: the round's end on the stream."""
    try:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(torch.cuda.current_stream())
        _S["rmarks"].append((layer, r, ev, time.perf_counter()))
    except Exception:                                    # noqa: BLE001
        _S["on"] = False


def _timed(stream=None):
    ev = torch.cuda.Event(enable_timing=True)
    ev.record(stream if stream is not None else torch.cuda.current_stream())
    return ev


def xmark(layer: int, r: int, k: int) -> None:
    """On the expand's stream: round r of a layer reaches its expand (k = 0), its copies are in (1), its expand is done
    (2)."""
    try:
        _S["xmarks"].append((layer, r, k, _timed()))
    except Exception:                                    # noqa: BLE001
        _S["on"] = False


def cmark(layer: int, r: int) -> None:
    """On the forward's stream, right before round r's MegaMoE call is queued."""
    try:
        _S["cmarks"].append((layer, r, _timed()))
    except Exception:                                    # noqa: BLE001
        _S["on"] = False


def stamp(stream):
    """A timed event on `stream` (the residency's sub-ticks), or None."""
    try:
        return _timed(stream)
    except Exception:                                    # noqa: BLE001
        _S["on"] = False
        return None


def sub(layer: int, landed: int, capped: int, g0, g1, g2, started: int) -> None:
    """A residency sub-tick of this forward (residency.det_prompt_sub): promotions landed, put off by
    K31_RES_PROMPT_SUB_LAND, reads started; its stream's marks: released (g0), merges queued (g1), all of it queued (g2)."""
    _S.setdefault("subs", []).append((layer, landed, capped, g0, g1, g2, started))


def count(rounds: int, records: int) -> None:
    _S["rounds"] += rounds
    _S["records"] += records


def tiers_on() -> bool:
    """K31_PROMPT_PROF_TIERS=1 (with the timer): the step's picks by the tier that serves them; 2: per layer as well
    (tiers_dump: one record a step in DUMP_DIR/pt-tiers-ROLE.bin)."""
    return _S["on"] and flags.num("K31_PROMPT_PROF_TIERS", 0) >= 1


def tiers(topk_weights, nat, place, is_band, cut, layer: int = -1) -> None:
    """A layer's picks by tier, as counts and as routing weight: resident row, bank record, RTX band, nobody (the
    expert's mean). Summed on the GPU; read once at the step's end."""
    try:
        w = topk_weights.float()
        ms = (nat >= 0, place >= 0, is_band, cut)
        v = torch.stack([m.sum().float() for m in ms] + [(w * m).sum() for m in ms])
        _S["tier"] = v if _S.get("tier") is None else _S["tier"] + v
        if layer >= 0 and flags.num("K31_PROMPT_PROF_TIERS", 0) >= 2:
            _S.setdefault("tier_l", []).append((int(layer), v))
    except Exception:                                    # noqa: BLE001
        _S["tier"] = None
        _S["tier_l"] = []


def tiers_dump(rows: int) -> None:
    """K31_PROMPT_PROF_TIERS=2: the step's per-layer tiers appended to DUMP_DIR/pt-tiers-ROLE.bin (K31_LS_DUMP_DIR, /kl;
    ROLE: the lockstep's A / B, or "one"): a header <dqq (time, rows, layers), then per layer float64 [layer, the counts
    resident / bank / band / cut, the routing weights in the same order]."""
    tl = _S.get("tier_l") or []
    _S["tier_l"] = []
    if not tl:
        return
    try:
        import os
        import struct
        vals = torch.stack([v for _, v in tl]).double().cpu()
        lay = torch.tensor([float(L) for L, _ in tl], dtype=torch.float64).unsqueeze(1)
        arr = torch.cat([lay, vals], dim=1).numpy()
        d = os.environ.get("K31_LS_DUMP_DIR", "/kl")
        role = os.environ.get("K31_LS", "") or "one"
        path = os.path.join(d if os.path.isdir(d) else "/tmp", f"pt-tiers-{role}.bin")
        with open(path, "ab") as f:
            f.write(struct.pack("<dqq", time.time(), int(rows), arr.shape[0]))
            f.write(arr.astype("float64").tobytes())
    except Exception as ex:                              # noqa: BLE001  (a timer must never stop a step)
        _LOG(f"prompt prof: the per-layer tiers were not written ({type(ex).__name__}: {ex})")


def _memory() -> str:
    """The step's memory: torch's peak allocated and reserved, and what the device has free now, in MiB."""
    try:
        free, total = torch.cuda.mem_get_info()
        m = 2 ** 20
        return (f"; memory MiB: torch peak allocated {torch.cuda.max_memory_allocated() / m:.0f}, peak reserved "
                f"{torch.cuda.max_memory_reserved() / m:.0f}, device free now {free / m:.0f} of {total / m:.0f}")
    except Exception:                                    # noqa: BLE001
        return ""


def _ms(a, b):
    """Milliseconds from event a to event b (both recorded and complete), or None."""
    if a is None or b is None:
        return None
    try:
        return a.elapsed_time(b)
    except Exception:                                    # noqa: BLE001  (an event that was never recorded)
        return None


def _round_marks():
    """{(layer, round): {"x0", "x1", "x2", "c", "e"}}: the expand's stream's marks, the call's start, the round's end."""
    out = {}
    for layer, r, k, ev in _S.get("xmarks") or ():
        out.setdefault((layer, r), {})[f"x{k}"] = ev
    for layer, r, ev in _S.get("cmarks") or ():
        out.setdefault((layer, r), {})["c"] = ev
    for layer, r, ev, _th in _S.get("rmarks") or ():
        out.setdefault((layer, r), {})["e"] = ev
    return out


def _first_waits() -> dict:
    """{layer: ms its first round's expand waited for its copies}."""
    out = {}
    for (layer, r), m in _round_marks().items():
        if r == 0:
            v = _ms(m.get("x0"), m.get("x1"))
            if v is not None:
                out[layer] = v
    return out


def _rounds_detail() -> str:
    """Per round position (first, second, later), mean ms: the expand's wait for its copies, the expand, the gap from
    the expand's end to the call's start, the call; '' without the marks."""
    sums = [[0.0, 0.0, 0.0, 0.0, 0] for _ in range(3)]
    for (layer, r), m in _round_marks().items():
        w, x = _ms(m.get("x0"), m.get("x1")), _ms(m.get("x1"), m.get("x2"))
        g, c = _ms(m.get("x2"), m.get("c")), _ms(m.get("c"), m.get("e"))
        if None in (w, x, g, c):
            continue
        a = sums[min(r, 2)]
        a[0] += w
        a[1] += x
        a[2] += g
        a[3] += c
        a[4] += 1
    if not any(a[4] for a in sums):
        return ""
    parts = []
    for name, a in zip(("first", "second", "later"), sums):
        n = a[4]
        parts.append(f"{name} {a[0] / n:.3f} / {a[1] / n:.3f} / {a[2] / n:.3f} / {a[3] / n:.3f}" if n else f"{name} -")
    return "; rounds' ms (wait for copies / expand / to the call / the call): " + ", ".join(parts)


def _subs_text(subs) -> str:
    """The forward's residency sub-ticks: promotions landed (the most at one), put off by K31_RES_PROMPT_SUB_LAND, reads
    started, and their work's ms on the residency's stream (merges, then the map writes); '' without any."""
    if not subs:
        return ""
    last = subs[-1][5]
    if last is not None:
        try:
            last.synchronize()                           # (the last sub-tick's work may still run beside the stream)
        except Exception:                                # noqa: BLE001
            pass
    landed = [x[1] for x in subs]
    mg = [v for v in (_ms(x[3], x[4]) for x in subs) if v is not None]
    wr = [v for v in (_ms(x[4], x[5]) for x in subs) if v is not None]
    return (f"; residency sub-ticks {len(subs)}: landed {sum(landed)} promotions (most {max(landed)} at one, "
            f"{sum(1 for v in landed if v > 0)} sub-ticks with any), put off by the cap {sum(x[2] for x in subs)}, reads "
            f"started {sum(x[6] for x in subs)}; on the residency's stream: merges {sum(mg):.1f} ms, then the map "
            f"writes {sum(wr):.1f} ms")


def step_end() -> None:
    """After the step's forward: wait for the stream, read the marks, log the step's line. Never raises."""
    if not _S["on"]:
        return
    _S["on"] = False
    try:
        _step_end()
    except Exception as ex:                              # noqa: BLE001  (a timer must never stop a step)
        _LOG(f"prompt prof: this step's line is lost ({type(ex).__name__}: {ex})")


def _step_end() -> None:
    marks = _S["marks"]
    if not marks:
        return
    last = torch.cuda.Event(enable_timing=True)
    s = torch.cuda.current_stream()
    last.record(s)
    last.synchronize()
    t_host = time.perf_counter()
    by, byh = {}, {}
    for layer, point, ev, th in marks:
        by.setdefault(layer, {})[point] = ev
        byh.setdefault(layer, {})[point] = th
    layers = sorted(by)
    tot = dict.fromkeys(("dense",) + NAMES, 0.0)
    hst = dict.fromkeys(("dense",) + NAMES, 0.0)         # the host's clock between the same points (when it QUEUED
    per = []                                             # them): far below the stream's = the host runs ahead
    xch = []                                             # the lockstep's exchanges (points 5 -> 6)
    xch_l = {}                                           # ... by layer
    prev_end, prev_h = _S["first"], _S["t0"]
    for L in layers:
        p, h = by[L], byh[L]
        if len(p) < 5:
            continue
        d = prev_end.elapsed_time(p[0])
        seg = [p[i].elapsed_time(p[i + 1]) for i in range(4)]
        tot["dense"] += d
        hst["dense"] += 1e3 * (h[0] - prev_h)
        for i, (n, v) in enumerate(zip(NAMES, seg)):
            tot[n] += v
            hst[n] += 1e3 * (h[i + 1] - h[i])
        per.append((L, d, seg))
        prev_end, prev_h = p[4], h[4]
        if 5 in p and 6 in p:
            xch.append(p[5].elapsed_time(p[6]))
            xch_l[L] = xch[-1]
    # rounds by position in their layer: from the plan's end (point 2) or the previous round's end to the round's end
    rsum, rcnt, hsum = [0.0, 0.0, 0.0], [0, 0, 0], [0.0, 0.0, 0.0]
    prev_r = {}
    for layer, r, ev, th in _S.get("rmarks", ()):
        start = (by.get(layer, {}).get(2), byh.get(layer, {}).get(2)) if r == 0 else prev_r.get(layer)
        prev_r[layer] = (ev, th)
        if start is None or start[0] is None:
            continue
        k = min(r, 2)
        rsum[k] += start[0].elapsed_time(ev)
        hsum[k] += 1e3 * (th - start[1])
        rcnt[k] += 1
    f2 = lambda a, k: f"{a[k] / rcnt[k]:.2f}" if rcnt[k] else "-"      # noqa: E731
    rtxt = ""
    if sum(rcnt):
        rtxt = (f"; ms per round on the stream: first {f2(rsum, 0)}, second {f2(rsum, 1)}, later {f2(rsum, 2)}; "
                f"on the host: first {f2(hsum, 0)}, second {f2(hsum, 1)}, later {f2(hsum, 2)}")
    rtxt += _rounds_detail()
    subs = _S.get("subs") or []
    sub_layers = {x[0] for x in subs}
    rtxt += _subs_text(subs)
    rtxt += (f"; host ms between the same points: dense {hst['dense']:.1f} + tick {hst['tick']:.1f} + plan "
             f"{hst['plan']:.1f} + rounds {hst['rounds']:.1f} + tail {hst['tail']:.1f}")
    if xch:
        xs = sorted(xch)
        rtxt += (f"; the exchanges with the other station {sum(xs):.1f} ms of dense (a layer p50 {xs[len(xs) // 2]:.2f}, "
                 f"p90 {xs[int(0.9 * len(xs))]:.2f}, most {xs[-1]:.2f})")
        if sub_layers:                                   # (by whether the layer's expert step ran a sub-tick)
            for name, sel in (("sub-tick layers", True), ("the others", False)):
                v = sorted(x for L, x in xch_l.items() if (L in sub_layers) == sel)
                if v:
                    rtxt += (f", {name} {sum(v):.1f} (p50 {v[len(v) // 2]:.2f}, p90 {v[int(0.9 * len(v))]:.2f})")
    if _S.get("tier") is not None:                       # the picks by tier: counts, then routing weight
        t = _S["tier"].tolist()
        c, m = max(sum(t[:4]), 1.0), max(sum(t[4:]), 1e-9)
        rtxt += ("; picks by tier: resident {:.1f}%, bank {:.1f}%, band {:.1f}%, cut {:.1f}% of {:.0f}; by routing "
                 "weight: resident {:.1f}%, bank {:.1f}%, band {:.1f}%, cut {:.1f}%").format(
                     *(100 * x / c for x in t[:4]), c, *(100 * x / m for x in t[4:]))
        _S["tier"] = None
    tiers_dump(_S.get("rows", 0) or 0)
    total = _S["first"].elapsed_time(last)
    closing = prev_end.elapsed_time(last)
    wall = None if _S["prev_t0"] is None else 1e3 * (_S["t0"] - _S["prev_t0"])
    _S["prev_t0"] = _S["t0"]
    _S["steps"] += 1
    _LOG(f"prompt prof: {_S['rows']} rows, {total:.1f} ms on the stream = dense {tot['dense']:.1f} + tick "
         f"{tot['tick']:.1f} + plan {tot['plan']:.1f} + rounds {tot['rounds']:.1f} + tail {tot['tail']:.1f} + after "
         f"the last layer {closing:.1f}; {len(per)} layers, {_S['rounds']} rounds, {_S['records']} records; host: "
         f"forward returned after {1e3 * (t_host - _S['t0']):.1f} ms"
         + (f", {wall:.1f} ms since the previous prompt step began" if wall is not None else "") + rtxt + _memory())
    every = flags.num("K31_PROMPT_PROF_SUM", 0)
    if every > 0:
        acc = _S["sum"]
        cw = _first_waits()
        for L, d, seg in per:
            kind = ("sub" if L in sub_layers else "off") + ("-dsa" if L % 4 == 3 else "-kda")
            a = acc.setdefault(kind, [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0])
            a[0] += 1
            a[1] += d
            for i, v in enumerate(seg):
                a[2 + i] += v
            if L in xch_l:
                a[6] += xch_l[L]
                a[7] += 1
            if L in cw:
                a[8] += cw[L]
                a[9] += 1
        if _S["steps"] % every == 0:
            for kind, a in sorted(acc.items()):
                n = max(1, a[0])
                _LOG(f"prompt prof, {kind} layers over {every} steps ({a[0]} layer steps), ms each: dense "
                     f"{a[1] / n:.2f}, tick {a[2] / n:.2f}, plan {a[3] / n:.2f}, rounds {a[4] / n:.2f}, tail "
                     f"{a[5] / n:.2f}; exchange {a[6] / max(1, a[7]):.2f} (of dense), first round's wait for copies "
                     f"{a[8] / max(1, a[9]):.3f}")
            acc.clear()
