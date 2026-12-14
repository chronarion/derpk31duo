"""The lockstep's waits per layer and station from the stamp snapshots (K31_LS_STAMPS=1: lockstep.py appends one snapshot
every K31_LS_STAMP_DUMP_S to DUMP_DIR/ls-stamps-ROLE.bin). Standard library only.

Per side, a receive's wait in a snapshot = (first sight of the peer's trailer) - (this station's own ring of the same
slot), on that station's GPU clock: how long the receive polled before the peer's data was there (near zero when the
peer was ahead). Each slot's chunks give one wait: the largest of its chunks'. Snapshots with no exchange since the
previous one are skipped; a slot whose sight precedes its ring (a snapshot taken mid-forward) or waited over 10 s is
dropped. Per layer (a layer's calls pooled): samples, p50 / p90 / max of each side's wait in us and the side whose
median wait is longer; and per side a forward's summed wait (all slots of a snapshot).
   python3 -I lsstamps.py ls-stamps-A.bin ls-stamps-B.bin [ls-stamps-C.bin ...] [CALLS]  (CALLS: K31_LS_CALLS, default 8)"""
import array
import math
import os
import re
import struct
import sys

HDR = struct.Struct("<dqqqq")
HDR2 = struct.Struct("<dqqqqq")                             # ls-stamps2-*.bin: + nch; the sequence in column nch + 1
HDR3 = struct.Struct("<dqqqqqq")                            # ls-stamps3-*.bin: + the counts' columns; counts after


def snapshots(path):
    """[(time, steps, exchanges, slots, cols, ring [slots][cols], sight [slots][cols], nch)] of one station's file
    (v1 ls-stamps-*.bin: nch = cols - 1, no sequence column; v2 ls-stamps2-*.bin: nch in the header)."""
    out = []
    raw = open(path, "rb").read()
    v3 = "stamps3" in path
    v2 = "stamps2" in path
    hdr = HDR3 if v3 else HDR2 if v2 else HDR
    off = 0
    while off + hdr.size <= len(raw):
        ccols = 0
        if v3:
            t, steps, calls, slots, cols, nch, ccols = hdr.unpack_from(raw, off)
        elif v2:
            t, steps, calls, slots, cols, nch = hdr.unpack_from(raw, off)
        else:
            t, steps, calls, slots, cols = hdr.unpack_from(raw, off)
            nch = cols - 1
        off += hdr.size
        n = slots * cols
        if off + 16 * n > len(raw):
            break
        a = array.array("q")
        a.frombytes(raw[off:off + 8 * n])
        b = array.array("q")
        b.frombytes(raw[off + 8 * n:off + 16 * n])
        off += 16 * n
        cn = array.array("q")
        if ccols:
            if off + 8 * slots * ccols > len(raw):
                break
            cn.frombytes(raw[off:off + 8 * slots * ccols])
            off += 8 * slots * ccols
        out.append((t, steps, calls, slots, cols, a, b, nch, ccols, cn))
    return out


WINDOW_NS = 40_000_000                                      # a snapshot's slots of one forward: rung within 40 ms


def waits(snaps, calls_per_layer):
    """{layer: [wait us per sample]} and [total wait us per sample] of one station. Only the slots of a snapshot's
    latest forward count (rung within WINDOW_NS of its latest ring: older slots hold earlier forwards, e.g. the calls
    of a split batch long ago), and a snapshot whose latest ring repeats the previous one's is skipped (graph replays
    do not move the host's exchange count, so it cannot tell new forwards)."""
    per, tot = {}, []
    last_top = None
    for t, steps, calls, slots, cols, ring, sight, nch, ccols, cn in snaps:
        rings = [ring[s * cols + c] for s in range(slots) for c in range(nch)]
        top = max(rings) if rings else 0
        if top <= 0 or top == last_top:
            continue
        last_top = top
        total = 0.0
        for s in range(slots):
            if max(ring[s * cols + c] for c in range(nch)) < top - WINDOW_NS:
                continue
            w = None
            for c in range(nch):
                r, v = ring[s * cols + c], sight[s * cols + c]
                if r <= 0 or v <= 0:
                    continue
                d = v - r
                if d < 0 or d > 10_000_000_000:
                    w = None
                    break
                w = d if w is None else max(w, d)
            if w is None:
                continue
            us = w / 1e3
            per.setdefault(s // calls_per_layer, []).append(us)
            total += us
        tot.append(total)
    return per, tot


def records(snaps, calls_per_layer):
    """v2: {(step, slot): (ring, sight, end)} of one station, the latched forwards only (by their sequence column),
    each slot once. ring = the last chunk's ring, sight = the last chunk's first sight, end = the receive's end."""
    out = {}
    for t, steps, calls, slots, cols, ring, sight, nch, ccols, cn in snaps:
        if cols < nch + 2:
            return {}
        for sl in range(slots):
            seq = sight[sl * cols + nch + 1]
            if seq <= 0 or ring[sl * cols + nch + 1] != seq:
                continue                                  # (no latched record, or ring and sight of different forwards)
            r = max(ring[sl * cols + c] for c in range(nch))
            v = max(sight[sl * cols + c] for c in range(nch))
            e = sight[sl * cols + nch]
            if r > 0 and v >= r and e >= v:
                cnt = None                                    # (v3) the call's counts when they are this forward's
                if ccols and cn[sl * ccols + ccols - 1] == seq:
                    cnt = tuple(cn[sl * ccols + c] for c in range(ccols - 1))
                out.setdefault((seq >> 8, sl), (r, v, e, cnt))
    return out


def paired(ra, rb, calls_per_layer):
    """The latched forwards both stations recorded: per layer j (call 0), each side's own work V (its ring minus its
    previous layer's receive end) and wait (first sight minus its ring), us; then the fit of B's wait minus A's on
    V_A - V_B (the recursion: the station with more own work waits less)."""
    rows = []
    for (step, sl), (r_a, v_a, e_a, c_a) in ra.items():
        if sl % calls_per_layer or (step, sl) not in rb:
            continue
        r_b, v_b, e_b, c_b = rb[(step, sl)]
        prev = (step, sl - calls_per_layer)
        if sl == 0 or prev not in ra or prev not in rb:
            continue
        va, vb = (r_a - ra[prev][2]) / 1e3, (r_b - rb[prev][2]) / 1e3
        rows.append((sl // calls_per_layer, va, vb, (v_a - r_a) / 1e3, (v_b - r_b) / 1e3, c_a, c_b))
    return rows


def fit(xs, ys):
    """(slope, R^2) of ys on xs (least squares)."""
    n = len(xs)
    if n < 3:
        return float("nan"), float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    return (sxy / sxx if sxx else float("nan")), (sxy * sxy / (sxx * syy) if sxx and syy else float("nan"))


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def infer_role(path: str, idx: int) -> str:
    m = re.search(r"ls-stamps[23]?-([A-H])(?:\.|-|$)", os.path.basename(path))
    return m.group(1) if m else chr(ord("A") + idx)


def joined_nway(recs_list, calls_per_layer):
    """Latched forwards recorded on all N stations: [(layer, [V_i...], [wait_i...], [cnt_i...])]."""
    common = set.intersection(*(set(r) for r in recs_list)) if recs_list else set()
    rows = []
    for step, sl in sorted(common):
        if sl % calls_per_layer or sl == 0:
            continue
        prev = (step, sl - calls_per_layer)
        if prev not in common:
            continue
        vs, ws, cs = [], [], []
        for rec in recs_list:
            r_i, v_i, _, c_i = rec[(step, sl)]
            vs.append((r_i - rec[prev][2]) / 1e3)
            ws.append((v_i - r_i) / 1e3)
            cs.append(c_i)
        rows.append((sl // calls_per_layer, vs, ws, cs))
    return rows


def main() -> int:
    args = list(sys.argv[1:])
    if args and args[-1].isdigit():
        calls = int(args.pop())
    else:
        calls = 8
    if len(args) < 2:
        raise SystemExit("usage: lsstamps.py ls-stamps-A.bin ls-stamps-B.bin [ls-stamps-C.bin ...] [CALLS]")
    if len(args) == 2:
        sa, sb = snapshots(args[0]), snapshots(args[1])
        pa, ta = waits(sa, calls)
        pb, tb = waits(sb, calls)
        print(f"snapshots: A {len(sa)} ({len(ta)} with new exchanges), B {len(sb)} ({len(tb)})")
        print(f"a forward's summed wait: A p50 {q(ta, 0.5):.1f} / p90 {q(ta, 0.9):.1f} us, B p50 {q(tb, 0.5):.1f} / p90 "
              f"{q(tb, 0.9):.1f} us")
        print("layer  samples A/B   A wait us p50 / p90 / max      B wait us p50 / p90 / max     who waits more (p50)")
        for j in sorted(set(pa) | set(pb)):
            a, b = pa.get(j, []), pb.get(j, [])
            who = "A" if q(a, 0.5) > q(b, 0.5) else "B" if q(b, 0.5) > q(a, 0.5) else "-"
            print(f"{j:5d}  {len(a):4d}/{len(b):<4d}   {q(a, 0.5):8.1f} / {q(a, 0.9):8.1f} / {max(a, default=float('nan')):8.1f}"
                  f"   {q(b, 0.5):8.1f} / {q(b, 0.9):8.1f} / {max(b, default=float('nan')):8.1f}   {who}")
        if sa and sa[0][4] >= sa[0][7] + 2:                     # v2 / v3: pair the stations' latched forwards by sequence
            rows = paired(records(sa, calls), records(sb, calls), calls)
            if rows:
                dw = [r[4] - r[3] for r in rows]
                slope, r2 = fit([r[1] - r[2] for r in rows], dw)
                print(f"paired layers (both stations, latched forwards): {len(rows)}; B's wait - A's on V_A - V_B: slope "
                      f"{slope:.3f}, R^2 {r2:.3f}")
                wc = [r for r in rows if r[5] is not None and r[6] is not None]
                if wc:                                            # v3: the counts behind V (CNT_COLS: 0 own picks, 6 MM)
                    for col, name in ((6, "MegaMoE distinct rows"), (0, "own picks")):
                        s1, q1 = fit([r[5][col] - r[6][col] for r in wc], [r[4] - r[3] for r in wc])
                        s2, q2 = fit([r[5][col] - r[6][col] for r in wc], [r[1] - r[2] for r in wc])
                        print(f"  on {name} A - B ({len(wc)} pairs): wait_B - wait_A slope {s1:.3f} us per unit, R^2 "
                              f"{q1:.3f}; V_A - V_B slope {s2:.3f} us per unit, R^2 {q2:.3f}")
                per = {}
                for j_, va, vb, wa, wb, ca, cb in rows:
                    per.setdefault(j_, []).append((va, vb, wa, wb, ca, cb))
                print("layer  pairs   V_A p50   V_B p50   wait_A p50   wait_B p50 (us)   own picks A / B   MM rows A / B")
                for j_ in sorted(per):
                    v = per[j_]
                    cc = [x for x in v if x[4] is not None and x[5] is not None]
                    ctext = (f"   {q([x[4][0] for x in cc], 0.5):7.0f} / {q([x[5][0] for x in cc], 0.5):<7.0f}"
                             f"   {q([x[4][6] for x in cc], 0.5):5.0f} / {q([x[5][6] for x in cc], 0.5):<5.0f}") if cc else ""
                    print(f"{j_:5d}  {len(v):5d}  {q([x[0] for x in v], 0.5):8.1f}  {q([x[1] for x in v], 0.5):8.1f}  "
                          f"{q([x[2] for x in v], 0.5):11.1f}  {q([x[3] for x in v], 0.5):11.1f}{ctext}")
            else:
                print("paired layers: none (no latched forward recorded on both stations)")
        return 0

    raw_roles = [infer_role(p, i) for i, p in enumerate(args)]
    roles = raw_roles if len(set(raw_roles)) == len(raw_roles) else [chr(ord("A") + i) for i in range(len(args))]
    snaps_list = [snapshots(p) for p in args]
    wt_list = [waits(s, calls) for s in snaps_list]
    pers = [w[0] for w in wt_list]
    tots = [w[1] for w in wt_list]
    print("snapshots: " + ", ".join(f"{r} {len(s)} ({len(t)} with new exchanges)" for r, s, t in zip(roles, snaps_list, tots)))
    print("a forward's summed wait: " + ", ".join(
        f"{r} p50 {q(t, 0.5):.1f} / p90 {q(t, 0.9):.1f} us" for r, t in zip(roles, tots)))
    print("layer  " + "  ".join(f"{r} n / wait us p50/p90/max     " for r in roles) + "  who waits more (p50)")
    all_layers = sorted(set().union(*(set(p) for p in pers))) if pers else []
    for j in all_layers:
        cells = []
        p50s = []
        for r, pm in zip(roles, pers):
            xs = pm.get(j, [])
            m50 = q(xs, 0.5)
            p50s.append((m50, r))
            cells.append(f"{len(xs):4d} {m50:7.1f}/{q(xs, 0.9):7.1f}/{max(xs, default=float('nan')):7.1f}")
        fin = [(m, r) for m, r in p50s if not math.isnan(m)]
        if fin and max(m for m, _ in fin) > min(m for m, _ in fin):
            who = max(fin, key=lambda x: x[0])[1]
        else:
            who = "-"
        print(f"{j:5d}  " + "  ".join(cells) + f"  {who}")
    if all(s and s[0][4] >= s[0][7] + 2 for s in snaps_list):
        rows_n = joined_nway([records(s, calls) for s in snaps_list], calls)
        if rows_n:
            print(f"joined layers (all {len(roles)} stations, latched forwards): {len(rows_n)}")
            per_n = {}
            for j_, vs, ws, cs in rows_n:
                per_n.setdefault(j_, []).append((vs, ws, cs))
            has_cnt = any(all(c is not None for c in r[3]) for r in rows_n)
            v_hdr = "  ".join(f"V_{r} p50" for r in roles)
            w_hdr = "  ".join(f"wait_{r} p50" for r in roles)
            c_hdr = ("   own picks " + "/".join(roles) + "   MM rows " + "/".join(roles)) if has_cnt else ""
            print(f"layer  joined  {v_hdr}  {w_hdr} (us){c_hdr}")
            for j_ in sorted(per_n):
                grp = per_n[j_]
                v_txt = "  ".join(f"{q([x[0][i] for x in grp], 0.5):7.1f}" for i in range(len(roles)))
                w_txt = "  ".join(f"{q([x[1][i] for x in grp], 0.5):10.1f}" for i in range(len(roles)))
                cc = [x[2] for x in grp if all(c is not None for c in x[2])]
                if cc:
                    own_txt = "/".join(f"{q([c[i][0] for c in cc], 0.5):.0f}" for i in range(len(roles)))
                    mm_txt = "/".join(f"{q([c[i][6] for c in cc], 0.5):.0f}" for i in range(len(roles)))
                    ctext = f"   {own_txt}   {mm_txt}"
                else:
                    ctext = ""
                print(f"{j_:5d}  {len(grp):6d}  {v_txt}  {w_txt}{ctext}")
        else:
            print(f"joined layers: none (no latched forward recorded on all {len(roles)} stations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
