"""K31_LS_LEAN's phase stamps (docs/lean-x2.md) of both stations, paired by the message's sequence: each station's
work between two exchanges by phase, the two stations' correlation per phase, and each phase's share of the variance
of the work difference. Standard library only.

ls-phase-ROLE.bin (lockstep.py _dump_phase): snapshots, each a header <dqq (time, rows, columns) then int64 [rows,
columns]; row = layer index x K31_LS_CALLS + call; columns (GPU global timer, ns): [0] h ready (the early checksum's
start), [1] the band finish's start (MegaMoE has ended), [2] the RTX's answer known, [3] the ring (the partial sent),
[4] k_up_rows' launch, [5] its x and weights ready (max over blocks), [6] the peer's partial seen, [7] (Xs), [8] its end
(max: the stream is updated), [9] its mma loop done (max), [10] its epilogue's start (max), [11] its own station's partial seen and [13] its weights in (max)
when it is launched ahead (K31_LS_UP_AHEAD), [15] the sequence.

Per layer j > 0 and station (call 0 of each layer; latched forwards):
  attention  h ready(j) - the stream updated(j - 1)       (the replicated part: AttnRes, in_proj, the core, o_proj)
  moe        the finish's start(j) - h ready(j)            (router, top-k, mask, planner, stager, prep, MegaMoE)
  rtx        the answer known(j) - the finish's start(j)   (the RTX band's answer, when the finish waited for it)
  send       ring(j) - the answer known(j)                 (the finish's add and its send)
  work       ring(j) - the stream updated(j - 1)           (= attention + moe + rtx + send)
  wait       the peer's partial seen(j) - x and weights ready(j), at least 0
  tail       the stream updated(j) - the peer's partial seen(j)
With the two stations' stamp snapshots v3 (ls-stamps3-ROLE.bin) as well, their stage 0 counts (latched by the same
sequence) are joined to the phase rows and the work difference is fitted on the count differences (own picks, exact
distinct experts, staged distinct, band and mean picks): round 10 section 8's first item.
   python3 -I lsphase.py ls-phase-A.bin ls-phase-B.bin [ls-stamps3-A.bin ls-stamps3-B.bin] [CALLS=8]
   python3 -I lsphase.py ls-phase-A.bin ls-phase-B.bin ls-phase-C.bin [...] [ls-stamps3-A.bin ...] [CALLS=8]"""
import math
import os
import re
import struct
import sys

HDR = struct.Struct("<dqq")


def snapshots(path):
    raw = open(path, "rb").read()
    out, off = [], 0
    while off + HDR.size <= len(raw):
        t, rows, cols = HDR.unpack_from(raw, off)
        off += HDR.size
        n = rows * cols * 8
        if off + n > len(raw):
            break
        out.append((rows, cols, struct.unpack_from(f"<{rows * cols}q", raw, off)))
        off += n
    return out


def records(snaps, calls):
    """{(step, layer index j): row tuple} of the latched forwards, call 0 of each layer, each forward once; a row
    counts when its stamps are in order (a snapshot taken mid-forward can hold the previous forward's later columns)."""
    out = {}
    for rows, cols, v in snaps:
        for r in range(0, rows, calls):
            row = v[r * cols:(r + 1) * cols]
            seq = row[15]
            if seq <= 0 or (seq & 255) != r // calls + 1:
                continue
            c0, c1, c2, c3, c4, c5, c6, c8 = row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[8]
            if not (0 < c0 < c1 <= c2 <= c3 and 0 < c4 <= c5 and c6 > 0 and c8 >= c6 and c8 - c0 < 40_000_000):
                continue
            out.setdefault((seq >> 8, r // calls), tuple(row))
    return out


def phases(rec):
    """{(step, j): {phase: us}} for layers whose previous layer is recorded in the same forward."""
    ph = {}
    for (step, j), row in rec.items():
        prev = rec.get((step, j - 1))
        if j == 0 or prev is None:
            continue
        up_prev = prev[8]
        d = {"attention": row[0] - up_prev, "moe": row[1] - row[0], "rtx": row[2] - row[1], "send": row[3] - row[2],
             "work": row[3] - up_prev, "wait": max(0, row[6] - row[5]), "tail": row[8] - row[6]}
        if d["attention"] <= 0:
            continue
        ph[(step, j)] = {k: v / 1e3 for k, v in d.items()}
    return ph


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / max(1, len(x) - 1)) if len(x) > 1 else float("nan")


def corr(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


NAMES = ("own", "exact", "staged", "band", "mean", "cut", "mm")


def counts(path, calls):
    """{(step, j): counts tuple} of a station's v3 stamp snapshots (call 0 of each layer, latched by the sequence)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lsstamps
    out = {}
    for t, steps, ncalls, slots, cols, ring, sight, nch, ccols, cn in lsstamps.snapshots(path):
        if not ccols:
            continue
        for r in range(0, slots, calls):
            seq = cn[r * ccols + ccols - 1]
            if seq > 0 and (seq & 255) == r // calls + 1:
                out.setdefault((seq >> 8, r // calls), tuple(cn[r * ccols:r * ccols + ccols - 1]))
    return out


def solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def ols(X, y):
    n, k = len(X), len(X[0]) + 1
    Z = [[1.0] + list(r) for r in X]
    A = [[sum(Z[i][a] * Z[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    beta = solve(A, [sum(Z[i][a] * y[i] for i in range(n)) for a in range(k)])
    if beta is None:
        return None, float("nan")
    my = mean(y)
    ssr = sum((y[i] - sum(beta[a] * Z[i][a] for a in range(k))) ** 2 for i in range(n))
    sst = sum((v - my) ** 2 for v in y)
    return beta, 1 - ssr / sst if sst > 0 else float("nan")


def infer_role(path: str, idx: int) -> str:
    m = re.search(r"ls-phase-([A-H])(?:\.|-|$)", os.path.basename(path))
    return m.group(1) if m else chr(ord("A") + idx)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.isdigit()]
    calls = int(next((a for a in sys.argv[1:] if a.isdigit()), "8"))
    if len(args) < 2:
        raise SystemExit("usage: lsphase.py ls-phase-A.bin ls-phase-B.bin [ls-phase-C.bin ...] [ls-stamps3-*.bin ...] [CALLS=8]")
    phase_args = [a for a in args if "stamps" not in os.path.basename(a)]
    stamp_args = [a for a in args if "stamps" in os.path.basename(a)]
    # Preserve 2-file and 4-file (2 phase + 2 stamps3) legacy output byte-identically
    if len(args) == 2 or (len(args) == 4 and len(phase_args) == 2 and len(stamp_args) == 2):
        pa, pb = phases(records(snapshots(args[0]), calls)), phases(records(snapshots(args[1]), calls))
        keys = sorted(set(pa) & set(pb))
        print(f"phase stamps: A {len(pa)} layer rows, B {len(pb)}, paired {len(keys)} "
              f"({len(set(k[0] for k in keys))} forwards)")
        if not keys:
            return 0
        dw = [pa[k]["work"] - pb[k]["work"] for k in keys]
        vd = sd(dw) ** 2
        print(f"work difference A - B: mean {mean(dw):+.2f} us, sd {sd(dw):.2f}")
        print("phase       A mean / sd     B mean / sd    corr(A, B)   share of var(work A - B)")
        for name in ("attention", "moe", "rtx", "send", "work", "wait", "tail"):
            a = [pa[k][name] for k in keys]
            b = [pb[k][name] for k in keys]
            dd = [x - y for x, y in zip(a, b)]
            cov = sum((x - mean(dd)) * (y - mean(dw)) for x, y in zip(dd, dw)) / max(1, len(dd) - 1)
            share = cov / vd if vd > 0 else float("nan")
            print(f"{name:10s} {mean(a):7.2f} / {sd(a):6.2f}  {mean(b):7.2f} / {sd(b):6.2f}   {corr(a, b):7.3f}      "
                  f"{share if name not in ('work', 'wait', 'tail') else float('nan'):6.3f}")
        for side, path in (("A", args[0]), ("B", args[1])):   # k_up_rows against this station's ring, p50 / mean
            rr = list(records(snapshots(path), calls).values())
            ahead = any(r[11] > 0 for r in rr)

            def pm(f):
                v = sorted(f(r) / 1e3 for r in rr if not ahead or (r[11] > 0 and r[13] > 0))
                return f"{v[len(v) // 2]:+.1f} / {mean(v):+.1f}" if v else "-"
            print(f"k_up_rows after the ring, {side}, p50 / mean us: launch {pm(lambda r: r[4] - r[3])}, x and weights ready "
                  f"{pm(lambda r: r[5] - r[3])}, the peer's partial seen {pm(lambda r: r[6] - r[3])}, end "
                  f"{pm(lambda r: r[8] - r[3])}"
                  + (f"; launched ahead: weights in {pm(lambda r: r[13] - r[3])}, own partial seen {pm(lambda r: r[11] - r[3])}"
                     if ahead else ""))
        fw = {}
        for k in keys:
            fw.setdefault(k[0], []).append(k)
        full = [v for v in fw.values() if len(v) == max(len(x) for x in fw.values())]
        if full:
            for side, p in (("A", pa), ("B", pb)):
                w = [sum(p[k]["wait"] for k in v) / 1e3 for v in full]
                t = [sum(p[k]["tail"] for k in v) / 1e3 for v in full]
                print(f"per forward ({len(full)} with {len(full[0])} layers), {side}: waits {mean(w):.3f} ms, tails "
                      f"{mean(t):.3f} ms")
        if len(args) >= 4:                                  # the stage 0 counts behind the work difference
            ca, cb = counts(args[2], calls), counts(args[3], calls)
            kk = [k for k in keys if k in ca and k in cb]
            print(f"counts joined: {len(kk)} of {len(keys)} paired rows")
            if len(kk) > 20:
                for c in range(len(NAMES)):
                    xa, xb = [ca[k][c] for k in kk], [cb[k][c] for k in kk]
                    print(f"  {NAMES[c]:7s} A mean {mean(xa):6.2f}  B mean {mean(xb):6.2f}  sd(A - B) {sd([a - b for a, b in zip(xa, xb)]):6.2f}")
                use = [c for c in (0, 1, 2, 3, 4) if sd([ca[k][c] - cb[k][c] for k in kk]) > 0]
                X = [[ca[k][c] - cb[k][c] for c in use] for k in kk]
                y = [pa[k]["work"] - pb[k]["work"] for k in kk]
                beta, r2 = ols(X, y)
                if beta:
                    print("  work A - B on the count differences: " + ", ".join(f"{NAMES[c]} {b:+.2f}" for c, b in
                                                                              zip(use, beta[1:]))
                          + f" us per unit; R^2 {r2:.3f} ({len(kk)} rows)")
                for name in ("moe", "attention"):           # which phase the counts move
                    yy = [pa[k][name] - pb[k][name] for k in kk]
                    beta, r2 = ols(X, yy)
                    if beta:
                        print(f"  {name} A - B on the count differences: R^2 {r2:.3f}")
        return 0

    if len(phase_args) < 3:
        raise SystemExit("usage: lsphase.py ls-phase-A.bin ls-phase-B.bin [ls-phase-C.bin ...] [ls-stamps3-*.bin ...] [CALLS=8]")
    raw_roles = [infer_role(p, i) for i, p in enumerate(phase_args)]
    roles = raw_roles if len(set(raw_roles)) == len(raw_roles) else [chr(ord("A") + i) for i in range(len(phase_args))]
    rec_list = [records(snapshots(p), calls) for p in phase_args]
    ph_list = [phases(rec) for rec in rec_list]
    keys = sorted(set.intersection(*(set(p) for p in ph_list)))
    print("phase stamps: " + ", ".join(f"{r} {len(p)} layer rows" for r, p in zip(roles, ph_list))
          + f", joined {len(keys)} ({len(set(k[0] for k in keys))} forwards)")
    if not keys:
        return 0
    spread_w = [max(p[k]["work"] for p in ph_list) - min(p[k]["work"] for p in ph_list) for k in keys]
    print(f"work spread (max - min across {len(roles)} stations): mean {mean(spread_w):.2f} us, sd {sd(spread_w):.2f}")
    print("phase      " + "  ".join(f"{r:>6s} mean / sd  " for r in roles) + "  spread(max-min) mean / sd")
    for name in ("attention", "moe", "rtx", "send", "work", "wait", "tail"):
        cols_txt = []
        for p in ph_list:
            vals = [p[k][name] for k in keys]
            cols_txt.append(f"{mean(vals):7.2f} / {sd(vals):6.2f}")
        sp = [max(p[k][name] for p in ph_list) - min(p[k][name] for p in ph_list) for k in keys]
        print(f"{name:10s} " + "  ".join(cols_txt) + f"  {mean(sp):7.2f} / {sd(sp):6.2f}")
    for side, rec in zip(roles, rec_list):
        rr = list(rec.values())
        ahead = any(r[11] > 0 for r in rr)

        def pm_n(f, rows_r=rr, is_ahead=ahead):
            v = sorted(f(r) / 1e3 for r in rows_r if not is_ahead or (r[11] > 0 and r[13] > 0))
            return f"{v[len(v) // 2]:+.1f} / {mean(v):+.1f}" if v else "-"
        print(f"k_up_rows after the ring, {side}, p50 / mean us: launch {pm_n(lambda r: r[4] - r[3])}, x and weights ready "
              f"{pm_n(lambda r: r[5] - r[3])}, the peers' partials seen {pm_n(lambda r: r[6] - r[3])}, end "
              f"{pm_n(lambda r: r[8] - r[3])}"
              + (f"; launched ahead: weights in {pm_n(lambda r: r[13] - r[3])}, own partial seen {pm_n(lambda r: r[11] - r[3])}"
                 if ahead else ""))
    fw = {}
    for k in keys:
        fw.setdefault(k[0], []).append(k)
    full = [v for v in fw.values() if len(v) == max(len(x) for x in fw.values())]
    if full:
        for side, p in zip(roles, ph_list):
            w = [sum(p[k]["wait"] for k in v) / 1e3 for v in full]
            t = [sum(p[k]["tail"] for k in v) / 1e3 for v in full]
            print(f"per forward ({len(full)} with {len(full[0])} layers), {side}: waits {mean(w):.3f} ms, tails "
                  f"{mean(t):.3f} ms")
    if len(stamp_args) == len(phase_args):
        cs = [counts(p, calls) for p in stamp_args]
        kk = [k for k in keys if all(k in c for c in cs)]
        print(f"counts joined: {len(kk)} of {len(keys)} joined rows")
        if kk:
            for c in range(len(NAMES)):
                per_m = "  ".join(f"{r} mean {mean([cm[k][c] for k in kk]):6.2f}" for r, cm in zip(roles, cs))
                sp_c = [max(cm[k][c] for cm in cs) - min(cm[k][c] for cm in cs) for k in kk]
                print(f"  {NAMES[c]:7s} {per_m}  spread mean {mean(sp_c):6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
