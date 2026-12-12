"""Window G2's results beside the registered predictions (round 3, block G2): what A received against B's references
(bit for bit), A's round trips (post -> answer seen, A's clock) and B's part (request seen -> answer sent, B's GPU
timer), by kind of request.

  python3 -I g2cmp.py --plan DIR --a DIR --b DIR
A here is the CPU with host memory (g2drv): window G1 measured a GPU end at +4.68 us per round trip over a host-memory
end (B in host memory 6.86 us one way at 36 KB against 9.20 kernel to kernel), so a GPU on A would read about that
much later; the summary shows both."""
import argparse
import json
import os

import numpy as np

GPU_END = 4.68          # us per round trip: a GPU end instead of a host-memory end (G1 against G1X, 36 KB)
G21 = {4: (51, 43, 59), 10: (64, 56, 72), 13: (70, 62, 78), 20: (85, 76, 94)}


def ordered(u16):
    """bf16 bit patterns -> integers in the order of their values (ULP distances)."""
    v = u16.astype(np.int32)
    return np.where(v & 0x8000, 0x8000 - (v & 0x7FFF) - 1, v + 0x8000)


def verdict(x, lo, hi):
    return "inside" if lo <= x <= hi else ("MISSED (below)" if x < lo else "MISSED (above)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args()
    plan = json.load(open(os.path.join(a.plan, "plan.json")))
    T = plan["layout"]["T"]
    seq, reqs = plan["seq"], plan["requests"]
    n = len(seq)
    tm = np.fromfile(os.path.join(a.a, "times.bin"), dtype=np.int64).reshape(-1, 3)[:n]
    pb, sb = T * 3584 * 2, T * 7168 * 2
    ans_p = np.memmap(os.path.join(a.a, "peer.bin"), dtype=np.uint16, mode="r").reshape(n, T, 3584)
    ans_s = np.memmap(os.path.join(a.a, "shared.bin"), dtype=np.uint16, mode="r").reshape(n, T, 7168)
    ref_p = np.memmap(os.path.join(a.b, "refs_peer.bin"), dtype=np.uint16, mode="r").reshape(-1, T, 3584)
    ref_s = np.memmap(os.path.join(a.b, "refs_shared.bin"), dtype=np.uint16, mode="r").reshape(-1, T, 7168)
    st = np.load(os.path.join(a.b, "stamps.npy"))[:n].astype(np.int64)
    svc = json.load(open(os.path.join(a.b, "svc.json")))
    out = []
    p = out.append
    answered = tm[:, 0] > 0
    p(f"G2: {n} sends ({int(answered.sum())} answered); B: {svc.get('status')}; proxy posts {svc.get('proxy_posts')}; "
      f"start-up {svc.get('start_s')} s (shared {svc.get('shared_s')} s, banks {svc.get('banks_s')} s / "
      f"{svc.get('banks_gib_read')} GiB, warm-up {svc.get('warm_s')} s, {svc.get('graphs')} graphs "
      f"{svc.get('graphs_s')} s); GPU free after {svc.get('gpu_free_gib')} of {svc.get('gpu_total_gib')} GiB")
    rows_bad_p = rows_bad_s = rows_p = rows_s = 0
    ulp_max = 0
    bad_kinds = {}
    for k in range(n):
        if not answered[k]:
            continue
        r = seq[k]
        mode = reqs[r]["mode"]
        if mode & 1:
            eq = (ans_p[k] == ref_p[r]).all(axis=1)
            rows_p += T
            if not eq.all():
                rows_bad_p += int((~eq).sum())
                ulp_max = max(ulp_max, int(np.abs(ordered(ans_p[k]) - ordered(ref_p[r])).max()))
                bad_kinds[reqs[r]["kind"]] = bad_kinds.get(reqs[r]["kind"], 0) + 1
        if mode & 2:
            eq = (ans_s[k] == ref_s[r]).all(axis=1)
            rows_s += T
            if not eq.all():
                rows_bad_s += int((~eq).sum())
                ulp_max = max(ulp_max, int(np.abs(ordered(ans_s[k]) - ordered(ref_s[r])).max()))
                bad_kinds[reqs[r]["kind"]] = bad_kinds.get(reqs[r]["kind"], 0) + 1

    def sel(kind):
        return [k for k in range(n) if answered[k] and reqs[seq[k]]["kind"] == kind]

    def med(v):
        return float(np.median(v)) if len(v) else float("nan")

    def rt(ks, col):
        return np.array([(tm[k, col] - tm[k, 0]) / 1e3 for k in ks if tm[k, col] > 0])

    def bpart(ks, col):
        return np.array([(st[k, col] - st[k, 0]) / 1e3 for k in ks if st[k, col] > 0 and st[k, 0] > 0])

    p("G2.1 peer experts alone, by B's distinct experts (us)   A round trip (CPU end; GPU end +4.7)   predicted     "
      "B's part   predicted (1.8 + 22.6 + 2.12 n)")
    for nd, (pc, lo, hi) in G21.items():
        ks = sel(f"peer-{nd}")
        ra, rb = rt(ks, 1), bpart(ks, 1)
        if not len(ra):
            continue
        g = med(ra) + GPU_END
        p(f"  n = {nd:2d}: {med(ra):6.1f} (p90 {np.percentile(ra, 90):6.1f}) -> {g:6.1f} with a GPU end      {pc} ({lo}-{hi}): "
          f"{verdict(g, lo, hi):15s}  {med(rb):6.1f}     {1.8 + 22.6 + 2.12 * nd:5.1f}")
    ks = sel("shared")
    ra, rb = rt(ks, 2), bpart(ks, 2)
    if len(ra):
        g = med(ra) + GPU_END
        p(f"G2.2 shared chain alone: A round trip {med(ra):.1f} -> {g:.1f} with a GPU end, predicted 63 (57-72): "
          f"{verdict(g, 57, 72)}; B's part {med(rb):.1f}, predicted 42.4 (40-46): {verdict(med(rb), 40, 46)}")
    ser, con = sel("serial-13"), sel("conc-13")
    if ser:
        pa, sa = med(rt(ser, 1)) + GPU_END, med(rt(ser, 2)) + GPU_END
        p(f"G2.3 in a row on B (gate_up, MegaMoE at 13, SiTU + down): peer rows at {pa:.1f} (GPU end), predicted 92 "
          f"(84-102): {verdict(pa, 84, 102)}; shared rows at {sa:.1f}, predicted 114 (105-125): {verdict(sa, 105, 125)}; "
          f"B's parts {med(bpart(ser, 1)):.1f} / {med(bpart(ser, 2)):.1f}")
    if ser and con:
        dp_ = med(rt(con, 1)) - med(rt(ser, 1))
        ds = med(rt(ser, 2)) - med(rt(con, 2))
        p(f"     SiTU + down beside MegaMoE: peer rows {dp_:+.1f} us (predicted +9, 5-14: {verdict(dp_, 5, 14)}), shared "
          f"rows {ds:.1f} us earlier (predicted 20-30: {verdict(ds, 20, 30)})")
    ks = sel("rec")
    if ks:
        nb = np.array([reqs[seq[k]]["n_b"] for k in ks])
        ra = rt(ks, 1)
        p(f"recorded picks ({len(ks)} sends of {len(set(seq[k] for k in ks))} requests): B's distinct experts per call "
          f"{nb.mean():.1f} (median {np.median(nb):.0f}, max {nb.max()}); peer rows {med(ra):.1f} (CPU end), shared "
          f"rows {med(rt(ks, 2)):.1f}")
        for lo, hi in ((0, 5), (6, 10), (11, 15), (16, 30), (31, 99)):
            sel_ = [i for i, v in enumerate(nb) if lo <= v <= hi]
            if sel_:
                p(f"   {lo:2d}-{hi:2d} experts: {len(sel_):4d} calls, peer rows {med(ra[sel_]):6.1f}")
    eng_p = os.path.join(a.plan, "engine_shared.bin")
    if os.path.exists(eng_p):      # recorded steps: B's shared rows against the engine's own (A's kernels)
        es = np.memmap(eng_p, dtype=np.uint16, mode="r").reshape(-1, T, 7168)
        ne = nbad = um = 0
        for k in range(n):
            r = seq[k]
            if answered[k] and reqs[r].get("engine_shared") and reqs[r]["mode"] & 2:
                eq = (ans_s[k] == es[r]).all(axis=1)
                ne += T
                if not eq.all():
                    nbad += int((~eq).sum())
                    um = max(um, int(np.abs(ordered(ans_s[k]) - ordered(es[r])).max()))
        p(f"G2.4 against the engine itself: B's shared rows equal the one-station engine's own on its recorded steps in "
          f"{ne - nbad} of {ne} rows" + (f" (unequal rows differ by up to {um} units in the last place)" if nbad else ""))
        if nbad:
            stop_eng = (nbad, um)
        else:
            stop_eng = None
    else:
        stop_eng = None
    p(f"G2.4 bit-equality with B's own kernels run eagerly on the same inputs: peer rows {rows_p - rows_bad_p} of "
      f"{rows_p} equal, shared rows {rows_s - rows_bad_s} of {rows_s} equal" +
      (f"; unequal in {bad_kinds}, at most {ulp_max} units in the last place" if rows_bad_p + rows_bad_s else ""))
    stop = []
    ks = sel("peer-13")
    if ks and med(rt(ks, 1)) + GPU_END > 95:
        stop.append(f"13 experts back at {med(rt(ks, 1)) + GPU_END:.1f} us (> 95)")
    if rows_bad_p + rows_bad_s and ulp_max > 1:
        stop.append(f"{rows_bad_p + rows_bad_s} rows unequal (up to {ulp_max} ULP)")
    if not answered.all():
        stop.append(f"{int((~answered).sum())} sends unanswered")
    if stop_eng:
        stop.append(f"{stop_eng[0]} shared rows differ from the engine's own (up to {stop_eng[1]} ULP): G3's identical "
                    f"outputs cannot hold")
    p("STOP G2: " + ("; ".join(stop) if stop else "not hit"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
