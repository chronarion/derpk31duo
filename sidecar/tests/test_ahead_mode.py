"""K31_BAND_AHEAD_MODE (round 24 item 4(a)) on the RTX: recorded band calls replayed at C1's pace through the service
kernel with today's read-ahead (mode 0) and the scored ones (1, 2), in the order 0 1 2 0 1 2 (ROUNDS = 2).

The trace: tools/ahead/ahead_count.py --dump (one sequence's band calls of station B at a few consecutive layers, 5
rows a step, the routing weights of each call's experts in each row; the static band of hbm-map-duo + band-map-k2).
The records those calls use are loaded from the station's record store (/hi2/L<layer>.hi2, by expert), one slot each.
Per call: rows of random MXFP8 inputs (the same in every arm), its own hint 8 us ahead (K31_BAND_HINT's), one call
every PERIOD us, the call's layer = its place in its step. K31_BAND_AHEAD=12 in every arm; mode 2's table starts empty.
Checks:
  1. bits: every arm's result rows equal the first arm's, bit for bit (a hint cannot change a result)
  2. the service's counters of the read-ahead (the experts of calls that had a list; of them, those on it) equal a
     replay of the kernel's rules on this host (mode 0: rtxband_svc.cu's loop; 1 and 2: band_ahead.h's rules through
     test_ahead_mode_cpu.py's model, which the CPU test holds equal to the header); modes 1 and 2: the last 64 lists
     the kernel logged equal the replay's; mode 2: its table at the end equals the replay's
  3. no timeouts, error word 0
Readings: per arm the share of a call's records on its list (recall), round trip p50 / p90 over the calls after the
first step (all, and by the call's size: 1-5, 6-8, 9-11, 12+ experts), the RTX's own time p50; per mode its round trip
p50 against mode 0's (the mean of the rounds' differences). Prints "AHEADU GPU: PASS" or FAILED, then "AHEADU ..." lines.
    python3 tests/test_ahead_mode.py --build /new --hi2 /hi2 --trace /trace/calls.npz [--period 185] [--rounds 2]
"""
import argparse
import collections
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band.rtxband import H, HI2_REC, LIB_SUFFIX, MAXE, MAXT, Band, mxfp8_encode  # noqa: E402
from band.service import CALL_BYTES, ROW_IN, Mailbox, Service, row_perm  # noqa: E402
from test_ahead_mode_cpu import m_learn, m_list  # noqa: E402

MOST = 12
SIZES = (("1-5", 1, 5), ("6-8", 6, 8), ("9-11", 9, 11), ("12+", 12, 99))


def today_list(hist, run, most):
    """rtxband_svc.cu's mode-0 list: hist = the layer's calls, newest first (at most 4 read)."""
    have = min(len(hist), 4)
    run = min(run, have)
    out = []
    for k0, k1 in ((1, run), (run + 1, have)):
        for r in range(MAXE):
            if len(out) >= most:
                break
            for k in range(k0, k1 + 1):
                if len(out) >= most:
                    break
                c = hist[k - 1]
                if r < len(c) and c[r] not in out:
                    out.append(c[r])
    return out


class Replay:
    """The poller's read-ahead state on the host: a call (its layer, its slots by weight), then the list made after it."""

    def __init__(self, mode, depth=8, decay=614):
        self.mode, self.depth, self.decay = mode, depth, decay
        self.prev, self.first = -1, 128
        self.hist = collections.defaultdict(list)
        self.run = collections.defaultdict(int)
        self.la_layer, self.la_list = -1, []
        self.fl, self.fl_layer = [], -1
        self.table, self.n = {}, {}
        self.hits = self.all = 0
        self.lists = []
        self.per = []                                     # (the call's size, its records on the list) per call read

    def call(self, layer, slots):
        if slots:
            if layer == self.la_layer:
                h = sum(1 for s in slots if s in self.la_list)
                self.hits += h
                self.all += len(slots)
                self.per.append((len(slots), h))
            self.hist[layer].insert(0, list(slots))
            del self.hist[layer][8:]
            self.run[layer] = min(self.run[layer] + 1, 4) if layer == self.prev else 1
            self.prev = layer
            self.first = min(self.first, layer)
            if self.mode == 2:
                if self.fl and (layer == self.fl_layer + 1 or (layer == self.first and self.fl_layer > layer)):
                    m_learn(self.table, self.n, self.fl, slots)
                self.fl, self.fl_layer = list(slots), layer
        elif self.mode == 2:
            self.fl = []
        if self.prev >= 0:                                # the list after every call (the poller's ACT_AHEAD)
            up = self.prev + 1
            L = up if up < 128 and self.hist[up] else self.first
            if self.mode == 0:
                lst = today_list(self.hist[L], self.run[L], MOST)
            else:
                lst = m_list(self.mode, self.hist[L], self.depth, self.decay, self.table, self.n,
                             self.fl if self.mode == 2 else [], MOST)
                self.lists.append((L, lst))
            self.la_layer, self.la_list = L, lst

    def table_arrays(self, n_slots):
        fol = np.zeros((n_slots, 8), np.uint32)
        foln = np.zeros(n_slots, np.uint32)
        for s, words in self.table.items():
            for j, (c, t) in enumerate(words):
                fol[s, j] = (c << 16) | t if (c or t) else 0
            foln[s] = self.n.get(s, 0)
        return fol, foln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True, help="the station's record store (L<layer>.hi2 files)")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seg", default="/dev/shm/rtxband_aheadu")
    ap.add_argument("--period", type=float, default=185.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--modes", default="0,1,2")
    ap.add_argument("--replay-only", action="store_true", help="the host replay's readings alone (CPU, no GPU)")
    a = ap.parse_args()
    tr = np.load(a.trace)
    ex, wt, layers, R = tr["experts"], tr["weights"], [int(v) for v in tr["layers"]], int(tr["rows"])
    S, NL = ex.shape[0], ex.shape[1]
    # the store: the records the trace's calls use, layer by layer
    slot_of, recs = {}, []
    for li, L in enumerate(layers):
        for e in sorted(set(int(v) for v in ex[:, li].reshape(-1) if v >= 0)):
            slot_of[(li, e)] = len(recs)
            recs.append((L, e))
    n = len(recs)
    if a.replay_only:
        order = [(i % NL, [slot_of[(i % NL, int(v))] for v in ex[i // NL, i % NL] if v >= 0]) for i in range(S * NL)]
        sizes = np.array([len(o[1]) for o in order])
        print(f"AHEADU REPLAY trace: {S} steps x {NL} layers ({layers[0]}-{layers[-1]}), {R} rows, {sizes.mean():.2f} band "
              f"experts a call, {int((sizes == 0).sum())} empty, {n} records; call sizes 1-5 / 6-8 / 9-11 / 12+: "
              + " / ".join(str(int(((sizes >= lo) & (sizes <= hi)).sum())) for _, lo, hi in SIZES), flush=True)
        for mode in (int(v) for v in a.modes.split(",")):
            rep = Replay(mode)
            for li, slots in order:
                rep.call(li, slots)
            per = np.array(rep.per) if rep.per else np.zeros((0, 2))
            by = " ".join(f"{z} {per[(per[:, 0] >= lo) & (per[:, 0] <= hi), 1].mean():.2f}"
                          if ((per[:, 0] >= lo) & (per[:, 0] <= hi)).any() else f"{z} -" for z, lo, hi in SIZES)
            print(f"AHEADU REPLAY mode {mode}: recall {rep.hits / max(1, rep.all):.4f} ({rep.hits} of {rep.all}); "
                  f"{per[:, 1].mean() if len(per) else 0:.3f} records a call on the list; by call size {by}", flush=True)
        return
    dev = torch.device("cuda")
    t0 = time.time()
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    by_layer = collections.defaultdict(list)
    for s, (L, e) in enumerate(recs):
        by_layer[L].append((s, e))
    for L, lst in by_layer.items():
        mm = np.memmap(os.path.join(a.hi2, f"L{L:02d}.hi2"), dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
        for i in range(0, len(lst), 16):
            part = lst[i:i + 16]
            buf = np.stack([np.asarray(mm[e]) for _, e in part])
            assert buf[:, 4096:8192].any(axis=1).all(), f"layer {L}: a record of the trace is missing from the store"
            for j, (s, _) in enumerate(part):
                band.load(s, torch.from_numpy(buf[j:j + 1].copy()))
    # the calls, their rows and their own hints (all before the service starts: its CTAs hold every SM)
    n_calls = S * NL
    calls = np.zeros((n_calls, CALL_BYTES), np.uint8)
    rows = np.zeros((n_calls, R, ROW_IN), np.uint8)
    hints = np.zeros((n_calls, 17), np.int32)
    order = []                                            # (layer index in the tag, slots) per call
    perm = row_perm()
    gen = torch.Generator().manual_seed(17)
    for i in range(n_calls):
        s, li = divmod(i, NL)
        es = [int(v) for v in ex[s, li] if v >= 0]
        slots = [slot_of[(li, e)] for e in es]
        w = np.zeros((len(slots), MAXT), np.float32)
        if slots:
            w[:, :R] = wt[s, li, :, :len(slots)].T
        calls[i] = band.make_call(slots, w, R).cpu().numpy().view(np.uint8)
        hints[i, 0] = len(slots)
        hints[i, 1:1 + len(slots)] = slots
        order.append((li, slots))
    for c0 in range(0, n_calls, 256):                     # random MXFP8 rows, the same in every arm
        c1 = min(n_calls, c0 + 256)
        x = torch.randn((c1 - c0) * R, H, generator=gen).to(dev)
        xq, xs, _ = mxfp8_encode(x, 0)
        xq, xs = xq.cpu().numpy().reshape(c1 - c0, R, H), xs.cpu().numpy().reshape(c1 - c0, R, -1)
        for j in range(c1 - c0):
            rows[c0 + j][:, perm] = xq[j]
            rows[c0 + j][:, H:] = xs[j]
    torch.cuda.synchronize(dev)
    print(f"AHEADU trace: {S} steps x {NL} layers ({layers[0]}-{layers[-1]}), {R} rows, "
          f"{np.mean([len(o[1]) for o in order]):.2f} band experts a call, {sum(1 for o in order if not o[1])} empty "
          f"calls; {n} records loaded in {time.time() - t0:.0f} s", flush=True)
    os.environ["K31_BAND_AHEAD"] = str(MOST)              # (the table is allocated for mode 2; each arm sets its mode)
    os.environ["K31_BAND_AHEAD_MODE"] = "2"
    os.environ["K31_BAND_PIPE"] = "1"
    mb = Mailbox(os.path.join(a.build, "libbandhost.so"), a.seg, create=True)
    svc = Service(band, os.path.join(a.build, f"librtxband_svc{LIB_SUFFIX}.so"), mb)
    print(f"AHEADU service kernel: {svc.regs} registers per thread, {svc.per_sm} blocks a processor, {svc.sms} "
          f"processors; pipe {int(svc.pipe)}", flush=True)
    modes = [int(v) for v in a.modes.split(",")]
    arms = [m for _ in range(a.rounds) for m in modes]
    fails, res0, seq, hseq = [], None, 1, 1
    rt = collections.defaultdict(list)
    for k, mode in enumerate(arms):
        svc.params.ahead_mode = mode
        svc.fol.zero_()
        svc.foln.zero_()
        torch.cuda.synchronize(dev)
        svc.start()
        time.sleep(0.01)
        try:
            ns, res, late = mb.trace(calls, rows, hints, R, seq, period_us=a.period, hint_lead_us=8.0, layers=NL,
                                     hint_seq0=hseq, keep_rows=True)
        finally:
            svc.stop()
        seq += n_calls
        hseq += n_calls
        st = mb.state()
        rep = Replay(mode)
        for li, slots in order:
            rep.call(li, slots)
        name = f"arm {k} (mode {mode})"
        # 1. bits
        bits = res.view(np.uint32)
        if res0 is None:
            res0 = bits.copy()
        elif not np.array_equal(bits, res0):
            bad = int((bits != res0).any(axis=(1, 2)).sum())
            fails.append(f"{name}: {bad} calls' rows differ from arm 0's")
        # 2. the counters, the lists, the table
        if (st["ahead_hits"], st["ahead_all"]) != (rep.hits, rep.all):
            fails.append(f"{name}: counters {st['ahead_hits']} / {st['ahead_all']}, the replay's {rep.hits} / {rep.all}")
        if mode != 0:
            n_log, got = svc.ahead_log()
            want = rep.lists[-len(got):] if got else []
            if n_log != len(rep.lists) or got != want:
                first_bad = next((j for j in range(min(len(got), len(want))) if got[j] != want[j]), None)
                fails.append(f"{name}: lists {n_log} logged against {len(rep.lists)} replayed"
                             + (f"; the last 64 differ from place {first_bad}: {got[first_bad]} against {want[first_bad]}"
                                if first_bad is not None else ""))
        if mode == 2:
            fol, foln = svc.ahead_table()
            rf, rn = rep.table_arrays(n)
            if not (np.array_equal(fol, rf) and np.array_equal(foln, rn)):
                fails.append(f"{name}: the follower table differs from the replay's in {int((fol != rf).any(axis=1).sum())} slots")
        # 3. timeouts, errors
        if late or st["error"]:
            fails.append(f"{name}: {late} timeouts, error word {st['error']}")
        # readings (the calls after the first step, sent on time)
        use = np.arange(n_calls) >= NL
        use &= np.abs(ns[:, 1]) <= 5000
        sizes = np.array([len(o[1]) for o in order])
        use &= sizes > 0
        r_all = ns[use, 0] / 1000.0
        rtx = ns[use, 3] / 1000.0
        rt[mode].append(float(np.median(r_all)))
        by = " ".join(f"{z} {np.median(ns[use & (sizes >= lo) & (sizes <= hi), 0] / 1000.0):.1f}"
                      if (use & (sizes >= lo) & (sizes <= hi)).any() else f"{z} -" for z, lo, hi in SIZES)
        print(f"AHEADU {name}: recall {st['ahead_hits'] / max(1, st['ahead_all']):.3f} ({st['ahead_hits']} of "
              f"{st['ahead_all']}; the replay's {rep.hits / max(1, rep.all):.3f}); round trip p50 {np.median(r_all):.2f} us, "
              f"p90 {np.percentile(r_all, 90):.2f}; by size p50 {by}; RTX p50 {np.median(rtx):.2f} us; "
              f"{int(use.sum())} calls read", flush=True)
    ok = not fails
    for f in fails:
        print("FAIL " + f, flush=True)
    print(f"AHEADU GPU: {'PASS' if ok else 'FAILED'} ({len(arms)} arms of {n_calls} calls; bits, counters, lists, "
          f"table, timeouts)", flush=True)
    for mode in modes:
        if mode == 0 or not rt.get(0):
            continue
        d = [b - c for b, c in zip(rt[mode], rt[0])]
        print(f"AHEADU MODE {mode}: round trip p50 {np.mean(rt[mode]):.2f} us against mode 0's {np.mean(rt[0]):.2f} "
              f"({np.mean(d):+.2f} us, rounds {' '.join(f'{x:+.2f}' for x in d)})", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
