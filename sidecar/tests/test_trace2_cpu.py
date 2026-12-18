"""bandhost_trace2 (band_host.cpp; round 19 item 1's unit HINTU) against a stand-in RTX, CPU only. The library is built
here from the tree's band_host.cpp with -DBANDHOST_TEST (g++, a temporary directory), which makes it keep a log of every
hint it posts (sequence, list, the driver's clock): the doorbell keeps only the last hint, so the log is how the test sees
two hints posted back to back. A CPU thread stands in for the RTX: it answers every call with its done tag (and notes the
hints it happens to see, for information).

The checks do not depend on the host's timing (the gate runs at nice 19 on cores 60-63, beside other agents' work: on
12-14 at 02:53 a stand-in held off the CPU made the driver fall behind its schedule, which the old checks read as a bug):
  1. both hints a call (40 calls, 2 ms apart, the early hint 1,000 us and the call's own 400 us ahead): per call exactly
     two hints in the log, sequence hint_seq0 + 2 i with the early list, then + 2 i + 1 with the call's own list, in that
     order on the driver's clock; on the driver's clock again (out_ns words 9 and 10) the early hint before the own hint
     before the send, and neither posted earlier than its lead before the call's due time (words 9 - 1 and 10 - 1: a
     late host only delays them);
  2. early only and own only (20 calls each): one hint a call with the right sequence and list, the other word 0;
  3. no timeouts; out_ns's round trip is positive.
For information: how many calls went out on time, their leads, the hints the stand-in saw, and the unit's own schedule
(calls 240 us apart, leads 50 and 8 us).
    python3 tests/test_trace2_cpu.py      (in the image)
Prints "TRACE2 CPU: ALL PASS" or the failures."""
import ctypes
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
HMAX = 16
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def build(tmp):
    so = os.path.join(tmp, "libbandhost.so")
    subprocess.run(["g++", "-O2", "-std=c++17", "-DBANDHOST_TEST", "-shared", "-fPIC", "-o", so,
                    os.path.join(HERE, "..", "band", "band_host.cpp")], check=True)
    return so


def hint_log(lib):
    """The library's log of the hints it posted since the last read: [(t_ns, seq, list)]."""
    m = 4096
    t, q, n = (ctypes.c_longlong * m)(), (ctypes.c_uint64 * m)(), (ctypes.c_int * m)()
    sl = (ctypes.c_int * (m * HMAX))()
    k = lib.bandhost_test_hints(t, q, n, sl, m)
    return [(int(t[i]), int(q[i]), [int(sl[HMAX * i + j]) for j in range(n[i])]) for i in range(k)]


class FakeRtx(threading.Thread):
    """Answers calls (done tag, status 0); notes the hint sequences it sees."""

    def __init__(self, mb, nslot):
        super().__init__(daemon=True)
        self.mb, self.nslot, self.seen, self.stop = mb, nslot, [], False
        self.ready = threading.Event()

    def run(self):
        mb = self.mb
        door, res, rb = mb.OFF_DOOR, mb.OFF_RES, mb.RES_BYTES
        hint_word = door + 8 + 8 * self.nslot
        last_hint = mb.get(hint_word)
        served = {mb.get(door + 8 + 8 * s) for s in range(self.nslot)}
        self.ready.set()
        while not self.stop:
            h = mb.get(hint_word)
            if h != last_hint:
                last_hint = h
                self.seen.append(h >> 8)
            for s in range(self.nslot):
                tag = mb.get(door + 8 + 8 * s)
                if tag and tag not in served:
                    served.add(tag)
                    mb.set(res + s * rb + 8, 0)                 # status
                    mb.set(res + s * rb, tag)                   # the done tag, last


def run_trace(mb, n, early, own, period, early_lead, own_lead, seq0, hseq0):
    calls = np.zeros((n, 608), np.uint8)
    rows = np.zeros((n, 5, 3696), np.uint8)
    hint_log(mb.host)                                           # (clear the log)
    fake = FakeRtx(mb, mb.NSLOT)
    fake.start()
    fake.ready.wait(5.0)
    out, late = mb.trace2(calls, rows, early, own, 5, seq0, period_us=period, early_lead_us=early_lead,
                          hint_lead_us=own_lead, timeout_us=200000.0, layers=92, hint_seq0=hseq0)
    fake.stop = True
    fake.join()
    return out, late, hint_log(mb.host), fake.seen


def lists(n, k, base, rng):
    a = np.zeros((n, 17), np.int32)
    for i in range(n):
        m = int(rng.integers(1, k + 1))
        a[i, 0] = m
        a[i, 1:1 + m] = base + rng.permutation(100)[:m]
    return a


def main():
    from band.service import Mailbox
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        so = build(tmp)
        seg = os.path.join("/dev/shm", f"trace2_cpu_{os.getpid()}")
        mb = Mailbox(so, seg, create=True)
        L = mb.host
        L.bandhost_test_hints.restype = ctypes.c_int
        try:
            # 1. both hints a call
            n, E, O = 40, 1000.0, 400.0
            early, own = lists(n, 12, 1000, rng), lists(n, 8, 2000, rng)
            out, late, log, seen = run_trace(mb, n, early, own, 2000.0, E, O, 101, 501)
            want = []
            for i in range(n):
                want.append((501 + 2 * i, list(early[i, 1:1 + early[i, 0]])))
                want.append((501 + 2 * i + 1, list(own[i, 1:1 + own[i, 0]])))
            got = [(q, sl) for _t, q, sl in log]
            ts = [t for t, _q, _sl in log]
            check("1. two hints a call in the log: the early list (2 i), then the call's own (2 i + 1), in order",
                  got == want and ts == sorted(ts), f"({len(log)} hints logged for {n} calls)")
            ok = bool((out[:, 9] >= out[:, 10]).all() and (out[:, 10] >= 0).all())
            check("1. driver's clock: the early hint before the own hint before the send", ok)
            le, lo = (out[:, 9] - out[:, 1]) / 1000, (out[:, 10] - out[:, 1]) / 1000   # each hint's lead on the call's due time
            check("1. no hint posted earlier than its lead before the call's due time (1,000 / 400 us)",
                  bool((le <= E + 5).all() and (lo <= O + 5).all()), f"(largest {le.max():.1f} / {lo.max():.1f} us)")
            check("3. no timeouts; round trips positive", late == 0 and bool((out[:, 0] > 0).all()), f"({late} timeouts)")
            on = (np.abs(le - E) <= 25) & (np.abs(lo - O) <= 25)
            print(f"INFO 1: {int(on.sum())} of {n} calls on time (leads within 25 us of {E:g} / {O:g}); median leads "
                  f"{np.median(out[:, 9]) / 1000:.1f} / {np.median(out[:, 10]) / 1000:.1f} us; the stand-in saw "
                  f"{len(seen)} of {2 * n} hints", flush=True)
            # 2. one hint a call
            for which, base, seq0, hs0 in (("early", 3000, 201, 701), ("own", 4000, 301, 901)):
                arr = lists(20, 12, base, rng)
                e2, o2 = (arr, None) if which == "early" else (None, arr)
                out2, late2, log2, _ = run_trace(mb, 20, e2, o2, 2000.0, E, O, seq0, hs0)
                off = 0 if which == "early" else 1
                want2 = [(hs0 + 2 * i + off, list(arr[i, 1:1 + arr[i, 0]])) for i in range(20)]
                other = out2[:, 10] if which == "early" else out2[:, 9]
                check(f"2. {which} only: one hint a call ({'2 i' if off == 0 else '2 i + 1'}), lists as given, the other "
                      f"word 0, no timeouts",
                      [(q, sl) for _t, q, sl in log2] == want2 and bool((other == 0).all()) and late2 == 0,
                      f"({len(log2)} hints logged, {late2} timeouts)")
            # the unit's own schedule, for information
            out3, late3, log3, seen3 = run_trace(mb, 40, lists(40, 12, 1000, rng), lists(40, 8, 2000, rng), 240.0,
                                                 50.0, 8.0, 401, 1101)
            on3 = (np.abs(out3[:, 9] / 1000 - 50) <= 5) & (np.abs(out3[:, 10] / 1000 - 8) <= 5)
            print(f"INFO the unit's schedule (calls 240 us apart, leads 50 and 8 us): {int(on3.sum())} of 40 calls on "
                  f"time, median leads {np.median(out3[:, 9]) / 1000:.1f} / {np.median(out3[:, 10]) / 1000:.1f} us, "
                  f"{len(log3)} hints logged, {len(seen3)} seen by the stand-in, {late3} timeouts (the unit prints its "
                  f"own leads, at normal priority on cores 32-39)", flush=True)
        finally:
            os.unlink(seg)
    print("TRACE2 CPU: " + ("ALL PASS" if not fails else "FAILED: " + "; ".join(fails)), flush=True)
    sys.exit(1 if fails else 0)


main()
