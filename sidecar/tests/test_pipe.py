"""The service kernel with overlapping calls (K31_BAND_PIPE=1), driven from a CPU thread (no GB300).

    python tests/test_pipe.py --build /work/build --hi2 /hi2/L01.hi2 [--records 256] [--seg /dev/shm/rtxband_pipe]

Groups of 1 to 4 calls whose tags appear together, as several conversations' calls of a layer do: every row must equal
the launched kernels' for the same call, bit for bit, with and without the overlap, and the time from the first tag seen
to the last call's end is printed for both (the RTX's clock). Then random groups: 0-16 experts, 1-8 rows, empty and refused
calls among them, hints and a record entering the band in between.
"""
import argparse
import ctypes
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from band.rtxband import H, HI2_REC, Band, LIB_SUFFIX  # noqa: E402
from band.service import CALL_BYTES, ROW_IN, Mailbox, Service, make_trace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--svc", default="")                       # (another folder for the service library)
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=256)
    ap.add_argument("--seg", default="/dev/shm/rtxband_pipe")
    ap.add_argument("--groups", type=int, default=1500)
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    n = a.records
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    for i in range(0, n, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:i + 16])))
    mb = Mailbox(os.path.join(a.build, "libbandhost.so"), a.seg, create=True)
    svc = Service(band, os.path.join(a.svc or a.build, f"librtxband_svc{LIB_SUFFIX}.so"), mb)
    print(f"service kernel: {svc.regs} registers per thread, grid {svc.per_sm * svc.sms}", flush=True)
    ok = True
    # the traces and their references first (nothing else may run on the device beside the service)
    tr5 = {m: make_trace(band, n - 1, 96, T=5, e_lo=max(1, m - 2), e_hi=m + 2, seed=m) for m in (4, 6, 9)}
    mix = [make_trace(band, n - 1, 24, T=T, e_lo=lo, e_hi=hi, seed=30 + j) for j, (T, lo, hi) in
           enumerate(((5, 4, 9), (5, 1, 3), (8, 16, 16), (1, 1, 1), (3, 0, 4), (5, 9, 12), (7, 2, 8)))]
    hi2 = np.ascontiguousarray(mm[n - 1]).copy()
    assert svc.lib.rtxband_svc_pin(hi2.ctypes.data, HI2_REC) == 0
    torch.cuda.synchronize()
    seq = [1]

    def group(calls):
        """calls: [(trace, i)] together -> (all rows equal, ns from the first tag seen to the last done)"""
        tags = []
        for t, i in calls:
            T = t["rows"].shape[1]
            s = seq[0] % mb.NSLOT
            o = mb.OFF_REQ + s * mb.REQ_BYTES
            mb.np[o:o + CALL_BYTES] = t["calls"][i]
            mb.np[o + 1024:o + 1024 + T * ROW_IN] = t["rows"][i].reshape(-1)
            tags.append((s, seq[0], mb.host.bandhost_tag(seq[0], i % 92, T), t, i, T))
            seq[0] += 1
        for s, _, tag, *_ in tags:
            mb.host.bandhost_set(mb.addr, mb.OFF_DOOR + 8 + 8 * s, tag)
        same, t0, t1 = True, None, 0
        for s, q, tag, t, i, T in tags:
            st = mb.host.bandhost_wait(mb.addr, tag, 200_000_000)
            if st < 0:
                return False, 0
            o = mb.OFF_RES + s * mb.RES_BYTES
            tm = mb.np[o + 16:o + 16 + 24].view(np.uint64)
            want = t.get("refused", {}).get(i)
            if want is not None:
                same &= st == 3
            elif st & 2:
                same &= int(t["n_exp"][i]) == 0
            else:
                same &= st == 0 and bool(np.array_equal(mb.result_rows(q, T), t["ref"][i]))
                t0 = int(tm[0]) if t0 is None else min(t0, int(tm[0]))
                t1 = max(t1, int(tm[2]))
        return same, (t1 - t0) if t0 is not None else 0

    for pipe in (0, 1, 0, 1):
        svc.params.pipe = pipe
        svc.start()
        time.sleep(0.01)
        for m, t in tr5.items():
            out = []
            for k in (1, 2, 3, 4):
                ds, good = [], True
                for g in range(0, 96 - k + 1, k):
                    s, d = group([(t, g + j) for j in range(k)])
                    good &= s
                    ds.append(d / 1000)
                    time.sleep(0.0002)
                ok &= good
                ds.sort()
                out.append(f"{k}: {ds[len(ds) // 2]:.1f}{'' if good else ' ROWS DIFFER'}")
            print(f"{'overlapping' if pipe else 'one by one '}  {m - 2 if m > 2 else 1}-{m + 2} experts, 5 rows: us for "
                  f"calls together " + ", ".join(out), flush=True)
        st = mb.state()
        ok &= st["error"] == 0
        svc.stop()
        if st["error"]:
            print(f"FAIL the error word: {st['error']:x}")
    # random groups with everything between them
    bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mix[0].items()}
    b32 = bad["calls"].view(np.int32)
    b32[0, 8] = n + 5
    b32[1, 0] = 17
    bad["refused"] = {0: 1, 1: 1}
    rng = np.random.default_rng(5)
    svc.params.pipe = 1
    svc.start(repack_after_us=15.0)
    time.sleep(0.01)
    c0, n_ok, n_calls, n_enter = mb.state()["calls"], 0, 0, 0
    for g in range(a.groups):
        k = int(rng.integers(1, 5))
        calls = []
        for _ in range(k):
            t = mix[int(rng.integers(0, len(mix)))] if rng.random() < 0.93 else bad
            calls.append((t, int(rng.integers(0, 2 if t is bad else 24))))
        s, _ = group(calls)
        n_ok += s
        n_calls += k
        if rng.random() < 0.3:
            t = mix[0]
            mb.host.bandhost_hint(mb.addr, g + 1, np.ascontiguousarray(t["hints"][g % 24][1:]).ctypes.data, int(t["hints"][g % 24][0]))
        if g % 50 == 49:
            fits, *_ = svc.enter(hi2, n - 1, landing=g // 50 % 2)
            n_enter += fits
        if not s:
            print(f"FAIL random group {g}: {[(int(t['rows'].shape[1]), int(t['n_exp'][i])) for t, i in calls]}", flush=True)
            break
    time.sleep(0.005)
    st = mb.state()
    served = st["calls"] - c0
    good = n_ok == a.groups and st["error"] == 0 and served == n_calls and n_enter == a.groups // 50
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {n_ok} of {a.groups} random groups right ({n_calls} calls, {served} counted by the "
          f"service, {n_enter} records entered, {st['hints']} hints, error word {st['error']:x})", flush=True)
    svc.stop()
    print("PIPE: " + ("ALL PASS" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
