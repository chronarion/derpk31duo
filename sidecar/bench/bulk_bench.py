"""What a prompt chunk's bulk request costs the RTX (band/bulk.py), with made-up rows: the request's parts, 4,096 and 8,192
rows, for a station that owns half of the experts (its picks: PICKS per row in the band, of EXPERTS of a layer).

    python bench/bulk_bench.py --build /work/build --hi2 /hi2/L01.hi2 [--picks 1.6] [--experts 121] [--reps 12]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

os.environ.setdefault("K31_BAND_BULK_ROWS", "8192")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from band import bulk as B  # noqa: E402
from band.rtxband import HI2_REC, Band, LIB_SUFFIX  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=128)
    ap.add_argument("--picks", type=float, default=1.6)
    ap.add_argument("--experts", type=int, default=121)
    ap.add_argument("--reps", type=int, default=12)
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), a.records, dev)
    for i in range(0, a.records, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:i + 16])))
    srv = B.BulkServer(band, os.path.join(a.build, "libbandhost.so"), "/dev/shm/bulk_bench.bulk", 8192)
    rng = np.random.default_rng(3)
    p = 1.0 / np.arange(1, a.experts + 1) ** 0.8
    p /= p.sum()
    for T in (2048, 4096, 8192):
        srv.xq_h[:T] = torch.from_numpy((rng.integers(0, 112, (T, B.H)) | (rng.integers(0, 2, (T, B.H)) << 7)).astype(np.uint8))
        srv.xs_h[:T] = 124
        slot = np.full((T, B.K), -1, np.int16)
        w = rng.random((T, B.K)).astype(np.float32) * 0.2
        for t in range(T):
            n = rng.binomial(B.K, a.picks / B.K)
            if n:
                slot[t, :n] = rng.choice(a.experts, n, replace=False, p=p)
        srv.slot_h[:T] = torch.from_numpy(slot)
        srv.w_h[:T] = torch.from_numpy(w)
        ts = []
        for r in range(a.reps + 2):
            if r == 2:
                srv.n, srv.sum_s = 0, [0.0] * 4
            B.HDR.pack_into(srv.buf, B.OFF_HDR, T, 1, 16, 105, 4.0, 4.0, 0)
            srv.set(B.OFF_DOOR, (r + 1 + T) << 24 | 1 << 16 | (T - 1))
            t0 = time.perf_counter()
            srv.serve()
            ts.append(time.perf_counter() - t0)
        units = B.HDR.unpack_from(srv.buf, B.OFF_HDR)[-1]
        # the parts with a wait between them (the host's times above only queue the work)
        d = {}
        for name, fn in (("rows in", lambda: (srv.xq[:T].copy_(srv.xq_h[:T]), srv.xs[:T].copy_(srv.xs_h[:T]))),
                         ("units", lambda: srv._units(T)), ("result out", lambda: srv.res_h[:T].copy_(srv.res[:T]))):
            v = []
            for _ in range(6):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                v.append(time.perf_counter() - t0)
            d[name] = 1e3 * sorted(v)[3]
        ts = sorted(ts[2:])
        print(f"bulk {T} rows, {(slot >= 0).sum()} picks, {units} units: {1e3 * ts[len(ts) // 2]:.2f} ms a request (one layer); "
              f"host {srv.stats()}; apart, ms: " + ", ".join(f"{k} {v:.2f}" for k, v in d.items()), flush=True)


if __name__ == "__main__":
    main()
