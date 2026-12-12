"""The bulk request in one call (K31_BAND_BULK2, band/rtxband_bulk.cu) against the first path (band/bulk.py), on the RTX
alone: the same request through both, every row's result bit for bit the first path's rounded to bfloat16; then what a
request costs, with the picks of a station that owns half of the experts (PICKS a row in the band, of EXPERTS of a layer).

    K31_REC_FMT=hi2-k2 python tests/test_bulk2.py --build /new --hi2 /dev/shm/L01.hi2     ("BULK2: ALL PASS")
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

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/work/build")
    ap.add_argument("--hi2", required=True)
    ap.add_argument("--records", type=int, default=192)
    ap.add_argument("--picks", type=float, default=1.6)
    ap.add_argument("--experts", type=int, default=121)
    ap.add_argument("--reps", type=int, default=15)
    a = ap.parse_args()
    dev = torch.device("cuda")
    mm = np.memmap(a.hi2, dtype=np.uint8, mode="r").reshape(-1, HI2_REC)
    n = min(a.records, mm.shape[0])
    band = Band(os.path.join(a.build, f"librtxband{LIB_SUFFIX}.so"), n, dev)
    for i in range(0, n, 16):
        band.load(i, torch.from_numpy(np.ascontiguousarray(mm[i:min(n, i + 16)])))
    print(f"{n} records, {int((band.sbase != 0).sum())} with exception entries" if LIB_SUFFIX else f"{n} records")
    host = os.path.join(a.build, "libbandhost.so")
    old = B.BulkServer(band, host, "/dev/shm/bulk_old.bulk", 8192, bulk2=False)
    new = B.BulkServer(band, host, "/dev/shm/bulk_new.bulk", 8192, bulk2=True)
    info = (B.ctypes.c_int * 8)()
    new.lib2.rtxbulk_info(info)
    print(f"linear 1: {info[1]} registers, {info[2]} B of shared memory; linear 2: {info[4]}, {info[5]} B; {info[3]} threads, "
          f"{info[7]} picks a unit")
    rng = np.random.default_rng(7)
    view = lambda srv, k, shape, t: np.frombuffer(srv.buf, dtype=t, count=int(np.prod(shape)),       # noqa: E731
                                                  offset=srv.L[k]).reshape(shape)
    seq = [0]

    def request(T, picks, experts, skew=0.8, pad=True):
        """Made-up rows and picks into both segments."""
        p = 1.0 / np.arange(1, experts + 1) ** skew
        p /= p.sum()
        slots = rng.permutation(n)[:experts]
        xq = (rng.integers(0, 112, (T, B.H)) | (rng.integers(0, 2, (T, B.H)) << 7)).astype(np.uint8)
        xs = rng.integers(118, 128, (T, B.H // 32)).astype(np.uint8)
        slot = np.full((T, B.K), -1, np.int16)
        w = (rng.random((T, B.K)) * 0.2).astype(np.float32)
        for t in range(T):
            m = min(experts, rng.binomial(B.K, min(1.0, picks / B.K)))
            if m:
                at = rng.permutation(B.K)[:m]                # (a row's band picks at any ranks)
                slot[t, at] = slots[rng.choice(experts, m, replace=False, p=p)]
        for srv in (old, new):
            view(srv, "xq", (T, B.H), np.uint8)[:] = xq
            view(srv, "xs", (T, B.H // 32), np.uint8)[:] = xs
            view(srv, "slot", (T, B.K), np.int16)[:] = slot
            view(srv, "w", (T, B.K), np.float32)[:] = w
        return int((slot >= 0).sum())

    def serve(srv, T):
        seq[0] += 1
        B.HDR.pack_into(srv.buf, B.OFF_HDR, T, 1, B.FLAGS_MEGAMOE, 105, 4.0, 25.0, 0)
        tag = seq[0] << 24 | 1 << 16 | (T - 1)
        srv.set(B.OFF_DOOR, tag)
        t0 = time.perf_counter()
        srv.serve()
        dt = time.perf_counter() - t0
        assert srv.get(B.OFF_DONE) == tag
        return dt, srv.get(B.OFF_STATUS)

    def compare(name, T, picks, experts, **kw):
        np_ = request(T, picks, experts, **kw)
        view(new, "res", (T, B.H), np.uint16)[:] = 0x7FC0
        _, s0 = serve(old, T)
        _, s1 = serve(new, T)
        r0 = torch.from_numpy(view(old, "res", (T, B.H), np.float32).copy()).to(torch.bfloat16)
        r1 = torch.from_numpy(view(new, "res", (T, B.H), np.int16).copy()).view(torch.bfloat16)
        same = bool(torch.equal(r0.view(torch.int16) & 0x7FFF, r1.view(torch.int16) & 0x7FFF)) and \
            bool(torch.equal(r0, r1))                        # (equal numbers; a zero's sign may differ)
        bad = int((r0 != r1).any(1).sum())
        check(f"{name}: {T} rows, {np_} picks, {new.units2.value} units (first path {B.HDR.unpack_from(old.buf, B.OFF_HDR)[-1]}); "
              f"status {s0}, {s1}; largest value {float(r0.abs().max()):.3g}" + ("" if same else f"; {bad} rows differ"),
              same and s0 == s1 == 0)

    compare("a short prompt", 17, 2.0, 40)
    compare("one unit's edge", 64, 1.0, 2)
    compare("dense", 700, 12.0, 150)
    compare("2,048 rows", 2048, 1.6, 121)
    compare("4,096 rows", 4096, 1.6, 121)
    compare("8,192 rows", 8192, 1.6, 121)
    compare("8,192 rows, every expert", 8192, 2.5, n)
    request(64, 0.0, 10)
    _, s1 = serve(new, 64)
    check("no band pick: status 2", s1 == 2)

    for T in (64, 1024, 2048, 4096, 8192):
        m = request(T, a.picks, a.experts)
        for name, srv in (("first path", old), ("one call", new)):
            for _ in range(3):
                serve(srv, T)
            srv.n, srv.sum_s, srv.gpu_ms = 0, [0.0] * 4, [0.0] * 3
            ts = sorted(serve(srv, T)[0] for _ in range(a.reps))
            print(f"{T} rows, {m} picks, {name}: {1e3 * ts[len(ts) // 2]:.2f} ms a request (one layer), p90 "
                  f"{1e3 * ts[int(0.9 * len(ts))]:.2f}; {srv.stats()}", flush=True)
    print("BULK2: " + ("ALL PASS" if ok else "FAILED"))
    for f in ("/dev/shm/bulk_old.bulk", "/dev/shm/bulk_new.bulk"):
        os.remove(f)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
