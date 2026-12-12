"""The rate at which the GB300 reads cold weights into its SMs' shared memory (or registers), by the kind of copy
(bench_fill.cu; build: tests/bench_fill.sh). Every launch reads bytes no launch before it read for 3 GB, so nothing is in
the L2. One line per form: TB/s in all and B/ns per SM over the launch's own time (GPU timer, first block's start to the
last one's end), p50 of the launches."""
import ctypes
import os
import sys

import torch

lib = ctypes.CDLL(sys.argv[1] if len(sys.argv) > 1 else "/out/bench_fill.so")
V, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
lib.fill.argtypes = [V, I, V, Z, V, Z, I, I, I, I, I, V, V]
dev = torch.device("cuda")
POOL = int(float(os.environ.get("POOL_GB", "4")) * 2 ** 30)
buf = torch.zeros(POOL, dtype=torch.uint8, device=dev)
t = torch.zeros(2, dtype=torch.int64, device=dev)
sink = torch.zeros(1, dtype=torch.int32, device=dev)
cur = [0]


def run(name, mode, per, unit=0, slots=0, issuers=1, promo=0, G=152, n=24):
    tot = per * G
    us = []
    for k in range(n):
        if cur[0] + tot > POOL:
            cur[0] = 0
        w = buf.data_ptr() + cur[0]
        cur[0] += (tot + 2097151) // 2097152 * 2097152
        t[0], t[1] = (1 << 62), 0
        torch.cuda.synchronize()
        rc = lib.fill(torch.cuda.current_stream().cuda_stream, mode, buf.data_ptr(), POOL, w, per, G, unit, slots, issuers,
                      promo, t.data_ptr(), sink.data_ptr())
        if rc:
            print(f"FAIL {name}: {rc}", flush=True)
            return
        torch.cuda.synchronize()
        a, b = t.tolist()
        us.append((b - a) / 1e3)
    us = sorted(us[2:])
    p = us[len(us) // 2]
    print(f"FILL {name:58s} {per / 1024:6.0f} KB x {G}: p50 {p:6.2f} us (min {us[0]:6.2f})  {tot / p / 1e6:5.2f} TB/s  "
          f"{per / p / 1e3:5.1f} B/ns per SM", flush=True)


KB = 1024
for per in (192 * KB, 512 * KB):
    for s in (2, 4, 8):
        run(f"plain loads, {s * 8} KB in flight", 0, per, slots=s)
    for s in (8, 16, 24):
        run(f"cp.async 16 B, {s * 8} KB in flight", 1, per, slots=s) if per % (s * 4 * KB) == 0 else None
        run(f"cp.async 16 B with L2::256B, {s * 8} KB in flight", 2, per, slots=s) if per % (s * 4 * KB) == 0 else None
    for unit, slots, iss in ((2 * KB, 32, 16), (2 * KB, 64, 16), (2 * KB, 64, 1), (8 * KB, 16, 1), (8 * KB, 16, 16), (16 * KB, 8, 1)):
        run(f"bulk, {unit // KB} KB each, {slots * unit // KB} KB in flight, {iss} issuers", 3, per, unit, slots, iss)
        for promo in ((256, 128, 0) if unit == 8 * KB and iss == 1 else (256,)):
            run(f"tensor (L2 {promo}), {unit // KB} KB each, {slots * unit // KB} KB in flight, {iss} issuers", 4, per, unit, slots, iss, promo)
# half of the SMs, and two thirds
for G in (76, 100):
    run(f"bulk, 8 KB, 128 KB in flight, {G} SMs", 3, 512 * KB, 8 * KB, 16, 1, G=G)
    run(f"tensor (L2 256), 8 KB, 128 KB in flight, {G} SMs", 4, 512 * KB, 8 * KB, 16, 1, 256, G=G)
print("FILL: done", flush=True)
