"""Which value stays when one of residency._write's indexed writes names a (layer, expert) twice? (The served tick could: a
promotion lands and the same expert is evicted, or a band entry is acknowledged and replaced, in one tick; since
12-11 both ticks give each entry once, residency._last.) The write itself, as the engine does it: a pinned buffer, a
device copy, table[j, e] = v. Prints how often the first of the two values stayed.
  python3 tests/test_dup_writes_gpu.py          (one GPU, seconds)"""
import numpy as np
import torch

dev = torch.device("cuda:0")
rng = np.random.default_rng(1)
N, E = 92, 896
table = torch.full((N, E), -5, dtype=torch.int32, device=dev)
tot = wrong = 0
for n in (4, 16, 40, 100, 200, 400):
    t_tot = t_wrong = 0
    for _ in range(400):
        keys = rng.choice(N * E, size=n, replace=False)
        a, b = sorted(rng.choice(n, size=2, replace=False).tolist())
        keys[b] = keys[a]                                        # entry b names entry a's expert again
        upd = np.stack([keys // E, keys % E, np.arange(1, n + 1)], 1).astype(np.int64)
        pin = torch.from_numpy(upd).pin_memory()
        u = pin.to(dev, non_blocking=True)
        table[u[:, 0], u[:, 1]] = u[:, 2].to(torch.int32)
        got = int(table[int(keys[a]) // E, int(keys[a]) % E].item())
        t_tot += 1
        t_wrong += got != b + 1
    print(f"{n:4d} entries: the first of the two values stayed in {t_wrong} of {t_tot} writes", flush=True)
    tot, wrong = tot + t_tot, wrong + t_wrong
print(f"DUP WRITES: {wrong} of {tot}", flush=True)
