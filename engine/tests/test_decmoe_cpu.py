"""K31_DECMOE on a CPU: how decmoe.cu deals n experts' work to the 76 pairs of SMs (Deal, Segs): every tile of the first
GEMM and every block of the second exactly once, at most two output tiles a pair and PARTS parts a tile, the pairs' shares
equal; and a model of the time (units of one block of 128 columns), with the second GEMM waiting for the first.
Usage: test_decmoe_cpu.py [libdecmoe.so] [largest n] [the wait, in blocks]"""
import ctypes
import os
import sys

LIB = sys.argv[1] if len(sys.argv) > 1 else "/engine/band/libdecmoe.so"
if not os.path.exists(LIB):
    print(f"DECMOE CPU: SKIPPED ({LIB} is not built: bash build.sh)")
    sys.exit(0)
NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 384
LAG = int(sys.argv[3]) if len(sys.argv) > 3 else 12
so = ctypes.CDLL(LIB)
NP, KA, KB, TA, TB, PARTS = 76, 28, 24, 24, 14, 16
bad = 0


def deal(n, more=-1):
    out = []
    tiles, seg = (ctypes.c_int * 4096)(), (ctypes.c_int * (2 * (1 + 2 * n)))()
    for c in range(NP):
        nt = so.decmoe_deal(n, more, c, tiles, seg)
        s = []
        for i in range(2):
            o = i * (1 + 2 * n)
            if seg[o] >= 0:
                s.append((seg[o], [(seg[o + 1 + 2 * e], seg[o + 2 + 2 * e]) for e in range(n)]))
        out.append((list(tiles[:nt]), s))
    return out


def model(n, d, lag):
    """(end of the last pair, the mean of the pairs' blocks): a pair's blocks in order, one a unit; a block of L2 starts
    `lag` units after its expert's last tile of L1 ended"""
    done = [0] * n
    for tiles, _ in d:
        for i, t in enumerate(tiles):
            done[t // TA] = max(done[t // TA], (i + 1) * KA)
    end = tot = 0
    for tiles, s in d:
        t = len(tiles) * KA
        for e in range(n):
            k = sum(hi[e][1] - hi[e][0] for _, hi in s)
            if k:
                t = max(t, done[e] + lag) + k
                tot += k
        tot += len(tiles) * KA
        end = max(end, t)
    return end, tot / NP


for n in range(1, 17):
    ends = [model(n, deal(n, more), LAG)[0] for more in range(KA + 1)]
    best = min(ends)
    print(f"n {n:2d}: the last pair ends at {model(n, deal(n), LAG)[0]}; with `more` = 0 .. 28: best {best} at "
          f"{[i for i, v in enumerate(ends) if v == best]}")
worst = 0
for n in list(range(1, min(NMAX, 64) + 1)) + list(range(80, NMAX + 1, 16)):
    d = deal(n)
    l1 = sorted(t for tiles, _ in d for t in tiles)
    ok = l1 == list(range(TA * n))
    seen = {}
    parts = [0] * TB
    for c, (_, s) in enumerate(d):
        for t, r in s:
            parts[t] += 1
            for e, (lo, hi) in enumerate(r):
                ok &= 0 <= lo <= hi <= KB
                for k in range(lo, hi):
                    ok &= (t, e, k) not in seen
                    seen[(t, e, k)] = c
    ok &= len(seen) == TB * KB * n and max(parts) <= PARTS and min(parts) >= 2     # (a tile's second part's pair adds it up)
    load = [len(tiles) * KA + sum(hi - lo for _, r in s for lo, hi in r) for tiles, s in d]
    worst = max(worst, max(parts))
    if not ok:
        bad += 1
        print(f"FAIL n {n}: parts {parts}")
    if n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32, 40, 48, 64):
        end, mean = model(n, d, LAG)
        print(f"n {n:3d}: blocks a pair {min(load)}-{max(load)}, mean {mean:.1f}; with the wait for L1 ({LAG} blocks) the last ends at "
              f"{end}; parts a tile {min(parts)}-{max(parts)}")
print(f"DECMOE CPU: {'ALL PASS' if not bad else f'{bad} FAILED'} (most parts a tile {worst})")
sys.exit(1 if bad else 0)
