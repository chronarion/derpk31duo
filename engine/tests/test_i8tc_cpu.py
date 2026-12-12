"""K31_I8_TC on a CPU: how i8tc.cu cuts a weight's stages into 76 pairs' pieces: every stage once, no pair across more than two
tiles, pair_of's answers, the parts' slots unique and inside the scratch, the tiles' adders.
Usage: test_i8tc_cpu.py [libi8tc.so]"""
import ctypes
import os
import sys

LIB = sys.argv[1] if len(sys.argv) > 1 else "/engine/band/libi8tc.so"
if not os.path.exists(LIB):
    print(f"I8TC CPU: SKIPPED ({LIB} is not built: bash build.sh)")
    sys.exit(0)
so = ctypes.CDLL(LIB)
so.i8tc_scratch.restype = ctypes.c_longlong
NP, bad = 76, 0
for N, K in ((3584, 7168), (7168, 3584), (7168, 6144), (12288, 7168), (6144, 7168), (3072, 7168), (7168, 12288), (2112 // 64 * 64, 7168),
             (18432, 1536), (7168, 3072), (896, 7168)):
    ks, tiles = K // 64, (N + 255) // 256
    S, two = ks * tiles, (ctypes.c_int * 2)()
    edges, ok, most, parts = [], True, 0, {}
    for c in range(NP):
        so.i8tc_share(N, K, c, two)
        edges.append((two[0], two[1]))
    ok &= edges[0][0] == 0 and edges[-1][1] == S and all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
    slots = set()
    for c, (a, b) in enumerate(edges):
        ok &= b > a
        most = max(most, b - a)
        ts = sorted({u // ks for u in range(a, b)})
        ok &= len(ts) <= 2
        for t in ts:
            parts.setdefault(t, []).append(c)
            slot = c + t
            ok &= slot not in slots and slot < NP + tiles
            slots.add(slot)
        ok &= all(so.i8tc_pair(N, K, u) == c for u in (a, (a + b) // 2, b - 1))
    for t, cs in parts.items():
        ok &= cs == list(range(cs[0], cs[0] + len(cs)))
        ok &= so.i8tc_pair(N, K, t * ks) == cs[0] and so.i8tc_pair(N, K, (t + 1) * ks - 1) == cs[-1]
    ok &= so.i8tc_scratch(N) >= 2 * (NP + tiles) * 128 * 11 * 16 and so.i8tc_cells(N, K) == sum(map(len, parts.values()))
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {N} x {K}: {tiles} tiles, {min(b - a for a, b in edges)}-{most} stages a pair, parts a tile "
          f"{min(map(len, parts.values()))}-{max(map(len, parts.values()))}; ring {[so.i8tc_ring(N, K, T, 16, 0) for T in (8, 16, 24, 32)]} at 8, 16, 24, 32 rows")
print("I8TC CPU:", "ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
