"""Per-layer receive times of the lockstep from one station's cached trace (fcode/cache.py's pickle: kernels as (ts us,
dur us, tid, name, ...)). Decode forwards are the runs of 92 MegaMoE launches (as fcode/step.py splits them); within
a forward, the k_x_recv launches between MegaMoE j and MegaMoE j + 1 are layer j's (a receive's time is its wait for
the peer plus its sum). Per layer: p50 / p90 / max over the forwards, and a forward's summed receive time; the same for
k_x_send. Standard library only.
   python3 -I lsrecv.py a.pkl"""
import collections
import pickle
import sys


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def main() -> int:
    k = pickle.load(open(sys.argv[1], "rb"))["k"]
    k = sorted(k, key=lambda e: e[0])
    mm = [i for i, e in enumerate(k) if "mega_moe" in e[3]]
    if not mm:
        print("no MegaMoE launches in the trace")
        return 1
    fw, cur = [], [mm[0]]
    for a, b in zip(mm, mm[1:]):
        if k[b][0] - (k[a][0] + k[a][1]) > 2000:
            fw.append(cur)
            cur = [b]
        else:
            cur.append(b)
    fw.append(cur)
    dec = [f for f in fw if len(f) == 92]
    print(f"forwards: {len(fw)}, of them decode-size (92 MegaMoE launches): {len(dec)}")
    rows = {"k_x_recv": collections.defaultdict(list), "k_x_send": collections.defaultdict(list)}
    sums = {"k_x_recv": [], "k_x_send": []}
    for f in dec:
        bounds = [k[i][0] for i in f] + [k[f[-1]][0] + 1e9]
        per = {n: collections.defaultdict(float) for n in rows}
        lo, j = f[0], 0
        for i in range(lo, len(k)):
            e = k[i]
            if e[0] >= bounds[-1] or (j == 91 and i > f[-1] and "mega_moe" in e[3]):
                break
            while j < 91 and e[0] >= bounds[j + 1]:
                j += 1
            for n in rows:
                if n in e[3]:
                    per[n][j] += e[1]
        for n in rows:
            for jj, v in per[n].items():
                rows[n][jj].append(v)
            sums[n].append(sum(per[n].values()))
    for n in rows:
        print(f"{n}: a forward's sum p50 {q(sums[n], 0.5):.1f} / p90 {q(sums[n], 0.9):.1f} us")
    print("layer   k_x_recv us p50 / p90 / max      k_x_send us p50 / p90")
    for j in range(92):
        r, s = rows["k_x_recv"].get(j, []), rows["k_x_send"].get(j, [])
        if r or s:
            print(f"{j:5d}   {q(r, 0.5):7.1f} / {q(r, 0.9):7.1f} / {max(r, default=float('nan')):7.1f}      "
                  f"{q(s, 0.5):6.1f} / {q(s, 0.9):6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
