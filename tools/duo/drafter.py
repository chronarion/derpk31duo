"""The drafter graph of a decode trace (a window's cache.py pickle): between one verify graph's end and the next's
start, the one large non-verify graph (the drafter's); per step its span, busy time and gaps, its kernels by name
(mean us per step), and one step's timeline.  python3 -I tools/duo/drafter.py PKL [STEP]"""
import collections
import pickle
import statistics as S
import sys

d = pickle.load(open(sys.argv[1], "rb"))
k, rt = d["k"], d["rt"]
corr = {e[3]: e for e in rt}
by = collections.defaultdict(list)
for i, e in enumerate(k):
    by[e[4]].append(i)
graphs = [c for c in by if c in corr and corr[c][2] == "cudaGraphLaunch"]
verify = sorted((c for c in graphs if sum(1 for i in by[c] if "mega_moe" in k[i][3]) == 92),
                key=lambda c: k[min(by[c])][0])
vs = set(verify)
drafts = [c for c in graphs if c not in vs and len(by[c]) >= 100]
drafts = sorted(drafts, key=lambda c: k[min(by[c])][0])
acc = collections.defaultdict(float)
cnt = collections.Counter()
spans, busy = [], []
for c in drafts:
    idx = sorted(by[c], key=lambda i: k[i][0])
    t0 = k[idx[0]][0]
    t1 = max(k[i][0] + k[i][1] for i in idx)
    spans.append(t1 - t0)
    iv = sorted((k[i][0], k[i][0] + k[i][1]) for i in idx)
    b, cs, ce = 0.0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                b += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    b += ce - cs
    busy.append(b)
    for i in idx:
        n = k[i][3].replace("void ", "").replace("(anonymous namespace)::", "")[:60]
        acc[n] += k[i][1]
        cnt[n] += 1
n = len(drafts)
print(f"{n} drafter graphs of {len(by[drafts[0]])}-{len(by[drafts[-1]])} kernels; span p50 {S.median(spans):.0f} us, "
      f"busy p50 {S.median(busy):.0f} us")
for name, v in sorted(acc.items(), key=lambda x: -x[1])[:22]:
    print(f"  {v / n:7.1f} us {cnt[name] / n:5.1f}x  {name}")
show = int(sys.argv[2]) if len(sys.argv) > 2 else n // 2
c = drafts[show]
idx = sorted(by[c], key=lambda i: k[i][0])
t0 = k[idx[0]][0]
print(f"-- drafter graph {show}")
for i in idx:
    print(f"  +{k[i][0] - t0:7.1f} {k[i][1]:6.1f}  s{str(k[i][2])[-5:]:>5}  {k[i][3][:80]}")
