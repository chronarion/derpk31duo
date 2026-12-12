"""Between forwards in a decode trace (a window's cache.py pickle): each step's verify forward is one CUDA graph (the
launch whose kernels include the 92 MegaMoE calls). Per step, the interval from that graph's last kernel to the next
verify graph's first kernel:
  groups    its kernels by launch: the other graphs (the drafter) by kernel count, eager kernels by name class; busy
            time per group (union, clipped to the interval) on any stream and on the main stream
  critical  the main stream's busy time, and during its idle time what other streams run (the longest-running kernel
            there, by class), so side-stream work on the critical path shows; the rest is the GPU idle
  timeline  one step condensed: consecutive kernels of the same name and stream as one row (STEP=n)
Also the verify graph's head (first kernel -> first MegaMoE) and tail (last MegaMoE -> its end): forward work.
   python3 -I tools/duo/between.py PKL [STEP]      (docs/between-forwards.md)"""
import collections
import pickle
import re
import statistics as S
import sys

d = pickle.load(open(sys.argv[1], "rb"))
k, rt = d["k"], d["rt"]
corr = {e[3]: e for e in rt}
by_corr = collections.defaultdict(list)
for i, e in enumerate(k):
    by_corr[e[4]].append(i)
main = collections.Counter(e[7] for e in k).most_common(1)[0][0]
CLASSES = [("lm head", r"nvjet_sm103_tst_384x8"),
           ("kda commit", r"_commit_kda_state|_compact_conv_state|_kda_recoverssm|_prepare_commit_plan|KdaCommit|commit_f32"),
           ("residency", r"merge_kernel|extract_kernel|stage_kernel|^_commit$|_mmcount"),
           ("sampling", r"_rejection|_resample|_gumbel|_logits_stats|_residual_mass|_cumulative_log_p|_prepare_dflash|"
                        r"_gather_draft|_insert_resampled|_get_num_sampled|sample|softmax|topk|argmax"),
           ("i8 gemv", r"dense_i8"), ("attention", r"flash|fmha|attn"), ("copies", r"memcpy|Memcpy|copy_"),
           ("elementwise", r"at::native"), ("norm", r"norm")]


def short(n):
    n = re.sub(r"^void ", "", n)
    n = re.sub(r"\(anonymous namespace\)::", "", n)
    n = re.sub(r"<.*", "", n)
    n = re.sub(r"\(.*", "", n)
    return n[:44]


def klass(n):
    for c, p in CLASSES:
        if re.search(p, n):
            return c
    return "other"


def union(iv):
    iv = sorted(iv)
    u = 0.0
    cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                u += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        u += ce - cs
    return u


graphs = [c for c in by_corr if c in corr and corr[c][2] == "cudaGraphLaunch"]
verify = sorted((c for c in graphs if sum(1 for i in by_corr[c] if "mega_moe" in k[i][3]) == 92),
                key=lambda c: k[min(by_corr[c])][0])
other = {c: len(by_corr[c]) for c in graphs if c not in set(verify)}
show = int(sys.argv[2]) if len(sys.argv) > 2 else -1
heads, tails, span, mbusy, idle = [], [], [], [], []
grp_any = collections.defaultdict(list)
grp_main = collections.defaultdict(list)
crit = collections.Counter()
steps = 0
for n, (g0, g1) in enumerate(zip(verify, verify[1:])):
    k0 = sorted(by_corr[g0])
    k1 = sorted(by_corr[g1])
    end0 = max(k[i][0] + k[i][1] for i in k0)
    start1 = min(k[i][0] for i in k1)
    if start1 < end0 or start1 - end0 > 20000:
        continue
    steps += 1
    mm0 = sorted((i for i in k0 if "mega_moe" in k[i][3]), key=lambda i: k[i][0])
    mm1 = sorted((i for i in k1 if "mega_moe" in k[i][3]), key=lambda i: k[i][0])
    heads.append(k[mm1[0]][0] - start1)
    tails.append(end0 - (k[mm0[-1]][0] + k[mm0[-1]][1]))
    span.append(start1 - end0)
    ev = []
    for i in range(max(0, k0[0] - 3000), k1[0] + 1):
        e = k[i]
        s, en = max(e[0], end0), min(e[0] + e[1], start1)
        if en > s and e[4] not in (g0, g1):
            g = f"graph[{other[e[4]]}]" if e[4] in other else klass(short(e[3]))
            ev.append((s, en, i, g))
    gs = collections.defaultdict(list)
    gm = collections.defaultdict(list)
    for s, en, i, g in ev:
        gs[g].append((s, en))
        if k[i][7] == main:
            gm[g].append((s, en))
    for g in set(gs) | set(grp_any):
        grp_any[g].append(union(gs.get(g, [])))
        grp_main[g].append(union(gm.get(g, [])))
    idle.append((start1 - end0) - union([(s, en) for s, en, i, g in ev]))
    mv = sorted((s, en) for s, en, i, g in ev if k[i][7] == main)
    gaps, t = [], end0
    for s, en in mv:
        if s > t:
            gaps.append((t, s))
        t = max(t, en)
    if start1 > t:
        gaps.append((t, start1))
    mbusy.append((start1 - end0) - sum(b - a for a, b in gaps))
    side = [(s, en, i, g) for s, en, i, g in ev if k[i][7] != main]
    for a, b in gaps:                         # 1 us steps: the class of the longest side kernel running then
        t = a
        while t < b:
            run = [(k[i][1], g) for s, en, i, g in side if s <= t < en]
            crit[max(run)[1] if run else "GPU idle"] += min(1.0, b - t)
            t += 1.0
    if n == show:
        print(f"step {n}: the verify graph ends at 0, the next starts at {start1 - end0:.0f} us")
        rows, cur = [], None
        for s, en, i, g in sorted(ev):
            key = (g if g.startswith("graph") else short(k[i][3]), k[i][7])
            if cur and cur[0] == key and s - cur[2] < 30:
                cur[2] = max(cur[2], en)
                cur[3] += 1
            else:
                if cur:
                    rows.append(cur)
                cur = [key, s, en, 1]
        if cur:
            rows.append(cur)
        for (nm, st), a, b, c in rows:
            print(f"   {a - end0:8.1f} -> {b - end0:8.1f} ({b - a:7.1f}) s{st:<5} x{c:<3} {nm}")
m = S.mean
print(f"{steps} steps; main stream {main}; verify graph head p50 {S.median(heads):.0f} us, tail p50 {S.median(tails):.0f} us "
      f"(forward work)")
print(f"between verify graphs: p50 {S.median(span):.0f} us, mean {m(span):.0f}; GPU idle mean {m(idle):.0f}; main stream "
      f"busy mean {m(mbusy):.0f}, idle mean {m(span) - m(mbusy):.0f}")
print("groups (union, mean us per step): any stream / main stream")
for g in sorted(grp_any, key=lambda g: -m(grp_any[g])):
    print(f"   {g:14s} {m(grp_any[g]):8.1f} {m(grp_main[g]):8.1f}")
print("the main stream's idle time, by what the other streams run then (mean us per step):")
for g, v in crit.most_common(8):
    print(f"   {g:14s} {v / steps:8.1f}")
