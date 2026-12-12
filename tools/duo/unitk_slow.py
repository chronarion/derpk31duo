"""Slow unitk calls in KDA layers (A's kernel trace of a lockstep window, the analysis pickle an/a.pkl): unitk runs
either ~6.5 us or ~19 us there (12-11: 32-60% slow by window; DSA layers < 1%). For every KDA MoE window (MegaMoE's
end -> the next MegaMoE's start) with a unitk call: features of what ran before and beside it; the mean of each
feature for slow (>= 13 us) against fast (< 11 us) calls, and the share of slow calls by each feature's quartile.
  python3 -I unitk_slow.py A.pkl"""
import collections
import pickle
import sys

import numpy as np

k = pickle.load(open(sys.argv[1], "rb"))["k"]
ts = np.array([float(e[0]) for e in k])
du = np.array([float(e[1]) for e in k])
nm = [e[3] for e in k]
st = [str(e[2]) for e in k]
gr = [str(e[5]) for e in k]
en = ts + du
mm = [i for i in range(len(nm)) if "mega_moe" in nm[i]]


def find(idx, pat):
    return [x for x in idx if pat in nm[x]]


rows = []
for a, b in zip(mm[:-1], mm[1:]):
    if ts[b] - ts[a] > 400:
        continue
    idx = list(range(a + 1, b))
    if not any("kda" in nm[x].lower() for x in idx):
        continue
    u = find(idx, "_unitk")
    m = find(idx, "_own_mask_k")
    t = find(idx, "single_group_topk")
    if not u or not t:
        continue
    m = m or t                                              # (one station: no owner mask; top-k's end instead)
    u = u[-1]
    us, ue = ts[u], en[u]
    f = {"dur": du[u], "u_start_rel_mask_end": us - en[m[-1]], "topk_dur": du[t[-1]], "mask_dur": du[m[-1]]}
    # kernels overlapping unitk's span, by short name
    ov = collections.Counter()
    for x in range(max(0, a - 30), min(len(k), b + 30)):
        if x == u:
            continue
        o = min(ue, en[x]) - max(us, ts[x])
        if o > 0.1:
            key = nm[x].replace("void ", "").replace("(anonymous namespace)::", "")[:34]
            ov[key] += o
    for key, v in ov.items():
        f["ov " + key] = v
    ld = [x for x in idx if "dense_i8_cl_kernel" in nm[x] and gr[x].startswith("[280")]
    if ld:
        f["latent_down_end - unitk_start"] = en[ld[-1]] - us
        f["latent_down_same_stream"] = float(st[ld[-1]] == st[u])
    up = find(idx, "k_up_rows")
    if up:
        f["unitk_start - k_up_rows_end"] = us - en[up[-1]]
    fin = find(idx, "band_finish")
    if fin:
        f["unitk_start - band_finish_end"] = us - en[fin[-1]]
    cm = find(range(max(0, a - 5), b), "_cutmean")
    f["cutmean_in_window"] = float(len(cm) > 0)
    if cm:
        f["unitk_start - cutmean_end"] = us - en[cm[-1]]
    gu = [x for x in idx if "cutlass_3x_gemm_fp8_blockwise" in nm[x] and gr[x].startswith("[1, 96")]
    if gu:
        f["gateup_start - unitk_start"] = ts[gu[-1]] - us
    q = [x for x in idx if "per_token_group_quant_8bit_register" in nm[x]]
    if q:
        f["quant_start - unitk_start"] = ts[q[-1]] - us
    ck = [x for x in range(a + 1, b + 20) if nm[x].startswith("k_cksum") and ts[x] >= ts[a]]
    if ck:
        f["cksum_start - unitk_start"] = ts[ck[0]] - us
    rows.append(f)
keys = sorted({key for r in rows for key in r})
slow = [r for r in rows if r["dur"] >= 13]
fast = [r for r in rows if r["dur"] < 11]
print(f"{sys.argv[1]}: {len(rows)} KDA unitk calls, slow {len(slow)} ({100 * len(slow) / len(rows):.0f}%), "
      f"fast {len(fast)}")
print(f"{'feature':44s} {'fast mean':>9s} {'slow mean':>9s}  slow share by quartile")
for key in keys:
    if key == "dur":
        continue
    va = [r.get(key, np.nan) for r in rows]
    fa = np.array([r.get(key, np.nan) for r in fast])
    sl = np.array([r.get(key, np.nan) for r in slow])
    if np.isfinite(np.array(va, dtype=float)).mean() < 0.3 and key.startswith("ov "):
        # overlap features: missing means 0
        fa = np.nan_to_num(fa); sl = np.nan_to_num(sl); va = [0.0 if np.isnan(v) else v for v in va]
    va = np.array(va, dtype=float)
    okm = np.isfinite(va)
    if okm.sum() < 50:
        continue
    isslow = np.array([r["dur"] >= 13 for r in rows], dtype=float)
    qs = np.quantile(va[okm], [0.25, 0.5, 0.75])
    parts = []
    lo = -np.inf
    for hi in list(qs) + [np.inf]:
        sel = okm & (va > lo) & (va <= hi)
        parts.append(f"{isslow[sel].mean():.2f}" if sel.sum() >= 20 else "  - ")
        lo = hi
    fm = np.nanmean(fa) if len(fa) else np.nan
    sm = np.nanmean(sl) if len(sl) else np.nan
    print(f"{key[:44]:44s} {fm:9.2f} {sm:9.2f}  {' '.join(parts)}")
