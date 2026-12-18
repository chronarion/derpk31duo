"""Round 24 item 4(a): which read-ahead list holds most of a band call's records, counted on recorded routes (CPU only).

Between two layers' calls the RTX reads up to 12 records into its L2 (K31_BAND_AHEAD=12, rtxband_svc.cu's ACT_AHEAD):
today the records that the next layer's last calls used, the last step's first (heaviest first), then the three steps
before, interleaved by rank. This replays one station's band calls on a runner pass's routes (route.pt: ids int16 and w
float16 [93, N * T, 16], the official model's own picks on generated text) and counts, for each candidate list, the share
of a call's band experts that were on the list before the call (the same count as the service's ahead_hits / ahead_all).

The station's calls: decode steps of R rows (5: C1's four drafts; 8: copy drafts) walk each sequence from START; a step
keeps a of its drafts with P(a >= k) = ACC[k - 1] (P15's C1 chain: 0.69 0.45 0.28 0.15) and the next step starts a + 1
tokens later. ROWS=text: every row reads the text's picks at its position (the rejected drafts' picks taken as the
text's: an upper bound on step-to-step reuse); ROWS=proxy: rows past the kept drafts read the picks of a far position
of the same sequence (+509 tokens: other tokens, other context; a lower bound). A call is the station's own picks (the
owner hash of k31_engine/owner.py, split 0.5) whose expert is in its band, distinct, by largest weight (ties: lower id),
at most 16 (band.plan). The band: rank-pass1-own-B.json's experts after the layer's resident rows (hbm-map-duo.json),
as many as band-map-k2.json gives (sidecar.py's map at start-up); MAP=dynamic moves them as the residency does, roughly:
per layer a decayed score (squared weights, half-life HL steps), PROMOTE promotions a step (a credit) of the best-scored
band or other expert into the rows against the weakest row, a promoted band expert's slot going to the evicted one.

Lists (BUDGET records, 12 by default; the call's experts it holds / the call's experts):
  today     the kernel's order exactly: the last step's call by rank, then steps -2 .. -4 interleaved by rank
  last2     the last two steps' calls: experts in both first, then by rank in the newer
  decay     score sum_k g^(k-1) [e in call(s - k)] over the last 8 steps (g = 0.6), ties by rank in the newest call
  follow    sum over the previous layer's band call this step (what the RTX already has) of P(e among the station's own
            picks at L | f in the band call at L - 1), a fixed table from the other half of the sequences (two folds),
            over the layer's band experts
  follow_own  the same keyed by all of the station's own picks at L - 1 (the GB300 would have to send them)
  follow_all  keyed by every pick at L - 1 (both stations')
  union     decay's score + follow's (each scaled to its largest); union_own likewise with follow_own
  follow_online  follow's table learned by the RTX alone from its own calls: per sequence, counts over its earlier
            steps only (no host table, no expert ids: the band calls' slots); union_online = decay + it
  prior     the layer's most picked band experts (the static table alone: a floor)
Layer 1's previous layer is layer 92 of the step before. Recall by layer group (1-35, 36-92) and by call size.

    python3 -I ahead_count.py --route /data/route.pt --rank rank-pass1-own-B.json --hbm-map hbm-map-duo.json
        --band-map band-map-k2.json [--rows 5] [--rows-mode text|proxy] [--map static|dynamic] [--budgets 8,12,16]
        [--start 256] [--acc 0.69,0.45,0.28,0.15] [--station 1] [--seqs 32] [--promote 0.1 --hl 32] [--json OUT]
"""
import argparse
import json
import struct
import sys
import time
import zipfile

import numpy as np

E = 896
K = 16
MAXE = 16
SEED = 0x5EEDD0E5


def mix32(x):
    x = np.asarray(x, dtype=np.uint64) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def owners(layers, split=0.5):
    """[93, 896] int8: 0 station A, 1 station B (owner.py with N = 2 and one threshold for every layer)."""
    o = np.zeros((93, E), np.int8)
    e = np.arange(E, dtype=np.uint64)
    for L in layers:
        u = mix32((np.uint64(L) << np.uint64(10) | e) ^ np.uint64(SEED))
        o[L] = (u >= np.uint64(int(split * 4096) << 20)).astype(np.int8)
    return o


def route_arrays(path):
    """ids int16 and w float16 [93, N * T, 16] as read-only memory maps of route.pt's two storages, and (N, T)."""
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pre = [n for n in names if n.endswith("data/0")][0][:-1]
    offs = []
    with open(path, "rb") as f:
        for nm in (pre + "0", pre + "1"):
            zi = z.getinfo(nm)
            assert zi.compress_type == 0, "route.pt's storages are stored, not compressed"
            f.seek(zi.header_offset)
            h = f.read(30)
            n, m = struct.unpack("<HH", h[26:30])
            offs.append((zi.header_offset + 30 + n + m, zi.file_size))
    ids = np.memmap(path, dtype=np.int16, mode="r", offset=offs[0][0], shape=(offs[0][1] // 2,))
    w = np.memmap(path, dtype=np.float16, mode="r", offset=offs[1][0], shape=(offs[1][1] // 2,))
    tok = ids.shape[0] // (93 * K)
    return ids.reshape(93, tok, K), w.reshape(93, tok, K), tok


def walk(n_seq, T, R, start, acc, rows_mode, seed):
    """The decode steps: per step its sequence, its R rows' token indices (global) and its kept drafts."""
    seqs, rows, kept = [], [], []
    span = T - start - R
    for q in range(n_seq):
        rng = np.random.default_rng(seed + q)
        p = start
        while p + R <= T:
            a = int(np.sum(rng.random() < np.asarray(acc[:R - 1])))
            pos = p + np.arange(R)
            if rows_mode == "proxy":
                far = start + (pos - start + 509) % span
                pos = np.where(np.arange(R) <= a, pos, far)
            seqs.append(q)
            rows.append(q * T + pos)
            kept.append(a)
            p += a + 1
    return np.asarray(seqs), np.asarray(rows), np.asarray(kept)


def static_sets(rank, hbm, band, own, layers):
    """Per layer: bool [896] of the station's resident rows and of its band (own experts only)."""
    rows_m = np.zeros((93, E), bool)
    band_m = np.zeros((93, E), bool)
    for L in layers:
        r = [int(e) for e in rank[str(L)]]
        h, c = int(hbm[str(L)]), int(band[str(L)])
        rr = np.asarray(r[:h])
        bb = np.asarray(r[h:h + c])
        rows_m[L, rr[own[L, rr] == 1]] = True
        band_m[L, bb[own[L, bb] == 1]] = True
    return rows_m, band_m


def step_weights(ids_L, w_L, rows):
    """[n_steps, 896] float32: each expert's largest weight over the step's rows (0: not picked)."""
    n, R = rows.shape
    I = ids_L[rows.reshape(-1)].astype(np.int64).reshape(n, R * K)
    W = w_L[rows.reshape(-1)].astype(np.float32).reshape(n, R * K)
    out = np.zeros((n, E), np.float32)
    np.maximum.at(out, (np.repeat(np.arange(n), R * K), I.reshape(-1)), W.reshape(-1))
    return out, I, W


def calls_from(Wmax, member):
    """The calls: [n, 16] expert ids by weight (ties: lower id), -1 padded, and their bool [n, 896] membership."""
    Wb = np.where(member, Wmax, 0.0).astype(np.float32)
    key = np.where(Wb > 0, -Wb.astype(np.float64) + np.arange(E)[None, :] * 1e-9, np.inf)
    top = np.argpartition(key, MAXE, axis=1)[:, :MAXE]
    kt = np.take_along_axis(key, top, axis=1)
    o = np.argsort(kt, axis=1, kind="stable")
    lst = np.take_along_axis(top, o, axis=1)
    lst = np.where(np.take_along_axis(kt, o, axis=1) < np.inf, lst, -1)
    C = np.zeros_like(member)
    n = Wb.shape[0]
    ok = lst >= 0
    C[np.repeat(np.arange(n), MAXE)[ok.reshape(-1)], lst[ok]] = True
    return lst, C




def dynamic_member(rows0, band0, mine, Wsq, steps_of, promote, hl):
    """MAP=dynamic for one layer: [n_steps, 896] bool, the band before each step's call. Per sequence from the static
    start: scores decay (half-life hl steps) and add the step's squared weights (after its call); `promote` promotions a
    step (a credit) of the best-scored own expert outside the rows against the weakest row, if it scores more; a
    promoted band expert's slot goes to the evicted row (the residency's band swap), another one's eviction leaves the
    band as it is."""
    d = 0.5 ** (1.0 / hl)
    B_ = np.zeros(Wsq.shape, bool)
    for idx in steps_of:
        rm, bm = rows0.copy(), band0.copy()
        score = np.zeros(E)
        credit = 0.0
        for s in idx:
            B_[s] = bm
            score = score * d + Wsq[s]
            credit += promote
            while credit >= 1.0:
                credit -= 1.0
                cand = np.where(mine & ~rm, score, -1.0)
                c = int(np.argmax(cand))
                vic = np.where(rm, score, np.inf)
                v = int(np.argmin(vic))
                if cand[c] <= vic[v]:
                    break
                rm[c], rm[v] = True, False
                if bm[c]:
                    bm[c], bm[v] = False, True
    return B_


COLS = {"cols": None}                                     # (the columns a list can take: the layer's own experts)


def topk_mask(score, valid, budget, tiebreak):
    """bool [n, 896]: the budget best-scored valid experts per row (ties: tiebreak, larger first); score <= 0 never.
    Only the columns COLS["cols"] are looked at (every valid expert is among them)."""
    cols = COLS["cols"] if COLS["cols"] is not None else np.arange(E)
    s = np.where(valid[:, cols] & (score[:, cols] > 0), score[:, cols].astype(np.float64) + tiebreak[:, cols], -np.inf)
    k = min(budget, len(cols) - 1)
    top = np.argpartition(-s, k, axis=1)[:, :k]
    m = np.zeros((s.shape[0], E), bool)
    n = s.shape[0]
    ok = np.take_along_axis(s, top, axis=1) > -np.inf
    m[np.repeat(np.arange(n), k)[ok.reshape(-1)], cols[top[ok]]] = True
    return m


def today_mask(hist_lists, budget):
    """The kernel's list (rtxband_svc.cu ACT_AHEAD at one call a layer a step): hist_lists [4][n, 16] for steps -1 ..
    -4 (-1 padded); part 0 the last step's call by rank, part 1 steps -2 .. -4 interleaved by rank; first budget kept."""
    n = hist_lists[0].shape[0]
    order = [hist_lists[0][:, r] for r in range(MAXE)]
    for r in range(MAXE):
        for k in (1, 2, 3):
            order.append(hist_lists[k][:, r])
    m = np.zeros((n, E), bool)
    cnt = np.zeros(n, np.int64)
    ar = np.arange(n)
    for x in order:
        new = (x >= 0) & (cnt < budget)
        new[new] &= ~m[ar[new], x[new]]
        m[ar[new], x[new]] = True
        cnt += new
    return m


def shifted(a, seqs, k, fill):
    """a[s - k] within the same sequence (fill where the step has fewer than k steps before it)."""
    out = np.empty_like(a)
    out[...] = fill
    if k < len(a):
        same = seqs[k:] == seqs[:-k]
        out[k:][same] = a[:-k][same]
    return out


NAMES = ["today", "last2", "decay", "follow", "follow_own", "follow_all", "union", "union_own", "follow_online",
         "union_online", "prior"]
SIZES = (("1-5", 1, 5), ("6-8", 6, 8), ("9-11", 9, 11), ("12+", 12, 99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", required=True)
    ap.add_argument("--rank", required=True)
    ap.add_argument("--hbm-map", required=True)
    ap.add_argument("--band-map", required=True)
    ap.add_argument("--station", type=int, default=1)
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--rows-mode", default="text", choices=["text", "proxy"])
    ap.add_argument("--map", default="static", choices=["static", "dynamic"])
    ap.add_argument("--promote", type=float, default=0.1)
    ap.add_argument("--hl", type=float, default=32.0)
    ap.add_argument("--budgets", default="8,12,16")
    ap.add_argument("--start", type=int, default=256)
    ap.add_argument("--acc", default="0.69,0.45,0.28,0.15,0.10,0.06,0.04")
    ap.add_argument("--seqs", type=int, default=0)
    ap.add_argument("--layers", default="1-92", help="a range of MoE layers to count (the keys still read L - 1)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", default="")
    ap.add_argument("--dump", default="", help="write one sequence's band calls for the GPU test instead of counting")
    ap.add_argument("--dump-layers", default="45-52")
    ap.add_argument("--dump-seq", type=int, default=0)
    ap.add_argument("--dump-steps", type=int, default=600)
    a = ap.parse_args()
    t0 = time.time()
    ids, w, tok = route_arrays(a.route)
    T = 2048
    assert tok % T == 0
    n_seq = tok // T if not a.seqs else min(a.seqs, tok // T)
    layers = list(range(1, 93))
    lo, hi = (int(v) for v in a.layers.split("-"))
    count_layers = [L for L in layers if lo <= L <= hi]
    own = (owners(layers) == a.station).astype(np.int8)
    rank = json.load(open(a.rank))["layers"]
    hb = json.load(open(a.hbm_map))
    hbm = hb.get("layers", hb)
    bmap = json.load(open(a.band_map))
    band = bmap.get("layers", bmap)
    for L in (1, 45, 92):                                 # the rank file lists the station's own experts first
        r = [int(e) for e in rank[str(L)]]
        n_own = int(own[L].sum())
        assert all(own[L, e] == 1 for e in r[:n_own]), f"layer {L}: the rank file's first {n_own} are not all own"
    rows_m, band_m = static_sets(rank, hbm, band, own, layers)
    acc = [float(v) for v in a.acc.split(",")]
    assert len(acc) >= a.rows - 1
    seqs, rows, kept = walk(n_seq, T, a.rows, a.start, acc, a.rows_mode, a.seed)
    n = len(seqs)
    steps_of = [np.nonzero(seqs == q)[0] for q in range(n_seq)]
    budgets = [int(v) for v in a.budgets.split(",")]
    fold = (seqs % 2).astype(np.int64)                    # two folds by sequence for the fixed tables
    if a.dump:                                            # (sidecar/tests/test_ahead_mode.py's trace: static map)
        d0, d1 = (int(v) for v in a.dump_layers.split("-"))
        idx = steps_of[a.dump_seq][:a.dump_steps]
        R, NL = a.rows, d1 - d0 + 1
        ex = np.full((len(idx), NL, MAXE), -1, np.int16)
        wt = np.zeros((len(idx), NL, R, MAXE), np.float32)
        for li, L in enumerate(range(d0, d1 + 1)):
            Wm, I, Wt = step_weights(ids[L], w[L], rows[idx])
            lst, _ = calls_from(Wm, np.broadcast_to(band_m[L], Wm.shape))
            ex[:, li] = lst
            I, Wt = I.reshape(len(idx), R, K), Wt.reshape(len(idx), R, K)
            for j in range(MAXE):                         # the call's expert j: its weight in each row (0: not picked)
                e = lst[:, j]
                wt[:, li, :, j] = np.where(I == e[:, None, None], Wt, 0.0).max(axis=2) * (e >= 0)[:, None]
        np.savez(a.dump, experts=ex, weights=wt, layers=np.arange(d0, d1 + 1), rows=R, kept=kept[idx], seq=a.dump_seq)
        print(f"AHEAD DUMP: {a.dump}: sequence {a.dump_seq}, {len(idx)} steps of {R} rows, layers {d0}-{d1}: "
              f"{(ex >= 0).sum(axis=2).mean():.2f} band experts a call, {int(((ex >= 0).sum(axis=2) == 0).sum())} empty calls, "
              f"{sum(len(np.unique(ex[:, li][ex[:, li] >= 0])) for li in range(NL))} distinct experts", flush=True)
        return
    print(f"AHEAD COUNT: {a.route}; station {'AB'[a.station]}; {n_seq} sequences, {n} steps of {a.rows} rows "
          f"({1 + kept.mean():.2f} tokens a step), rows {a.rows_mode}, map {a.map}"
          + (f" (promote {a.promote:g} a step, half-life {a.hl:g})" if a.map == "dynamic" else "")
          + f"; band {int(band_m.sum())} experts, rows {int(rows_m.sum())}; budgets {budgets}; layers {a.layers}", flush=True)

    def layer_sets(L):
        """The station's band calls at layer L ([n, 16] list, bool [n, 896]), own picks and all picks, its band."""
        Wm, I, Wt = step_weights(ids[L], w[L], rows)
        mine = own[L] == 1
        if a.map == "dynamic":
            sq = np.zeros((n, E), np.float32)
            np.add.at(sq, (np.repeat(np.arange(n), I.shape[1]), I.reshape(-1)), (Wt * Wt).reshape(-1))
            member = dynamic_member(rows_m[L], band_m[L], mine, np.where(mine[None, :], sq, 0.0), steps_of, a.promote,
                                    a.hl)
        else:
            member = np.broadcast_to(band_m[L], (n, E))
        lst, C = calls_from(Wm, member)
        return dict(lst=lst, C=C, Own=(Wm > 0) & mine[None, :], All=Wm > 0, member=member)

    tot = {(nm, b, g): [0, 0] for nm in NAMES for b in budgets for g in ("all", "1-35", "36-92")}
    bysize = {(nm, b, z[0]): [0, 0] for nm in NAMES for b in budgets for z in SIZES}
    ncalls = {"all": 0, "1-35": 0, "36-92": 0}
    nexp = {"all": 0, "1-35": 0, "36-92": 0}
    g8 = 0.6 ** np.arange(8)
    last = layer_sets(92)                                 # layer 1's previous layer: layer 92 of the step before
    prev = {k: shifted(last[k], seqs, 1, -1 if k == "lst" else False) for k in ("lst", "C", "Own", "All")}
    for L in layers:
        cur = last if L == 92 else layer_sets(L)
        if L in count_layers:
            C, lst, valid = cur["C"], cur["lst"], cur["member"]
            COLS["cols"] = np.nonzero(band_m[L] if a.map == "static" else own[L] == 1)[0]
            size = C.sum(axis=1)
            live = size > 0
            grp = "1-35" if L <= 35 else "36-92"
            hist = [shifted(lst, seqs, k, -1) for k in (1, 2, 3, 4)]
            histC = [shifted(C, seqs, k, False) for k in range(1, 9)]
            rk = np.zeros((n, E))                         # tie-break: rank in the newest earlier call that has it
            for k in range(3, -1, -1):
                hk = hist[k]
                ok = hk >= 0
                r_idx = np.repeat(np.arange(n), MAXE)[ok.reshape(-1)]
                rk[r_idx, hk[ok]] = 1e-6 * (MAXE - np.tile(np.arange(MAXE), n)[ok.reshape(-1)]) / MAXE
            dec = sum(g8[k] * histC[k] for k in range(8)).astype(np.float32)
            two = (2.0 * histC[0] + 1.0 * histC[1]).astype(np.float32)
            fol = {}
            for nm, Kx in (("follow", prev["C"]), ("follow_own", prev["Own"]), ("follow_all", prev["All"])):
                S = np.zeros((n, E), np.float32)          # P(e in own picks at L | f in the key at L - 1), other fold
                for f in (0, 1):
                    tr = fold != f
                    Kt = Kx[tr].astype(np.float32)
                    tab = (Kt.T @ cur["Own"][tr].astype(np.float32)) / np.maximum(Kt.sum(axis=0), 1.0)[:, None]
                    te = fold == f
                    S[te] = Kx[te].astype(np.float32) @ tab
                fol[nm] = S
            # online: what the RTX could learn alone from its own calls, per sequence from its earlier steps only
            # (P(e in the band call at L | f in the band call at L - 1), counts of steps s' < s)
            S = np.zeros((n, E), np.float32)
            for idx in steps_of:
                Kq = prev["C"][idx].astype(np.float32)      # [m, 896]
                Cq = C[idx].astype(np.float32)
                cnt = np.cumsum(Kq, axis=0) - Kq            # f's count over the steps before s
                M = (Kq / np.maximum(cnt, 1.0)) @ Kq.T      # [m, m]: sum_f K(s, f) K(s', f) / cnt_s(f)
                M = np.tril(M, -1)                          # s' < s only
                S[idx] = M @ Cq
            fol["follow_online"] = S
            pri = np.zeros((n, E), np.float32)
            for f in (0, 1):
                pri[fold == f] = cur["Own"][fold != f].mean(axis=0)[None, :]

            def scaled(x):
                m = np.where(valid, x, 0.0).max(axis=1, keepdims=True)
                return x / np.maximum(m, 1e-12)
            for b in budgets:
                masks = {
                    "today": today_mask(hist, b),
                    "last2": topk_mask(two, valid, b, rk),
                    "decay": topk_mask(dec, valid, b, rk),
                    "follow": topk_mask(fol["follow"], valid, b, rk),
                    "follow_own": topk_mask(fol["follow_own"], valid, b, rk),
                    "follow_all": topk_mask(fol["follow_all"], valid, b, rk),
                    "union": topk_mask(scaled(dec) + scaled(fol["follow"]), valid, b, rk),
                    "union_own": topk_mask(scaled(dec) + scaled(fol["follow_own"]), valid, b, rk),
                    "follow_online": topk_mask(fol["follow_online"], valid, b, rk),
                    "union_online": topk_mask(scaled(dec) + scaled(fol["follow_online"]), valid, b, rk),
                    "prior": topk_mask(pri, valid, b, rk),
                }
                for nm, m in masks.items():
                    hit = (m & C).sum(axis=1)
                    for g in ("all", grp):
                        tot[(nm, b, g)][0] += int(hit[live].sum())
                        tot[(nm, b, g)][1] += int(size[live].sum())
                    for z, zlo, zhi in SIZES:
                        sel = (size >= zlo) & (size <= zhi)
                        bysize[(nm, b, z)][0] += int(hit[sel].sum())
                        bysize[(nm, b, z)][1] += int(size[sel].sum())
            for g in ("all", grp):
                ncalls[g] += int(live.sum())
                nexp[g] += int(size[live].sum())
        prev = {k: cur[k] for k in ("lst", "C", "Own", "All")}
        if L % 23 == 0:
            print(f"  layer {L} done at {time.time() - t0:.0f} s", flush=True)
    print(f"AHEAD COUNT calls: {ncalls['all']} with band experts, {nexp['all'] / max(1, ncalls['all']):.2f} band experts "
          f"a call (layers 1-35 {nexp['1-35'] / max(1, ncalls['1-35']):.2f}, 36-92 "
          f"{nexp['36-92'] / max(1, ncalls['36-92']):.2f})", flush=True)
    out = {"args": vars(a), "steps": n, "tokens_a_step": float(1 + kept.mean()), "calls": ncalls,
           "band_experts_a_call": nexp["all"] / max(1, ncalls["all"]), "recall": {}, "by_size": {}}
    for b in budgets:
        h0 = tot[("today", b, "all")][0]
        for nm in NAMES:
            h, t = tot[(nm, b, "all")]
            h1, t1 = tot[(nm, b, "1-35")]
            h2, t2 = tot[(nm, b, "36-92")]
            zs = " ".join(f"{z} {bysize[(nm, b, z)][0] / max(1, bysize[(nm, b, z)][1]):.3f}" for z, _, _ in SIZES)
            d = (h - h0) / max(1, ncalls["all"])
            print(f"AHEAD COUNT budget {b:2d} {nm:>10}: recall {h / max(1, t):.3f} (layers 1-35 {h1 / max(1, t1):.3f}, "
                  f"36-92 {h2 / max(1, t2):.3f}); {h / max(1, ncalls['all']):.2f} records a call on the list ({d:+.2f} "
                  f"against today: {3.8 * d:+.1f} us a record-bound call at 5.9 against 2.1 us a record); by call size "
                  f"{zs}", flush=True)
            out["recall"][f"{nm}@{b}"] = {"all": h / max(1, t), "1-35": h1 / max(1, t1), "36-92": h2 / max(1, t2),
                                         "hits_a_call": h / max(1, ncalls["all"])}
            out["by_size"][f"{nm}@{b}"] = {z: bysize[(nm, b, z)][0] / max(1, bysize[(nm, b, z)][1]) for z, _, _ in SIZES}
    print(f"AHEAD COUNT done in {time.time() - t0:.0f} s", flush=True)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
