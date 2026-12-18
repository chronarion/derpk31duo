"""Rows by confidence, stage 1, replayed on window DRD's dump (design review 24, first measurement #4; window log ROWS1).

Window DRD (12-15) dumped, for every drafted row of one conversation at temperature 1 (4 drafts a step, 1.5's settings),
the drafter's q and the target's p (tools/draftshape/drd.py on duo-16draft reduces it). Here every held-out step is
priced twice:
  - at 5 rows: its 4 recorded drafts;
  - at 8 rows: the same 4 and 3 more (drafts 5-7), which the dump does not have. As round 24 modelled them, they follow
    the dump's own 3 -> 4 transition of the overlap: draft 5 is a training prompt's 4th row whose 3rd row's overlap sat in
    the bin of this step's 4th, and so on. The rows are taken whole (the drafted token's log p - log q and the row's p
    and q over its candidates), so block verification can price them at the extended path's running ratio.
Both by block verification (drd.py's block, as csrc/verify1.cu verifies: expected kept drafts on the recorded path) and
by the token-level chain (round 24's figures).

Then the rows rules are replayed over each request's steps in order, at a 17.94 ms 5-row step:
  every8    every step at 8 rows
  r24hist   round 24's history rule: 8 rows after two full steps in a row (t-2, t-3); its weights as round 24's dyn9:
            the chance that both were full as 5-row steps, no drafter cost on other steps
  r24est    round 24's estimate rule: 8 rows when the survival estimate of step t-2's drafts is 0.5 or more (16 bins of
            H = -log q_max a position, fitted on the training prompts: the stand-in for DSpark's confidence head)
  histV1    the form the engine builds (drafts.py, K31_DRAFTS_HIST): one state a request, "the last verified step the
            scheduler has seen was full", read by the drafter's count at schedule(t-1) (outputs through t-3 known) and
            by the trim at schedule(t) (through t-2): 8 rows after t-2 and t-3 full; the drafter drafts 7 and is trimmed
            back to 4 when t-3 was full and t-2 was not (its 7 positions' cost paid, its rows not)
  histV2    the same without the trim: 8 rows after t-3 and t-4 full, the drafter at 7 only for those steps
  estV1     the estimate rule built the same way: the drafter at 7 when step t-2's drafts' estimate >= theta (read back
            with step t-3's output), kept when step t-1's drafts' estimate >= theta too (read back with t-2's)
"full": every draft of the step kept (F=all), or at least 4 (F=4); a step's fullness is drawn from block verification's
(or the chain's) own chances, REPS times over the history (fixed seed). Costs: an 8-row step's extra ms all in, and the
part of it that is the drafter's 7 positions (paid by histV1's trimmed steps too): as served in 1.8 / 1.9 (+3.75, 0.40:
vLLM's loop drafts 7) and with A'' (+3.0, 0.04: the 7-position candidates).

  python3 -I rowsreplay.py drd REDUCED.npz [--out OUT.json]   the replay (DRD's dump; needs drd.py: DRD_DIR)
  python3 -I rowsreplay.py split REDUCED.npz [--forced]       per-step outcomes split by the step before (DS7's proxy;
                                                              --forced: window DRC's dump, sessions for kinds)
  python3 -I rowsreplay.py selftest                           the arithmetic on small synthetic cases
(numpy; DRD_DIR = the folder of duo-16draft's tools/draftshape/drd.py, for its HB edges, kind_of and the block check)"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

STEP_MS = 17.94                      # the U cell's C1 step (round 24, U18)
COSTS = {"served": (3.75, 0.40), "A2": (3.0, 0.04),     # (an 8-row step's extra ms all in, its drafter's 7 positions' part):
         "served_hi": (3.75, 0.60), "A2min": (3.1, 0.12)}  # (sensitivity: a dearer drafter at 7; A'' by k_step a position)
E_BINS = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])   # the overlap's transition bins
NBH = 16                             # H's quantile bins a position (the survival estimate)
HB = np.arange(-8.0, 8.0001, 0.25)   # drd.py's histogram edges of r = log q - log p (the rest of a row's candidates)
LO = np.concatenate([[-1e9], HB])
HI = np.concatenate([HB, [1e9]])
_T0 = time.time()


def say(*a):
    print(f"[{time.time() - _T0:7.1f}s]", *a, flush=True)


def drd_mod():
    d = os.environ.get("DRD_DIR", "")
    if d and d not in sys.path:
        sys.path.insert(0, d)
    import drd  # noqa: E402
    if not np.allclose(drd.HB, HB):
        raise SystemExit("drd.py's histogram edges differ from this file's")
    return drd


def kind_of(tag: str):
    """drd.py's split and kind of a request's tag; window DRC's sessions (k31g1-drc<s>a<n>-...) as kind s<s>."""
    m = re.match(r"^drtr([a-z]+)\d+$", tag)
    if m:
        return "train", m.group(1)
    if re.match(r"^drt15\d+r\d+$", tag):
        return "held", "t15"
    m = re.match(r"^drev([a-z]+)\d+$", tag)
    if m:
        return "held", m.group(1)
    m = re.match(r"^k31g\d+-drc(\d+)a\d+", tag)
    if m:
        return "held", "s" + m.group(1)
    return "other", "other"


# --------------------------------------------------------------------------------------------- block verification
def block_surv(lr, mass):
    """Block verification (drd.py's block): lr [N, P] = log p(d) - log q(d) of the drafted tokens; mass [N, P] = row i's
    residual mass sum_x max(rho p - q, 0) + rho p_out at the path's running ratio rho before it (row 0's unused).
    Returns S [N, P]: S[:, k-1] = P(kept >= k)."""
    N, P = lr.shape
    run = np.zeros(N)
    ratio = np.empty((N, P))
    for i in range(P):
        run = np.minimum(run + lr[:, i], 0.0)
        ratio[:, i] = np.exp(run)
    h = np.empty((N, P))
    for i in range(P - 1):
        rest = mass[:, i + 1]
        den = rest + 1.0 - ratio[:, i]
        h[:, i] = np.where(den > 0, rest / np.maximum(den, 1e-300), 1.0)
    h[:, P - 1] = ratio[:, P - 1]
    tail = np.cumprod((1.0 - h)[:, ::-1], axis=1)[:, ::-1]          # tail[:, i] = prod_{i' >= i} (1 - h_i')
    return 1.0 - tail


def running(lr):
    """The running log ratio after each row (verify1.cu: min(r + log p(d) - log q(d), 0))."""
    run = np.zeros(lr.shape[0])
    out = np.empty(lr.shape)
    for i in range(lr.shape[1]):
        run = np.minimum(run + lr[:, i], 0.0)
        out[:, i] = run
    return out


def chain(a):
    """Token-level chain: S[:, k-1] = prod_{i < k} a_i."""
    return np.cumprod(a, axis=1)


# ------------------------------------------------------------------------------------------------------------ data
class Steps:
    """A reduced dump's 4-draft steps: per step [G, 4] arrays and its request, place and kind."""

    def __init__(self, path: str, pool: bool = True):
        z = np.load(path)
        names = [str(x) for x in z["tags"]]
        j = z["j"].astype(np.int64)
        n = z["n"].astype(np.int64)
        step, req = z["step"], z["req"]
        N = len(j)
        k = np.nonzero((j == 0) & (n == 4))[0]
        k = k[k + 3 < N]
        ok = np.ones(len(k), dtype=bool)
        for d in range(1, 4):
            ok &= (j[k + d] == d) & (step[k + d] == step[k]) & (req[k + d] == req[k])
        first = k[ok]
        self.first = first
        rows = first[:, None] + np.arange(4)[None, :]
        self.rows = rows
        self.G = len(first)
        n_other = int(((j == 0) & (n != 4)).sum())
        say(f"{path}: {N} rows, {self.G} steps of 4 drafts ({n_other} steps of other counts left out)")
        T = z["temp"][rows].astype(np.float64)
        self.T = T
        self.a = np.clip(z["base_a"][rows].astype(np.float64), 0.0, 1.0)
        self.lr = (z["lp_d"][rows] - z["lq_d"][rows]).astype(np.float64)
        self.mass = z["base_mass"][rows].astype(np.float64)
        self.rho_before = z["rho_before"][rows].astype(np.float64)
        cq0 = z["cq"][:, 0]
        self.H = -(cq0[rows].astype(np.float64) / T - z["q_lse"][rows].astype(np.float64))
        self.kept = (z["sampled"][first].astype(np.float64) - 1.0).round().astype(np.int64)
        self.req = z["req"][first].astype(np.int64)
        self.rstep = z["req_step"][first].astype(np.int64)
        tag = z["tag"][first]
        self.tagname = np.array([names[t] if t >= 0 else "?" for t in tag])
        sk = [kind_of(t) for t in self.tagname]
        self.split = np.array([s for s, _ in sk])
        self.kind = np.array([x for _, x in sk])
        self.at = {(int(r), int(s)): g for g, (r, s) in enumerate(zip(self.req, self.rstep))}
        self.z = z if pool else None

    def lag(self, g: int, d: int) -> int:
        """The same request's step d steps before step g, or -1."""
        return self.at.get((int(self.req[g]), int(self.rstep[g]) - d), -1)

    def by_request(self, mask):
        """{request: [(place, step), ...] in order} over the steps in mask."""
        out = {}
        for g in np.nonzero(mask)[0]:
            out.setdefault(int(self.req[g]), []).append((int(self.rstep[g]), int(g)))
        for v in out.values():
            v.sort()
        return out


class Pool:
    """The 4th rows of the training steps, whole, for drafts 5-7: their overlap, log p(d) - log q(d), p and q over their
    512 kept candidates, the rest's histograms, the target's mass outside the candidates; keyed by the bin of their
    step's 3rd overlap (the 3 -> 4 transition)."""

    def __init__(self, st: Steps, mask):
        z = st.z
        g = np.nonzero(mask)[0]
        r = st.rows[g, 3]
        self.a = st.a[g, 3]
        self.key = np.searchsorted(E_BINS, st.a[g, 2], side="right")
        self.lr = st.lr[g, 3]
        self.rho_before = st.rho_before[g, 3]
        self.base_mass = st.mass[g, 3]
        T = z["temp"][r].astype(np.float64)[:, None]
        cq = z["cq"][r].astype(np.float64)
        cp = z["cp"][r].astype(np.float64)
        fin = np.isfinite(cq)
        q = np.where(fin, np.exp(np.where(fin, cq, 0.0) / T - z["q_lse"][r].astype(np.float64)[:, None]), 0.0)
        p = np.where(fin, np.exp(np.where(fin, cp, 0.0) / T - z["p_lse"][r].astype(np.float64)[:, None]), 0.0)
        Z = q.sum(1) + z["q_rest"][r].astype(np.float64)
        self.logZ = np.log(Z)
        self.qn = (q / Z[:, None]).astype(np.float32)
        self.p = p.astype(np.float32)
        self.hq = z["hq"][r].astype(np.float32)
        self.hp = z["hp"][r].astype(np.float32)
        self.p_out = z["p_out"][r].astype(np.float64)
        nb = len(E_BINS) + 1
        self.order = np.argsort(self.key, kind="stable")
        self.count = np.bincount(self.key, minlength=nb)
        self.start = np.concatenate([[0], np.cumsum(self.count)[:-1]])
        filled = np.nonzero(self.count)[0]
        if len(filled) == 0:
            raise SystemExit("the pool is empty")
        self.near = np.array([filled[np.argmin(np.abs(filled - b))] for b in range(nb)])
        say(f"pool: {len(g)} training 4th rows; by bin of the 3rd overlap {self.count.tolist()}")

    def draw(self, a_prev, rng):
        """Pool rows following overlaps a_prev [N] by the 3 -> 4 transition."""
        b = self.near[np.searchsorted(E_BINS, a_prev, side="right")]
        u = rng.random(len(b))
        return self.order[self.start[b] + np.minimum((u * self.count[b]).astype(np.int64), self.count[b] - 1)]

    def mass_at(self, r, lrho):
        """Rows r's residual mass at running log ratios lrho [N]: the 512 kept candidates exactly, the rest by its
        histogram (drd.py's _rest_residual), the mass outside the candidates times rho."""
        rho = np.exp(lrho)
        top = np.maximum(rho[:, None] * self.p[r] - self.qn[r], 0.0).sum(1, dtype=np.float64)
        t = (lrho + self.logZ[r])[:, None]
        f = np.clip((t - LO[None, :]) / np.maximum(HI - LO, 1e-9)[None, :], 0.0, 1.0)
        rest = np.maximum(f * (rho[:, None] * self.hp[r] - self.hq[r] * np.exp(-self.logZ[r])[:, None]), 0.0).sum(1)
        return top + rest + rho * self.p_out[r]


# ---------------------------------------------------------------------------------------------- the steps' prices
def price(st: Steps, pool: Pool, held, draws: int, rng, chunk: int = 2048):
    """Per held step: 5 rows (recorded) and 8 rows (drafts 5-7 drawn `draws` times): expected kept drafts and the chances
    the rules read, by block verification (bv) and by the token-level chain (tl)."""
    g_all = np.nonzero(held)[0]
    S5 = block_surv(st.lr[g_all], st.mass[g_all])                                   # [n, 4]
    out = {"g": g_all, "E5_bv": S5.sum(1), "S5_bv": S5, "E5_tl": chain(st.a[g_all]).sum(1), "S5_tl": chain(st.a[g_all])}
    S8b = np.zeros((len(g_all), 7))
    S8t = np.zeros((len(g_all), 7))
    for c0 in range(0, len(g_all), chunk):
        g = g_all[c0:c0 + chunk]
        m = len(g)
        gg = np.repeat(g, draws)
        a_prev = st.a[gg, 3]
        lr7 = np.empty((len(gg), 7))
        ms7 = np.empty((len(gg), 7))
        a7 = np.empty((len(gg), 7))
        lr7[:, :4] = st.lr[gg]
        ms7[:, :4] = st.mass[gg]
        a7[:, :4] = st.a[gg]
        lrun = running(st.lr[gg])[:, 3]
        for i in range(4, 7):
            r = pool.draw(a_prev, rng)
            ms7[:, i] = pool.mass_at(r, lrun)
            lr7[:, i] = pool.lr[r]
            a7[:, i] = pool.a[r]
            lrun = np.minimum(lrun + pool.lr[r], 0.0)
            a_prev = pool.a[r]
        sb = block_surv(lr7, ms7)
        stl = chain(a7)
        S8b[c0:c0 + m] = sb.reshape(m, draws, 7).mean(1)
        S8t[c0:c0 + m] = stl.reshape(m, draws, 7).mean(1)
    out.update({"S8_bv": S8b, "E8_bv": S8b.sum(1), "S8_tl": S8t, "E8_tl": S8t.sum(1)})
    return out


def estimate(st: Steps, train):
    """Round 24's survival estimate: per position, 16 quantile bins of H fitted on the training steps, each bin's mean
    overlap; a step's estimate that its 4 drafts all survive, PS4 [G]."""
    PA = np.ones((st.G, 4))
    for p in range(4):
        v = np.sort(st.H[train, p])
        edges = np.array([v[int(len(v) * q / NBH)] for q in range(1, NBH)])
        b_tr = np.searchsorted(edges, st.H[train, p], side="right")
        s = np.bincount(b_tr, weights=st.a[train, p], minlength=NBH)
        c = np.bincount(b_tr, minlength=NBH)
        f = np.where(c > 0, s / np.maximum(c, 1), 0.5)
        PA[:, p] = f[np.searchsorted(edges, st.H[:, p], side="right")]
    return PA.prod(1)


# --------------------------------------------------------------------------------------------------- the rules
def replay(st: Steps, pr: dict, idx: dict, reqs: dict, rule: str, *, F: str = "all", cost: str = "served",
           use: str = "bv", reps: int = 64, theta: float = 0.5, PS4=None, seed: int = 1):
    """One rule over the steps of `reqs` ({request: [(place, step)]}), REPS draws of the history. Returns (tok/s against
    every step at 5 rows on the same steps, the share of steps at 8 rows, the share whose drafter drafted 7, tokens a
    step)."""
    rng = np.random.default_rng(seed)
    X8, XD = COSTS[cost]
    E5, E8 = pr[f"E5_{use}"], pr[f"E8_{use}"]
    P5 = pr[f"S5_{use}"][:, 3]
    P8 = pr[f"S8_{use}"][:, 6] if F == "all" else pr[f"S8_{use}"][:, 3]
    Z = np.zeros(reps, dtype=bool)
    O = np.ones(reps, dtype=bool)
    tok = np.zeros(reps)
    ms = np.zeros(reps)
    n8 = np.zeros(reps)
    nd7 = np.zeros(reps)
    base_tok = 0.0
    n = 0
    for _, seq in reqs.items():
        full = {}
        est = {}
        for s, g in seq:
            i = idx[g]
            if rule == "every8":
                r8, d7 = O, O
            elif rule in ("histV1", "histV2", "hist24mc"):
                if rule == "histV2":
                    fa, fb = full.get(s - 3), full.get(s - 4)
                else:
                    fa, fb = full.get(s - 2), full.get(s - 3)
                r8 = (fa & fb) if (fa is not None and fb is not None) else Z
                if rule == "histV1":
                    d7 = fb if fb is not None else Z                  # (the drafter's count, at schedule(t-1): t-3)
                else:
                    d7 = r8
            elif rule in ("estR24", "estV1"):
                e2 = est.get(s - 2)
                e1 = est.get(s - 1)
                d7 = O if (e2 is not None and e2 >= theta) else Z
                if rule == "estR24":
                    r8 = d7
                else:
                    r8 = d7 & (O if (e1 is not None and e1 >= theta) else Z)
            else:
                raise ValueError(rule)
            tok += 1.0 + np.where(r8, E8[i], E5[i])
            ms += STEP_MS + np.where(r8, X8 - XD, 0.0) + np.where(d7, XD, 0.0)
            n8 += r8
            nd7 += d7
            base_tok += 1.0 + E5[i]
            n += 1
            full[s] = rng.random(reps) < np.where(r8, P8[i], P5[i])
            if PS4 is not None:
                est[s] = PS4[g]
    if n == 0:
        return None
    rate = tok.sum() / ms.sum()
    base = base_tok / (n * STEP_MS)
    return rate / base - 1.0, n8.mean() / n, nd7.mean() / n, tok.mean() / n


def r24_weights(st: Steps, pr: dict, idx: dict, gs, rule: str, x8: float, use: str, PS4):
    """Round 24's own arithmetic (scratch r24/dyn9.py): tokens + w x (drafts 5-7's extra), ms + w x x8, with w the chance
    that t-2 and t-3 were both full as 5-row steps (history), or 1 when the estimate of t-2 is 0.5 or more (estimate)."""
    E5, E8 = pr[f"E5_{use}"], pr[f"E8_{use}"]
    P5 = pr[f"S5_{use}"][:, 3]
    T = M = W = B = 0.0
    for g in gs:
        i = idx[g]
        if rule == "every8":
            w = 1.0
        elif rule == "hist":
            l2, l3 = st.lag(g, 2), st.lag(g, 3)
            w = P5[idx[l2]] * P5[idx[l3]] if (l2 >= 0 and l3 >= 0 and l2 in idx and l3 in idx) else 0.0
        else:
            l2 = st.lag(g, 2)
            w = 1.0 if (l2 >= 0 and PS4[l2] >= 0.5) else 0.0
        T += 1.0 + E5[i] + w * (E8[i] - E5[i])
        M += STEP_MS + w * x8
        W += w
        B += 1.0 + E5[i]
    n = len(gs)
    return (T / M) / (B / (n * STEP_MS)) - 1.0, W / n


# ---------------------------------------------------------------------------------------------------- commands
R24 = {   # round 24's table (section 3.2): kind -> (history rule, estimate rule) ranges in %, the 8-row step +3.75 / +3.0
    "t15": ((1.8, 2.4), (2.1, 2.8)), "chat": ((-0.4, -0.2), (-0.2, -0.1)), "writing": ((-0.1, 0.1), (0.0, 0.2)),
    "cjk": ((-0.1, -0.1), (-0.5, -0.3)), "code": ((0.8, 1.4), (0.9, 1.6)), "reasoning": ((0.7, 1.8), (1.0, 2.1)),
    "all": ((1.2, 1.7), (1.4, 1.9))}


def cmd_drd(path: str, out: str, reps: int, draws: int, seed: int, check: bool) -> int:
    st = Steps(path)
    train = st.split == "train"
    held = st.split == "held"
    say(f"steps: train {int(train.sum())}, held {int(held.sum())} ({', '.join(f'{k} {int((st.kind[held] == k).sum())}' for k in sorted(set(st.kind[held])))})")
    pool = Pool(st, train)
    # checks against the dump's own numbers: the rows' recorded masses from the pool's arithmetic; drd.py's block
    mm = pool.mass_at(np.arange(len(pool.a)), pool.rho_before)
    d = np.abs(mm - pool.base_mass)
    say(f"check: pool rows' residual mass at their recorded ratio: |this - reduce's exact| mean {d.mean():.2e}, "
        f"p99 {np.quantile(d, 0.99):.2e}, max {d.max():.2e} (masses mean {pool.base_mass.mean():.4f})")
    rng = np.random.default_rng(seed)
    pr = price(st, pool, held, draws, rng)
    idx = {int(g): i for i, g in enumerate(pr["g"])}
    PS4 = estimate(st, train)
    kinds = sorted(set(st.kind[held]))
    res = {"kinds": {}, "meta": {"reps": reps, "draws": draws, "seed": seed, "step_ms": STEP_MS, "costs": COSTS}}
    # the dump against the engine, per kind (drd.py check's +0.21% over all steps)
    for k in kinds + ["all"]:
        m = held if k == "all" else (held & (st.kind == k))
        sel = np.array([idx[int(g)] for g in np.nonzero(m)[0]])
        eng = st.kept[m]
        S5b, S8b, S5t, S8t = pr["S5_bv"][sel], pr["S8_bv"][sel], pr["S5_tl"][sel], pr["S8_tl"][sel]
        say(f"{k:10s} steps {len(sel):6d}: tokens a step engine {1 + eng.mean():.3f}, block {1 + S5b.sum(1).mean():.3f}, "
            f"chain {1 + S5t.sum(1).mean():.3f}; full steps engine {np.mean(eng == 4):.3f} block {S5b[:, 3].mean():.3f}")
        say(f"{'':10s} 8 rows: tokens a step block {1 + S8b.sum(1).mean():.3f} (+{S8b[:, 4:].sum(1).mean():.3f} from drafts 5-7), "
            f"chain {1 + S8t.sum(1).mean():.3f}; survival 4/5/6/7 block " + " ".join(f"{x:.3f}" for x in S8b[:, 3:].mean(0)) +
            ", chain " + " ".join(f"{x:.3f}" for x in S8t[:, 3:].mean(0)) +
            "; hazards 5-7 block " + " ".join(f"{x:.3f}" for x in S8b[:, 4:].mean(0) / np.maximum(S8b[:, 3:6].mean(0), 1e-12)))
        res["kinds"].setdefault(k, {})["base"] = {
            "steps": int(len(sel)), "tok_engine": float(1 + eng.mean()), "tok_bv": float(1 + S5b.sum(1).mean()),
            "tok_tl": float(1 + S5t.sum(1).mean()), "tok8_bv": float(1 + S8b.sum(1).mean()),
            "tok8_tl": float(1 + S8t.sum(1).mean()), "surv8_bv": S8b.mean(0).tolist(), "surv8_tl": S8t.mean(0).tolist(),
            "full_engine": float(np.mean(eng == 4)), "full_bv": float(S5b[:, 3].mean())}
    if check:
        try:
            drd = drd_mod()
            import torch
            sub = held & (st.kind == kinds[0])
            want = set(np.nonzero(sub)[0].tolist())
            D = drd.Data(path, which=lambda split, kind, val: (split == "held") & (kind == kinds[0]))
            Eref, _ = drd.block(D)
            okv = D.valid.all(1).numpy()
            mine = pr["E5_bv"][[idx[g] for g in sorted(want)]]
            ref = Eref.numpy()[okv]
            if len(ref) == len(mine):
                say(f"check: block on {kinds[0]}'s {len(mine)} steps against drd.py's block: max |diff| "
                    f"{np.abs(ref - mine).max():.2e}, means {mine.mean():.5f} / {ref.mean():.5f}")
            else:
                say(f"check: block: {len(mine)} steps here, {len(ref)} in drd.py's Data: not compared")
            del D, torch
        except Exception as ex:                                    # (a check: the replay stands without it)
            say(f"check: drd.py's block not compared ({type(ex).__name__}: {ex})")
    # the rules
    lines = []
    for k in kinds + ["all"]:
        m = held if k == "all" else (held & (st.kind == k))
        gs = [int(g) for g in np.nonzero(m)[0]]
        reqs = st.by_request(m)
        rk = res["kinds"][k]
        # round 24's arithmetic, token-level and block (A1, R24-a)
        for use in ("tl", "bv"):
            for rule in ("every8", "hist", "est"):
                v = [r24_weights(st, pr, idx, gs, rule, x8, use, PS4) for x8 in (3.75, 3.0)]
                rk[f"r24_{rule}_{use}"] = [[float(100 * x[0]), float(x[1])] for x in v]
                lines.append(f"{k:10s} r24 {rule:6s} {use}: {100 * v[0][0]:+.2f}% .. {100 * v[1][0]:+.2f}% "
                             f"({100 * v[0][1]:.1f}% of steps at 8 rows)")
        # the engine's forms, Monte Carlo over the history
        for use in ("bv", "tl"):
            for cost in ("served", "A2", "served_hi", "A2min"):
                for rule, F in (("every8", "all"), ("hist24mc", "all"), ("histV1", "all"), ("histV1", "4"),
                                ("histV2", "all"), ("histV2", "4"), ("estR24", "all"), ("estV1", "all")):
                    if use == "tl" and rule not in ("histV1", "estV1"):
                        continue
                    thetas = (0.5,) if rule in ("estR24",) else ((0.35, 0.5, 0.65) if rule == "estV1" else (0.5,))
                    for th in thetas:
                        v = replay(st, pr, idx, reqs, rule, F=F, cost=cost, use=use, reps=reps, theta=th, PS4=PS4,
                                   seed=seed + 17)
                        if v is None:
                            continue
                        name = f"{rule}_F{F}" + (f"_th{th}" if rule.startswith("est") else "") + f"_{cost}_{use}"
                        rk[name] = {"gain_pct": float(100 * v[0]), "share8": float(v[1]), "share_d7": float(v[2]),
                                    "tok_step": float(v[3])}
                        lines.append(f"{k:10s} {rule:8s} F={F:3s}{f' th {th}' if rule.startswith('est') else '':8s} "
                                     f"{cost:6s} {use}: {100 * v[0]:+.2f}% ({100 * v[1]:.1f}% of steps at 8 rows, "
                                     f"drafter at 7 on {100 * v[2]:.1f}%; {v[3]:.3f} tokens a step)")
    for line in lines:
        print(line)
    # registered checks
    print("--- against round 24's table (R24-a: block verification within 1 point of its range; A1: the token-level arm"
          " within 0.2 of it)")
    a1_ok, r24_ok = True, True
    for k, (hr, er) in R24.items():
        if k not in res["kinds"]:
            print(f"R24 {k}: not in this dump")
            continue
        rk = res["kinds"][k]
        for rule, rng_ in (("hist", hr), ("est", er)):
            tl = [x[0] for x in rk[f"r24_{rule}_tl"]]
            bv = [x[0] for x in rk[f"r24_{rule}_bv"]]
            lo, hi = rng_
            a1 = all(lo - 0.2 <= x <= hi + 0.2 for x in tl)
            r24 = all(lo - 1.0 <= x <= hi + 1.0 for x in bv)
            a1_ok &= a1
            r24_ok &= r24
            print(f"R24 {k:10s} {rule:4s}: round 24 {lo:+.1f} .. {hi:+.1f}%; chain {tl[0]:+.2f} .. {tl[1]:+.2f}% "
                  f"({'A1 ok' if a1 else 'A1 MISS'}); block {bv[0]:+.2f} .. {bv[1]:+.2f}% ({'within' if r24 else 'MISS'})")
    print(f"VERDICT R24-a: {'HOLDS' if r24_ok else 'MISSES'} (block verification within 1 point of round 24's ranges)")
    print(f"VERDICT A1: {'HOLDS' if a1_ok else 'MISSES'} (the chain within 0.2 points of round 24's figures)")
    # stage 1's rule
    best = None
    for F in ("all", "4"):
        served = [res["kinds"].get(k, {}).get(f"histV1_F{F}_served_bv", {}).get("gain_pct") for k in ("t15", "chat")]
        a2 = [res["kinds"].get(k, {}).get(f"histV1_F{F}_A2_bv", {}).get("gain_pct") for k in ("t15", "chat")]
        if None in served or None in a2:
            continue
        ok_s = served[0] >= 1.0 and served[1] >= -0.5
        ok_a = a2[0] >= 1.0 and a2[1] >= -0.5
        print(f"stage 1, histV1 F={F}: pinned {served[0]:+.2f}% / chat {served[1]:+.2f}% as served; "
              f"{a2[0]:+.2f}% / {a2[1]:+.2f}% with A''")
        cand = ("STAGE1-BUILD" if ok_s and ok_a else "STAGE1-NEEDS-A''" if ok_a else "STAGE1-NO", F, served, a2)
        rank = {"STAGE1-BUILD": 2, "STAGE1-NEEDS-A''": 1, "STAGE1-NO": 0}
        if best is None or (rank[cand[0]], cand[2][0]) > (rank[best[0]], best[2][0]):
            best = cand
    if best is not None:
        print(f"VERDICT stage 1: {best[0]} (histV1, full = {'every draft' if best[1] == 'all' else 'at least 4'}: pinned "
              f"{best[2][0]:+.2f}% / chat {best[2][1]:+.2f}% as served, {best[3][0]:+.2f}% / {best[3][1]:+.2f}% with A'')")
    if out:
        json.dump(res, open(out, "w"), indent=1)
        say(f"-> {out}")
    return 0


def cmd_split(path: str, out: str, forced: bool, draws: int, seed: int) -> int:
    """Per-step outcomes split by the step before (DS7's proxy): the engine's kept counts of each step after a full step
    (t-1 kept all four), after two (t-1 and t-2), and after a step that was not full; survival by position and hazards."""
    st = Steps(path, pool=not forced)
    held = st.split == "held"
    kinds = sorted(set(st.kind[held]))
    res = {}
    pr = None
    if not forced:
        pool = Pool(st, st.split == "train")
        pr = price(st, pool, held, draws, np.random.default_rng(seed))
        idx = {int(g): i for i, g in enumerate(pr["g"])}

    def surv(kept):
        S = np.array([np.mean(kept >= k) for k in range(1, 5)])
        h = S / np.concatenate([[1.0], S[:-1]])
        return S, h

    for k in kinds + ["all"]:
        m = held if k == "all" else (held & (st.kind == k))
        gs = np.nonzero(m)[0]
        prev = np.array([st.lag(g, 1) for g in gs])
        prev2 = np.array([st.lag(g, 2) for g in gs])
        has = prev >= 0
        f1 = has & (st.kept[np.where(has, prev, 0)] == 4)
        has2 = has & (prev2 >= 0)
        f2 = f1 & has2 & (st.kept[np.where(has2, prev2, 0)] == 4)
        nf = has & ~f1
        row = {}
        for lab, sel in (("all", has), ("after a full step", f1), ("after two full steps", f2), ("after a step not full", nf)):
            if sel.sum() == 0:
                continue
            S, h = surv(st.kept[gs[sel]])
            row[lab] = {"steps": int(sel.sum()), "surv": S.tolist(), "hazard": h.tolist()}
            extra = ""
            if pr is not None:
                ii = np.array([idx[int(g)] for g in gs[sel]])
                S8 = pr["S8_bv"][ii].mean(0)
                h8 = S8[4:] / np.maximum(S8[3:6], 1e-12)
                row[lab]["model_surv8_bv"] = S8.tolist()
                extra = f"; the model's drafts 5-7 (block): survive {' '.join(f'{x:.3f}' for x in S8[4:])}, " \
                        f"hazards {' '.join(f'{x:.3f}' for x in h8)}"
            print(f"split {k:10s} {lab:22s} steps {int(sel.sum()):6d}: survival 1-4 {' '.join(f'{x:.3f}' for x in S)}; "
                  f"hazards {' '.join(f'{x:.3f}' for x in h)}{extra}")
        res[k] = row
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return 0


def cmd_selftest() -> int:
    """Small cases with known answers."""
    bad = 0
    # one draft: block verification keeps it with min(1, p(d) / q(d))
    lr = np.log(np.array([[0.5], [2.0], [1.0]]))
    S = block_surv(lr, np.zeros((3, 1)))
    want = np.array([0.5, 1.0, 1.0])
    if not np.allclose(S[:, 0], want):
        print("selftest FAIL: one draft", S[:, 0], want)
        bad += 1
    # a draft whose next row has no residual mass: h = 0 for it -> the step keeps the later draft only through it
    lr = np.log(np.array([[1.0, 1.0, 1.0, 1.0]]))
    S = block_surv(lr, np.zeros((1, 4)))
    if not np.allclose(S, 1.0):
        print("selftest FAIL: p = q on the path keeps everything", S)
        bad += 1
    # monotone survival and the chain
    rng = np.random.default_rng(0)
    lr = np.log(rng.uniform(0.05, 1.5, size=(1000, 7)))
    ms = rng.uniform(0.0, 0.6, size=(1000, 7))
    S = block_surv(lr, ms)
    if not (np.all(np.diff(S, axis=1) <= 1e-12) and np.all(S >= -1e-12) and np.all(S <= 1 + 1e-12)):
        print("selftest FAIL: survival not monotone in [0, 1]")
        bad += 1
    a = rng.uniform(0, 1, size=(5, 4))
    if not np.allclose(chain(a)[:, 3], a.prod(1)):
        print("selftest FAIL: chain")
        bad += 1
    # the rules on a toy dump: every step full -> the history rules reach 8 rows after their lag
    class FakeSt:
        pass
    st = FakeSt()
    st.req = np.zeros(10, dtype=np.int64)
    st.rstep = np.arange(10)
    pr = {"E5_bv": np.full(10, 3.0), "E8_bv": np.full(10, 6.0), "S5_bv": np.ones((10, 4)), "S8_bv": np.ones((10, 7))}
    idx = {g: g for g in range(10)}
    reqs = {0: [(s, s) for s in range(10)]}
    v1 = replay(st, pr, idx, reqs, "histV1", reps=4)
    v2 = replay(st, pr, idx, reqs, "histV2", reps=4)
    e8 = replay(st, pr, idx, reqs, "every8", reps=4)
    # histV1: steps 3..9 at 8 rows (t-2, t-3 seen), the drafter at 7 from step 3 (t-3 full) -> 7 of 10; histV2: 6 of 10
    if not (abs(v1[1] - 0.7) < 1e-9 and abs(v1[2] - 0.7) < 1e-9 and abs(v2[1] - 0.6) < 1e-9 and abs(e8[1] - 1.0) < 1e-9):
        print("selftest FAIL: rules' shares", v1, v2, e8)
        bad += 1
    # gains: every8 at E8 = 6 against 3: (7 / (17.94 + 3.75)) / (4 / 17.94) - 1
    want = (7 / (STEP_MS + 3.75)) / (4 / STEP_MS) - 1
    if abs(e8[0] - want) > 1e-9:
        print("selftest FAIL: every8's gain", e8[0], want)
        bad += 1
    # never full -> no 8-row step, no drafting at 7
    pr0 = dict(pr, S5_bv=np.zeros((10, 4)), S8_bv=np.zeros((10, 7)))
    v0 = replay(st, pr0, idx, reqs, "histV1", reps=4)
    if not (v0[1] == 0 and v0[2] == 0 and abs(v0[0]) < 1e-12):
        print("selftest FAIL: never full", v0)
        bad += 1
    # the estimate rules
    PS4 = np.array([0.9] * 5 + [0.1] * 5)
    e24 = replay(st, pr, idx, reqs, "estR24", PS4=PS4, reps=2)
    ev1 = replay(st, pr, idx, reqs, "estV1", PS4=PS4, reps=2)
    # estR24: t with PS4[t-2] >= .5: t = 2..6 -> 5 steps; estV1 also PS4[t-1] >= .5: t = 2..5 -> 4; the drafter at 7: 5
    if not (abs(e24[1] - 0.5) < 1e-9 and abs(ev1[1] - 0.4) < 1e-9 and abs(ev1[2] - 0.5) < 1e-9):
        print("selftest FAIL: estimate rules", e24, ev1)
        bad += 1
    print("selftest:", "ALL PASS" if bad == 0 else f"{bad} FAILED")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("drd", "split", "selftest"))
    ap.add_argument("path", nargs="?")
    ap.add_argument("--out", default="")
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--forced", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return cmd_selftest()
    if not a.path:
        ap.error("a reduced .npz")
    if a.cmd == "drd":
        return cmd_drd(a.path, a.out, a.reps, a.draws, a.seed, not a.no_check)
    return cmd_split(a.path, a.out, a.forced, a.draws, a.seed)


if __name__ == "__main__":
    sys.exit(main())
