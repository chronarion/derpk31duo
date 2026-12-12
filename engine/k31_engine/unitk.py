"""unitk: mode staged's per-call plan as one Triton launch (replaces ~20 torch ops, 77-83 us in a CUDA graph).

For a call's picks (ids, weights [T, 16], T <= 16): rank each pick within its token by weight (ties: lower position
first); a pick is a candidate if its expert has no resident row, has a bank record and its rank is < strong. The
candidates' distinct experts are ordered by their largest weight (ties: lower expert id) and the first SLOTS take
slots 0, 1, ...; their picks go to row S + slot, resident picks to their rows, everything else to -1 (cut).
Outputs: the call's row ids [T, 16] (int32) and the stage list [SLOTS] (bank index per slot, or -1).
Only the candidates of rank < SP (= 4, so strong <= 4) are considered, as per-token columns [T, SP]: the pairwise
work is [T*SP, T*SP] (64 x 64 at T = 16). K31_STAGE_SP=8 doubles SP (ranks 0-7 may stage) for calls of up to 8 rows
(the same 64 x 64 work), which is every decode call once K31_DECODE_SPLIT gives each verify block its own call.
K31_STAGE_ALL=1 (ALLROWS): every pick of an expert that holds a slot uses the slot's row, at any rank and in any row of
the call, not only the candidate picks that put it there. The same records are staged and MegaMoE sees the same
distinct experts; picks that were cut (or given the mean) get the staged 2-bit record instead.
A step whose rows come as several calls per layer (K31_DECODE_SPLIT: one call per verify block) passes each call's
first row as `row0`: the accepted-row buffers (K31_ACCEPTED) are indexed by the row of the step, not of the call.
K31_RES_ROWS=c0,c1,... (rowres): row t of a call keeps its resident picks of rank < min(resmax, rowres[t]) only; the
others are cut (and take the mean substitute, as the layer's resident cap does). K31_MM_COUNT=1 (DIST): the call's
distinct MegaMoE rows (resident and staged) and the call itself are counted into stats[4] and stats[5].
"""
import os

import torch
import triton
import triton.language as tl

SLOTS = 16
SP = int(os.environ.get("K31_STAGE_SP", "4") or 4)
assert SP in (4, 8), f"K31_STAGE_SP={SP}: 4 or 8"
PDL = __import__("os").environ.get("K31_PDL", "0") == "1"
STAGE_ALL = os.environ.get("K31_STAGE_ALL", "0") == "1"
DIST = os.environ.get("K31_MM_COUNT", "0") == "1"          # the calls' distinct MegaMoE rows into stats[4:6]
# K31_SCORE_DET=1: commit() adds each expert's accepted squared weights once, summed in-program in a fixed order,
# instead of one float atomic per pick in warp arrival order (bit-reproducible residency scores run to run and across
# stations: required before promotions or ownership are decided on both stations without messages; 12-10, X0 rerun)
SCORE_DET = os.environ.get("K31_SCORE_DET", "0") == "1"
# K31_SCORE_INT=1 (round 9, the replicated residency plan; owner.py's score_step is the reference): integer scores.
# A pick's pending weight is q^2 (int64) with q = min(floor(w x 2^16), 2^18); commit() decays every int64 score by the
# step's A accepted tokens as (score x c[A]) >> 16 (c: owner.decay_table, an integer recurrence) and adds the accepted
# picks' q^2 with integer atomics, which commute: the same scores in any order, on any build. With `psrc` (the call's
# ids before the lockstep's mask) the pending buffer holds every pick, the peer's included, so each station scores both
# universes.
SCORE_INT = os.environ.get("K31_SCORE_INT", "0") == "1"
Q_BITS, Q_MAX = 16, 1 << 18
# round 9 stage 0's per-call counts row (K31_LS_STAMPS; LockStep.counts [layers x calls, CNT_COLS + 1]): the columns,
# then the message sequence
CNT_COLS = ("own picks", "exact (distinct, HBM rows)", "staged (distinct)", "band served (picks)", "mean (picks)",
            "cut (picks)", "MegaMoE rows (distinct)")


@triton.jit
def _mmd_write(i32_ptr, i16_ptr, i64_ptr, f32_ptr, rows, wv, T, num_host, late_ns, TB: tl.constexpr,
               K: tl.constexpr, NB: tl.constexpr):
    """MM-D's task table (k31_engine/mmdtab.py's layout, docs/mmd-design.md 3.2) from the call's MegaMoE rows [TB, K]
    (-1: none) and their weights: entries are the distinct rows in ascending order (a histogram over the rows and its
    exclusive scan), then each pick ORs its token bit and slot nibble into its entry and stores its weight. Integer ORs
    of distinct bits and one store per weight cell: the same picks give the same bytes. i32 / i16 / i64 / f32: views
    of the table at its start, tok_slots, slots and w. late_ns > 0 (staged-last, K31_MM_D_LATE): the rows >= late_ns
    take the first entries and the staging rows (< late_ns) the last ones, each run ascending; `late` counts the latter."""
    N2: tl.constexpr = TB * K
    i2 = tl.arange(0, N2)
    r = tl.reshape(tl.where(rows >= 0, rows, NB - 1), (N2,))          # NB - 1: the bin of picks without a row
    fw = tl.reshape(wv, (N2,))
    hist = tl.histogram(r, NB)
    b = tl.arange(0, NB)
    pi = ((hist > 0) & (b < NB - 1)).to(tl.int32)
    ph = tl.where(b >= late_ns, pi, 0)                                   # the HBM rows (every row when late_ns is 0)
    ps = pi - ph                                                         # the staging rows, staged-last only
    nh = tl.sum(ph, axis=0)
    e_of_row = tl.where(b >= late_ns, tl.cumsum(ph, axis=0) - ph, nh + tl.cumsum(ps, axis=0) - ps)   # exclusive scans
    n = tl.sum(pi, axis=0)
    seq = tl.load(i32_ptr + 3)
    tl.store(i32_ptr + 0, n)
    tl.store(i32_ptr + 1, T)
    tl.store(i32_ptr + 2, tl.sum(tl.where(b < num_host, pi, 0), axis=0))
    tl.store(i32_ptr + 3, seq + 1)
    tl.store(i32_ptr + 12, 1)                                            # fresh: this call's table
    tl.store(i32_ptr + 13, n - nh)                                       # late: the staging rows' entries, last
    t16 = tl.arange(0, 16)
    tl.store(i16_ptr + t16, tl.zeros([16], dtype=tl.int16))
    tl.store(i32_ptr + 16 + e_of_row, b, mask=pi != 0)                   # rm: the row, no token yet
    ent = tl.arange(0, 256)
    tl.store(i64_ptr + ent, tl.zeros([256], dtype=tl.int64), mask=ent < n)
    tl.store(f32_ptr + ent[:, None] * 16 + t16[None, :], tl.zeros([256, 16], dtype=tl.float32),
             mask=(ent[:, None] < n) & (t16[None, :] < 16))
    tl.debug_barrier()                                                   # the zeros and bases before the ORs
    e = tl.gather(e_of_row, r, 0)
    ok = r < NB - 1
    ft = i2 // K
    fk = i2 % K
    tl.atomic_or(i32_ptr + 16 + e, (1 << (16 + ft)).to(tl.int32), mask=ok)
    tl.atomic_or(i64_ptr + e, fk.to(tl.int64) << (4 * ft).to(tl.int64), mask=ok)
    tl.store(f32_ptr + e * 16 + ft, fw, mask=ok)
    t = tl.arange(0, TB)
    k = tl.arange(0, K)
    tok = tl.sum(tl.where(rows >= 0, 1 << k[None, :], 0), axis=1)
    tl.store(i16_ptr + t, tok.to(tl.int16), mask=t < T)


@triton.jit
def _unitk(ids_ptr, w_ptr, row_ptr, bank_ptr, out_ptr, stage_ptr, T, strong, S, score_ptr, decay, stats_ptr,
           pre_ptr, pid_ptr, pw_ptr, pt_ptr, resmax, cap, rcap_ptr, row0, rpri_ptr, rres_ptr, psrc_ptr,
           cnt_ptr, cseq_ptr, cmask, cinc, ctag, cstep_ptr,
           TB: tl.constexpr, K: tl.constexpr, SPC: tl.constexpr, SLOTSC: tl.constexpr, NE: tl.constexpr,
           SCORE: tl.constexpr, PRE: tl.constexpr, ACC: tl.constexpr, ALLROWS: tl.constexpr = False,
           FILL: tl.constexpr = False, ROWCAP: tl.constexpr = False, ROWPRI: tl.constexpr = False,
           ROWRES: tl.constexpr = False, DIST: tl.constexpr = False, INT: tl.constexpr = False,
           PSRC: tl.constexpr = False, CNT: tl.constexpr = False,
           mm_idx_ptr=None, mm_w_ptr=None, mm_idx_sm=0, mm_w_sm=0, pad_ptr=None, pad_sm=0,
           MM: tl.constexpr = False, HAS_PAD: tl.constexpr = False, mmd_i32=None, mmd_i16=None, mmd_i64=None,
           mmd_f32=None, mmd_host=0, mmd_late=0, MMD: tl.constexpr = False):
    tl.extra.cuda.gdc_wait()                 # PDL: the router's ids / weights (and earlier writes) are visible
    tl.extra.cuda.gdc_launch_dependents()
    t = tl.arange(0, TB)
    k = tl.arange(0, K)
    m2 = (t[:, None] < T) & (k[None, :] < K)
    off = t[:, None] * K + k[None, :]
    ids = tl.load(ids_ptr + off, mask=m2, other=-1)
    w = tl.load(w_ptr + off, mask=m2, other=float("-inf")).to(tl.float32)
    valid = m2 & (ids >= 0)
    e = tl.where(valid, ids, 0)
    native = tl.load(row_ptr + e, mask=valid, other=-1)
    bank = tl.load(bank_ptr + e, mask=valid, other=-1)
    # rank within the token: picks with a larger weight, or an equal weight at a lower position
    wi = w[:, :, None]
    wj = w[:, None, :]
    kj = k[None, None, :]
    ki = k[None, :, None]
    beats = (wj > wi) | ((wj == wi) & (kj < ki))
    rank = tl.sum(beats.to(tl.int32), axis=2)                       # [TB, K]
    cand = valid & (native < 0) & (bank >= 0) & (rank < strong)
    if ROWCAP:                               # K31_STAGE_ROWS: row t of the call stages ranks < rcap[t] at most
        rc = tl.load(rcap_ptr + t, mask=t < T, other=0)
        cand = cand & (rank < rc[:, None])
    # per token, the pick of rank r (r < SP) as columns: expert, weight, candidate flag, bank index
    r_ar = tl.arange(0, SPC)
    sel = rank[:, None, :] == r_ar[None, :, None]                   # [TB, SP, K]
    ce = tl.sum(tl.where(sel, e[:, None, :], 0), axis=2)            # [TB, SP]
    cw = tl.sum(tl.where(sel, w[:, None, :], 0.0), axis=2)
    cc = tl.sum(tl.where(sel & cand[:, None, :], 1, 0), axis=2) > 0
    cb = tl.sum(tl.where(sel, bank[:, None, :], 0), axis=2)
    if ROWPRI:                               # K31_STAGE_PRIOR: the slots' order is by weight x the row's prior chance
        pr = tl.load(rpri_ptr + t, mask=t < T, other=0.0)        # of being accepted (the order only: cw is not
        cw = cw * pr[:, None]                                     # used for anything else)
    # flatten to N = TB * SP entries
    N: tl.constexpr = TB * SPC
    fe = tl.reshape(ce, (N,))
    fw = tl.reshape(cw, (N,))
    fc = tl.reshape(cc, (N,))
    fb = tl.reshape(cb, (N,))
    n_ar = tl.arange(0, N)
    s_ar = tl.arange(0, SLOTSC)
    if PRE:
        # the slots were staged ahead (from the pre-gate prediction): a candidate whose record is in a slot uses it,
        # any other candidate is cut; nothing new is staged
        ps = tl.load(pre_ptr + s_ar)
        match = fc[:, None] & (fb[:, None] == ps[None, :]) & (ps[None, :] >= 0)              # [N, SLOTS]
        full = tl.max(tl.where(match, s_ar[None, :], -1), axis=1)
        if FILL:
            # K31_PRESTAGE: candidates whose record was not staged ahead take the free slots (pre == -1), in order of
            # their expert's largest weight (ties: lower expert id), and are staged now: `stage` = the late list
            miss = fc & (full < 0)
            msame = miss[:, None] & miss[None, :] & (fe[:, None] == fe[None, :])           # [N, N]
            mfirst = miss & (tl.sum((msame & (n_ar[None, :] < n_ar[:, None])).to(tl.int32), axis=1) == 0)
            mscore = tl.max(tl.where(msame, fw[None, :], float("-inf")), axis=1)
            mbetter = mfirst[None, :] & ((mscore[None, :] > mscore[:, None]) |
                                         ((mscore[None, :] == mscore[:, None]) & (fe[None, :] < fe[:, None])))
            j = tl.sum(mbetter.to(tl.int32), axis=1)                           # place among the missed experts
            free = ps < 0                                                      # [SLOTS]
            fpos = tl.sum((free[None, :] & (s_ar[None, :] < s_ar[:, None])).to(tl.int32), axis=1)   # free slots before s
            nfree = tl.sum(free.to(tl.int32), axis=0)
            okm = mfirst & (j < nfree)
            jslot = tl.max(tl.where(free[None, :] & (fpos[None, :] == j[:, None]), s_ar[None, :], -1), axis=1)
            fill = tl.where(okm, jslot, -1)                                    # [N]: the slot of a missed expert
            fm = tl.sum(tl.where(msame & okm[None, :], fill[None, :] + 1, 0), axis=1) - 1
            full = tl.where(full >= 0, full, fm)
            late = tl.sum(tl.where(okm[None, :] & (fill[None, :] == s_ar[:, None]), fb[None, :] + 1, 0), axis=1) - 1
            tl.store(stage_ptr + s_ar, late)
    else:
        same = fc[:, None] & fc[None, :] & (fe[:, None] == fe[None, :])       # [N, N]
        first = fc & (tl.sum((same & (n_ar[None, :] < n_ar[:, None])).to(tl.int32), axis=1) == 0)
        score = tl.max(tl.where(same, fw[None, :], float("-inf")), axis=1)   # the expert's largest weight
        better = first[None, :] & ((score[None, :] > score[:, None]) |
                                   ((score[None, :] == score[:, None]) & (fe[None, :] < fe[:, None])))
        slot = tl.sum(better.to(tl.int32), axis=1)                            # place among distinct experts
        ok = first & (slot < cap)
        # every entry's slot = its expert's first occurrence's slot
        full = tl.sum(tl.where(same & ok[None, :], slot[None, :] + 1, 0), axis=1) - 1
        stage = tl.sum(tl.where(ok[None, :] & (slot[None, :] == s_ar[:, None]), fb[None, :] + 1, 0), axis=1) - 1
        tl.store(stage_ptr + s_ar, stage)
    # the call's rows: resident -> its row; a staged candidate -> S + slot; else -1
    full2 = tl.reshape(full, (TB, SPC))
    served = valid & (native >= 0) & (rank < resmax)          # K31_RES_MAXRANK: a token's weakest picks cut even resident
    if ROWRES:                               # K31_RES_ROWS: row t keeps its resident picks of rank < rowres[t] only
        rr = tl.load(rres_ptr + t, mask=t < T, other=16)
        served = served & (rank < rr[:, None])
    out = tl.where(served, native, -1)
    if ALLROWS:
        # K31_STAGE_ALL: what each slot holds (PRE: the bank index staged ahead; else the expert of the slot's first
        # candidate), matched against every pick of the call: a non-resident pick of that expert uses the slot's row
        if PRE:
            hold = ps                                                         # [SLOTS] bank index, -1 = empty
            if FILL:
                hold = tl.where(ps >= 0, ps, late)
            key = bank                                                        # [TB, K] (-1: no record or no pick)
        else:
            hold = tl.sum(tl.where(ok[None, :] & (slot[None, :] == s_ar[:, None]), fe[None, :] + 1, 0), axis=1) - 1
            key = e                                                           # [TB, K] (invalid picks: masked below)
        match = (key[:, :, None] == hold[None, None, :]) & (hold[None, None, :] >= 0)     # [TB, K, SLOTS]
        sidx = tl.max(tl.where(match, s_ar[None, None, :], -1), axis=2)                   # [TB, K]: the pick's slot
        out = tl.where(valid & (native < 0) & (sidx >= 0), S + sidx, out)
    else:
        for r in tl.static_range(SPC):
            col = tl.sum(tl.where(r_ar[None, :] == r, full2, 0), axis=1)        # [TB]: slot of the token's rank-r pick
            hit = cand & (rank == r) & (col[:, None] >= 0)
            out = tl.where(hit, S + col[:, None], out)
    tl.store(out_ptr + off, out, mask=m2)
    if CNT:
        # round 9 stage 0 (K31_LS_STAMPS): on the latched forwards only ((step & mask) == 0, the forwards the lockstep
        # stamps; step = its device forward counter, + cinc for the forward's first call, which runs before the
        # exchange advances it), this call's own picks by tier into its counts row: [own picks, distinct experts from
        # HBM rows, distinct staged experts, band-served picks (0 here: the cut-mean kernel adds), mean picks (the
        # same), cut picks, MegaMoE's distinct rows, the message sequence step x 256 + layer tag]
        step = tl.load(cseq_ptr) + cinc
        tl.store(cstep_ptr, step)        # this call's step, for the cut-mean's latch (it may run after the counter moved)
        if (step & cmask) == 0:
            # distinct experts by histogram (a pairwise [TB x 16]^2 comparison grew the kernel from 71 to 413 KB of
            # code): the served resident picks' experts over 1024 bins, the staged picks' slots over the slot bins.
            # (The staging rows come first in a layer's tensors and resident rows after them: a row id says nothing
            # about its tier; L9a's first build compared rows with S and counted no exact expert at all.)
            N3: tl.constexpr = TB * K
            fe3 = tl.reshape(tl.where(served, e, 0), (N3,))
            fm3 = tl.reshape(served, (N3,))
            n_ex = tl.sum((tl.histogram(fe3, NE, mask=fm3) > 0).to(tl.int64))
            stg3 = valid & (native < 0) & (out >= S) & (out < S + SLOTSC)
            fs3 = tl.reshape(tl.where(stg3, out - S, 0), (N3,))
            ms3 = tl.reshape(stg3, (N3,))
            n_st = tl.sum((tl.histogram(fs3, SLOTSC, mask=ms3) > 0).to(tl.int64))
            n_own = tl.sum(valid.to(tl.int64))
            n_srv = tl.sum((valid & (out >= 0)).to(tl.int64))
            tl.store(cnt_ptr + 0, n_own)
            tl.store(cnt_ptr + 1, n_ex)
            tl.store(cnt_ptr + 2, n_st)
            tl.store(cnt_ptr + 3, n_own * 0)
            tl.store(cnt_ptr + 4, n_own * 0)
            tl.store(cnt_ptr + 5, n_own - n_srv)
            tl.store(cnt_ptr + 6, n_ex + n_st)
            tl.store(cnt_ptr + 7, step * 256 + ctag)
    if MM:
        # K31_NOPREP_UNITK: MegaMoE's index half as vLLM's prep writes it from (these row ids, the router weights):
        # int64 ids and float32 weights, padding rows unrouted (-1, 0.0)
        if HAS_PAD:
            padr = tl.load(pad_ptr + t * pad_sm, mask=t < T, other=1) != 0
        else:
            padr = t < 0
        tl.store(mm_idx_ptr + t[:, None] * mm_idx_sm + k[None, :], tl.where(padr[:, None], -1, out).to(tl.int64),
                 mask=m2)
        wm = tl.load(w_ptr + off, mask=m2, other=0.0)
        tl.store(mm_w_ptr + t[:, None] * mm_w_sm + k[None, :], tl.where(padr[:, None], 0.0, wm), mask=m2)
        if MMD:
            # MM-D (K31_MM_D): the call's task table from the same row ids and weights (docs/mmd-design.md)
            _mmd_write(mmd_i32, mmd_i16, mmd_i64, mmd_f32, tl.where(padr[:, None], -1, tl.where(m2, out, -1)),
                       tl.where(padr[:, None], 0.0, wm).to(tl.float32), T, mmd_host, mmd_late, TB=TB, K=K, NB=1024)
    if SCORE:
        # residency.py's inputs: the layer's decayed scores (decay^T, then + w^2 per pick) and pick counts
        # [resident, staged, cut, all]
        if ACC:
            # accepted rows only (K31_ACCEPTED): the rows' picks wait in the layer's pending buffer [16, 16]; commit()
            # adds the accepted rows after the step's rejection sampling
            # (row0: the call's first row in the step; the last call of a layer leaves the step's row count)
            if PSRC:                         # K31_SCORE_INT under the lockstep: the ids before the mask
                src = tl.load(psrc_ptr + off, mask=m2, other=-1)
                vsrc = m2 & (src >= 0)
            else:
                src = ids
                vsrc = valid
            tl.store(pid_ptr + row0 * K + off, tl.where(vsrc, src, -1), mask=m2)
            if INT:
                q = tl.minimum(tl.floor(tl.where(vsrc, w, 0.0) * 65536.0), 262144.0).to(tl.int64)
                tl.store(pw_ptr + row0 * K + off, tl.where(vsrc, q * q, 0), mask=m2)
            else:
                tl.store(pw_ptr + row0 * K + off, tl.where(vsrc, w * w, 0.0), mask=m2)
            tl.store(pt_ptr, row0 + T)
        else:
            eo = tl.arange(0, NE)
            em = eo < 896
            sc = tl.load(score_ptr + eo, mask=em, other=0.0)
            tl.store(score_ptr + eo, sc * decay, mask=em)
            tl.debug_barrier()
            tl.atomic_add(score_ptr + e, w * w, mask=valid)
        n_all = tl.sum(valid.to(tl.int32))
        n_res = tl.sum(served.to(tl.int32))
        n_stg = tl.sum((out >= S).to(tl.int32) * (out < S + SLOTSC).to(tl.int32) * (native < 0).to(tl.int32) * valid.to(tl.int32))
        tl.atomic_add(stats_ptr + 0, n_res)
        tl.atomic_add(stats_ptr + 1, n_stg)
        tl.atomic_add(stats_ptr + 2, n_all - n_res - n_stg)
        tl.atomic_add(stats_ptr + 3, n_all)
        if DIST:                             # K31_MM_COUNT: the call's distinct MegaMoE rows (resident + staged)
            N2: tl.constexpr = TB * K
            fo = tl.reshape(tl.where(m2, out, -1), (N2,))
            i2 = tl.arange(0, N2)
            dup = tl.max(((fo[None, :] == fo[:, None]) & (i2[None, :] < i2[:, None])).to(tl.int32), axis=1)
            tl.atomic_add(stats_ptr + 4, tl.sum(((fo >= 0) & (dup == 0)).to(tl.int32)))
            tl.atomic_add(stats_ptr + 5, 1)


def plan(ids: torch.Tensor, w: torch.Tensor, row_map: torch.Tensor, bank_map: torch.Tensor, strong: int, S: int,
         out: torch.Tensor = None, stage: torch.Tensor = None, score: torch.Tensor = None, lam: float = 1.0,
         stats: torch.Tensor = None, pre: torch.Tensor = None, pend=None, resmax: int = 16, allrows: bool = None,
         fill: bool = False, cap: int = None, rowcap: torch.Tensor = None, row0: int = 0,
         rowprior: torch.Tensor = None, rowres: torch.Tensor = None, dist: bool = None, psrc: torch.Tensor = None,
         cnt=None, mm=None, mmd=None):
    """S: the first row of the call's staging slots. score (float32 [896]) and stats (int32 [4]): residency inputs,
    updated in place when given (decay lam per token). pre (int32 [SLOTS], bank index per slot): the slots were
    staged ahead; candidates map onto them or are cut, and `stage` is left untouched; with fill=True (K31_PRESTAGE)
    the candidates without a staged-ahead record take the free slots instead (pre == -1, by weight) and `stage` is
    written with those slots' bank indices only (the late list; -1 elsewhere). cap (default SLOTS, without pre): the
    plain planner uses at most `cap` slots. allrows (default K31_STAGE_ALL): every non-resident pick of an expert in a
    slot uses the slot, at any rank (PRE: by bank index). rowcap (int32 [16], K31_STAGE_ROWS): row t's candidates are
    its picks of rank < min(strong, rowcap[t]). row0 (with pend): the call's first row in the step's batch; the
    buffers must hold row0 + T rows (commit() reads the step's rows from them). rowprior (float32 [16],
    K31_STAGE_PRIOR): the candidates' experts take the slots in order of their largest weight x rowprior[t] instead
    of their largest weight (which experts are staged when there are more than `cap`; nothing else changes).
    rowres (int32 [16], K31_RES_ROWS): row t keeps its resident picks of rank < min(resmax, rowres[t]); the others are
    cut. dist (default K31_MM_COUNT, needs stats with 6 entries): the call's distinct MegaMoE rows into stats[4] and a
    call into stats[5]. With pend and an int64 weight buffer (K31_SCORE_INT) the pending weights are integer q^2;
    psrc (int32 [T, 16], the ids before the lockstep's mask) puts every pick into the pending buffer. cnt (round 9
    stage 0): (counts row int64 [8], the lockstep's forward counter, mask, 1 for the forward's first call else 0,
    the layer's tag j + 1, an int64 cell for the call's step): the call's own picks by tier on the latched forwards
    (CNT_COLS); the step is stored every forward, for the cut-mean kernel's latch. mm (K31_NOPREP_UNITK): (mm_idx
    int64 [>= T, 16], mm_w float32 [>= T, 16], pad uint8 [T] or None): MegaMoE's index half written from the row ids
    and w, as vLLM's prep kernel writes it. mmd (K31_MM_D, needs
    mm): (table uint8 [mmdtab.TABLE_BYTES], num_host[, late_ns]): MM-D's task table from the same rows and weights; the
    table's call counter (word 3) goes up by one; late_ns > 0 (K31_MM_D_LATE): the staging rows' entries last."""
    dist = DIST if dist is None else bool(dist)
    allrows = STAGE_ALL if allrows is None else bool(allrows)
    T, K = ids.shape
    assert K == 16 and T <= 16 and strong <= SP
    assert SP == 4 or T <= 8, f"K31_STAGE_SP={SP} plans calls of up to 8 rows (K31_DECODE_SPLIT=1), got {T}"
    if out is None:
        out = torch.empty((T, K), dtype=torch.int32, device=ids.device)
    if stage is None:
        stage = torch.empty(SLOTS, dtype=torch.int32, device=ids.device)
    TB = max(1, triton.next_power_of_2(T))
    sc = score is not None
    acc = sc and pend is not None
    pid, pw, pt = pend if acc else (out, out, out)
    mmv = (None, None, None, None)
    if mmd is not None:
        from . import mmdtab
        tb = mmd[0]
        assert mm is not None and tb.dtype == torch.uint8 and tb.numel() >= mmdtab.TABLE_BYTES and \
            tb.data_ptr() % 16 == 0, "mmd: the table needs mm (the index half) and 16-byte alignment"
        mmv = (tb[:mmdtab.TABLE_BYTES].view(torch.int32),
               tb[mmdtab.TOK_SLOTS_OFF:mmdtab.TOK_SLOTS_OFF + 32].view(torch.int16),
               tb[mmdtab.SLOTS_OFF:mmdtab.SLOTS_OFF + 8 * mmdtab.MAX_ENTRIES].view(torch.int64),
               tb[mmdtab.W_OFF:mmdtab.W_OFF + 4 * mmdtab.MAX_ENTRIES * mmdtab.MAX_TOKENS].view(torch.float32))
    assert row0 == 0 or not acc or pid.shape[0] >= row0 + T
    integer = acc and pw.dtype == torch.int64
    if psrc is not None:
        assert acc and psrc.shape == (T, K)
        psrc = psrc.int() if psrc.dtype != torch.int32 else psrc
    _unitk[(1,)](ids.int() if ids.dtype != torch.int32 else ids, w.contiguous(), row_map, bank_map, out, stage, T,
                 strong, S, score if sc else out, float(lam ** T), stats if sc else out, pre if pre is not None else stage,
                 pid, pw, pt, int(resmax), int(SLOTS if cap is None else cap), rowcap if rowcap is not None else out,
                 int(row0), rowprior if rowprior is not None else w, rowres if rowres is not None else out,
                 psrc if psrc is not None else out,
                 cnt[0] if cnt is not None else out, cnt[1] if cnt is not None else out,
                 int(cnt[2]) if cnt is not None else 0, int(cnt[3]) if cnt is not None else 0,
                 int(cnt[4]) if cnt is not None else 0, cnt[5] if cnt is not None else out,
                 TB=TB, K=K, SPC=SP, SLOTSC=SLOTS, NE=1024, SCORE=sc, PRE=pre is not None, ACC=acc, ALLROWS=allrows,
                 FILL=bool(fill) and pre is not None, ROWCAP=rowcap is not None, ROWPRI=rowprior is not None,
                 ROWRES=rowres is not None, DIST=dist and sc, INT=integer, PSRC=psrc is not None,
                 CNT=cnt is not None,
                 mm_idx_ptr=mm[0] if mm is not None else None, mm_w_ptr=mm[1] if mm is not None else None,
                 mm_idx_sm=mm[0].stride(0) if mm is not None else 0, mm_w_sm=mm[1].stride(0) if mm is not None else 0,
                 pad_ptr=mm[2] if mm is not None and mm[2] is not None else None,
                 pad_sm=mm[2].stride(0) if mm is not None and mm[2] is not None else 0,
                 MM=mm is not None, HAS_PAD=mm is not None and mm[2] is not None,
                 mmd_i32=mmv[0], mmd_i16=mmv[1], mmd_i64=mmv[2], mmd_f32=mmv[3], mmd_host=int(mmd[1]) if mmd else 0,
                 mmd_late=int(mmd[2]) if mmd is not None and len(mmd) > 2 else 0,
                 MMD=mmd is not None,
                 num_warps=4 if TB <= 4 else 8,
                 launch_pdl=PDL)
    return out, stage


@triton.jit
def _mmcount(ids_ptr, n, stats_ptr, NB: tl.constexpr):
    """K31_MM_COUNT=2: one call's distinct MegaMoE rows (row ids >= 0 among its n = T x 16 entries) into stats[4],
    the call into stats[5] (the same counters as unitk's DIST)."""
    i = tl.arange(0, NB)
    v = tl.load(ids_ptr + i, mask=i < n, other=-1)
    dup = tl.max(((v[None, :] == v[:, None]) & (i[None, :] < i[:, None])).to(tl.int32), axis=1)
    tl.atomic_add(stats_ptr + 4, tl.sum(((v >= 0) & (dup == 0)).to(tl.int32), axis=0))
    tl.atomic_add(stats_ptr + 5, 1)


def count(ids: torch.Tensor, stats: torch.Tensor) -> None:
    """K31_MM_COUNT=2 (hook, on the finish stream after the band finish): the call's row ids [T, 16] -> the layer's
    stats[4] (distinct MegaMoE rows) and stats[5] (calls), off the chain that leads to MegaMoE."""
    v = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
    n = v.numel()
    _mmcount[(1,)](v, n, stats, NB=max(16, triton.next_power_of_2(n)), num_warps=4)


@triton.jit
def _commit(score_ptr, pid_ptr, pw_ptr, pt_ptr, qsl_ptr, ns_ptr, nreq, log2lam, acc_ptr, dec_ptr, RB: tl.constexpr,
            NE: tl.constexpr, TB: tl.constexpr, K: tl.constexpr, DET: tl.constexpr = False,
            INT: tl.constexpr = False):
    j = tl.program_id(0)
    T = tl.load(pt_ptr + j)
    if T > 0:
        r = tl.arange(0, RB)
        rm = r < nreq
        q0 = tl.load(qsl_ptr + r, mask=rm, other=0).to(tl.int32)
        q1 = tl.load(qsl_ptr + r + 1, mask=rm, other=0).to(tl.int32)
        ns = tl.load(ns_ptr + r, mask=rm, other=0).to(tl.int32)
        A = tl.sum(tl.where(rm, ns, 0), axis=0)
        t = tl.arange(0, TB)
        inq = rm[None, :] & (t[:, None] >= q0[None, :]) & (t[:, None] < q1[None, :]) & \
            (t[:, None] - q0[None, :] < ns[None, :])
        acc_row = (tl.sum(inq.to(tl.int32), axis=1) > 0) & (t < T)
        eo = tl.arange(0, NE)
        em = eo < 896
        if INT:                              # K31_SCORE_INT: (score x c[A]) >> 16
            sc = tl.load(score_ptr + j * 896 + eo, mask=em, other=0)
            cA = tl.load(dec_ptr + A)
            tl.store(score_ptr + j * 896 + eo, (sc * cA) >> 16, mask=em)
        else:
            sc = tl.load(score_ptr + j * 896 + eo, mask=em, other=0.0)
            tl.store(score_ptr + j * 896 + eo, sc * tl.exp2(A.to(tl.float32) * log2lam), mask=em)
        tl.debug_barrier()
        k = tl.arange(0, K)
        off = t[:, None] * K + k[None, :]
        m2 = acc_row[:, None] & (k[None, :] < K)
        e = tl.load(pid_ptr + j * TB * K + off, mask=m2, other=-1)
        if INT:
            w2 = tl.load(pw_ptr + j * TB * K + off, mask=m2, other=0)
        else:
            w2 = tl.load(pw_ptr + j * TB * K + off, mask=m2, other=0.0)
        ok = m2 & (e >= 0)
        if INT:                              # integer adds commute: atomics in any order give the same sums
            tl.atomic_add(score_ptr + j * 896 + tl.where(ok, e, 0), w2, mask=ok)
        elif DET:
            # K31_SCORE_DET: per pick its expert's total over the accepted picks (a fixed reduction order), added once,
            # at the expert's last pick: one atomic per distinct expert, so the sum does not depend on arrival order
            N2: tl.constexpr = TB * K
            fe = tl.reshape(tl.where(ok, e, -1), (N2,))
            fw = tl.reshape(tl.where(ok, w2, 0.0), (N2,))
            i2 = tl.arange(0, N2)
            same = (fe[None, :] == fe[:, None]) & (fe[:, None] >= 0)
            tot = tl.sum(tl.where(same, fw[None, :], 0.0), axis=1)
            last = tl.max((same & (i2[None, :] > i2[:, None])).to(tl.int32), axis=1) == 0
            tl.atomic_add(score_ptr + j * 896 + tl.where(fe >= 0, fe, 0), tot, mask=(fe >= 0) & last)
        else:
            tl.atomic_add(score_ptr + j * 896 + tl.where(ok, e, 0), w2, mask=ok)
        tl.store(pt_ptr + j, 0)
        if j == 0:
            tl.atomic_add(acc_ptr, A.to(tl.int64))


def commit(score: torch.Tensor, pend_ids: torch.Tensor, pend_w2: torch.Tensor, pend_t: torch.Tensor,
           qsl: torch.Tensor, num_sampled: torch.Tensor, nreq: int, lam: float, acc: torch.Tensor,
           det: bool = None) -> None:
    """After a step's sampling: per layer with pending rows (unitk with `pend`), decay the scores by lam^A (A = the
    step's accepted tokens = sum num_sampled) and add the accepted rows' squared weights (row t of request r is
    accepted if t - qsl[r] < num_sampled[r]); acc += A (promotion credit per accepted token). One launch, no host
    sync. score [L, 896] float32, pend_ids / pend_w2 [L, R, 16] (R = 16, or a larger power of two when a step's rows
    come as several calls per layer), pend_t [L] int32."""
    import math
    det = SCORE_DET if det is None else bool(det)    # (det: K31_SCORE_DET unless the caller says)
    L, R = score.shape[0], pend_ids.shape[1]
    assert R >= 16 and R & (R - 1) == 0 and pend_w2.shape[1] == R
    integer = score.dtype == torch.int64
    assert integer == (pend_w2.dtype == torch.int64), "K31_SCORE_INT: int64 scores and int64 pending weights together"
    dec = _dec_table(score.device, R) if integer else score
    _commit[(L,)](score, pend_ids, pend_w2, pend_t, qsl, num_sampled, nreq, math.log2(lam), acc, dec,
                  RB=max(2, triton.next_power_of_2(nreq + 1)), NE=1024, TB=R, K=16, DET=det and not integer,
                  INT=integer, num_warps=8 if det else 4)


_DEC = {}


def _dec_table(dev, R: int) -> torch.Tensor:
    """owner.decay_table(R) on the device (int64 [R + 1]; a step accepts at most R rows per layer), cached."""
    key = (str(dev), R)
    if key not in _DEC:
        from .owner import decay_table
        _DEC[key] = torch.from_numpy(decay_table(R)).to(dev)
    return _DEC[key]


@triton.jit
def _own_mask_out_k(ids_ptr, own_ptr, out_ptr, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    e = tl.load(ids_ptr + off, mask=m, other=-1)
    ok = m & (e >= 0)
    keep = ok & (tl.load(own_ptr + tl.where(ok, e, 0), mask=ok, other=0) != 0)
    tl.store(out_ptr + off, tl.where(keep, e, -1), mask=m)


def mask_out(ids: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """K31_RES_PLAN under the lockstep: the call's ids with the picks of experts this station does not own dropped
    (-1), into a new tensor, so the unmasked ids stay for the pending buffers (unitk.plan's psrc) and every pick of both
    universes is scored. One kernel, as LockStep.mask's in-place one; own: int8 [896] (LockStep.mine's row)."""
    if not ids.is_contiguous():
        keep = (own[ids.clamp_min(0).long()] != 0) & (ids >= 0)
        return torch.where(keep, ids, torch.full_like(ids, -1))
    out = torch.empty_like(ids)
    n = ids.numel()
    # one block for a decode call; a prompt chunk's picks (131,072 at 8,192 rows: 410 us in one block) 1,024 a block
    block = max(16, triton.next_power_of_2(n)) if n <= 2048 else 1024
    _own_mask_out_k[(triton.cdiv(n, block),)](ids, own, out, n, BLOCK=block, num_warps=4)
    return out


def score_add_int(score: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, T: int) -> None:
    """K31_RES_PLAN's prompt path (calls of more rows than unitk plans): the layer's int64 scores decay by T tokens and
    take q^2 of every pick (ids: the unmasked ids, -1 = none), as commit() does for accepted decode rows; integer
    scatter-adds commute. score: int64 [896]."""
    c = int(_dec_host(T)[T])
    score.mul_(c)
    torch.bitwise_right_shift(score, Q_BITS, out=score)
    q = torch.clamp(torch.floor(w.float() * 65536.0), max=float(Q_MAX)).long()
    valid = ids >= 0
    score.index_add_(0, ids.long().clamp_min(0).reshape(-1), torch.where(valid, q * q, 0).reshape(-1))


_DECH = {}


def _dec_host(T: int):
    n = 1 << max(10, (int(T) - 1).bit_length())
    if n not in _DECH:
        from .owner import decay_table
        _DECH[n] = decay_table(n)
    return _DECH[n]
