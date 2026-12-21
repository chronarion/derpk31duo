"""K31_DUO_MODES: which experts this station's residency works for, in the two modes of duomode.py.

In the lockstep (LOCK) a station computes its own half of the experts, so its residency brings only those in: `skip`
(the other station's half) is set, and with K31_RES_PLAN=1 the rows follow one plan that both stations make alike. A
station alone (HOME) computes every pick, so there the half of the experts it had nothing to do with must come into
its rows, the RTX's band and the bank like any others:

  set_mode(res, False)   nothing is skipped and the plan rests: the rows follow the scores as one station's do. With
                         K31_BANK_OWN (a bank of own records only) the other half's best are read into the slots of own
                         experts that also have a row or a place in the band, as fast as the drive reads (feed)
  set_mode(res, True)    the lockstep's rules again; records of the other half make room for the own ones
  begin_epoch(res)       a lockstep starts: with the plan, both stations go on from the same state whatever they did
                         alone (no scores, no credit, the start sets, tick 0), and the rows that differ from this
                         station's start set are brought back by the plan's own machinery, largest gains first
  feed(res)              before every forward: the next refills of set_mode's list, at most what may be in flight

Called by duomode.py on the engine's thread between forwards. It changes attributes of the Residency and, for the tick,
residency.PLAN; residency.py itself does not know the modes. (tests/test_resmode_cpu.py)"""
import json
import os
import sys
import types

import numpy as np
import torch

from . import owner
from . import residency as R

_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def _state(res) -> dict:
    st = getattr(res, "_k31_mode", None)
    if st is None:                                   # (as bound at load: the lockstep's)
        st = res._k31_mode = {"lock": True, "skip": res.skip, "plan": R.PLAN, "PB": res.PB, "tick0": 0, "alone": False,
                              "queue": [], "n": 0, "then": None}
    return st


def _bank_promote() -> float:
    return float(os.environ.get("K31_BANK_PROMOTE", "") or 0.08)


def set_mode(res, lock: bool) -> None:
    st = _state(res)
    if bool(lock) == st["lock"]:
        return
    if hasattr(res, "split_discard"):                # (K31_RES_SPLIT: a decision not committed yet is dropped)
        res.split_discard()
    st["lock"], st["queue"], st["then"] = bool(lock), [], None
    if not lock:
        st["tick0"] = res.n_tick
        res.skip, res.own_drain = None, False
        R.PLAN = False
        res.plan_wait = []                           # (swaps not started: their victims still hold their rows)
        res.plan_late = {}
        res.credit[:] = res.bcredit[:] = 0
        if R.BANK_OWN and res.G:
            res.PB, st["then"] = 0.0, _bank_promote()         # (the usual refills once the list is through)
            _list(res, st, st["skip"], lambda own: res.resident | res.banded)
        return
    res.skip, R.PLAN, res.PB = st["skip"], st["plan"], st["PB"]
    st["alone"] |= res.n_tick > st["tick0"]
    if not st["alone"]:
        return                                       # (nothing was served alone: as bound at load)
    res.own_drain = True                             # the own experts' records first: the other half's make room
    if R.BANK_OWN and res.G:                         # ... and no own record for another, until each has its slot again
        res.PB = _bank_promote()
        res._bank_swaps = types.MethodType(_bank_swaps_own, res)
        _list(res, st, ~st["skip"], lambda own: st["skip"])


def _rank(res) -> np.ndarray:
    """[layers, 896]: each expert's place in the start-up's rank order (K31_RANK), for experts without scores."""
    n = len(res.st)
    pos = np.broadcast_to(np.arange(896), (n, 896)).copy()
    try:
        raw = json.load(open(os.environ.get("K31_RANK", "")))
        rk = raw.get("layers", raw)
        for j, i in enumerate(res.idx):
            o = np.asarray(rk[str(i)], dtype=np.int64)
            pos[j, o] = np.arange(o.size)
    except (OSError, KeyError, ValueError):
        pass
    return pos


def _list(res, st: dict, want: np.ndarray, give) -> None:
    """The refills to make: in every layer its wanted experts without any place here, the best scored first, each with
    a slot whose record can go (give(...) [layers, 896]: the experts whose records can); every layer's first one, then
    every layer's second, ... st["ok"] is asked again when a refill's turn comes."""
    st["ok"] = give
    sc = res.last_scores if res.last_scores is not None else np.zeros((len(res.st), 896))
    pos, can = _rank(res), give(None)
    nowhere = want & ~(res.resident | res.coming_m | res.banded | res.bank_coming) & (res.bank_slot < 0)
    out = []
    for j in range(len(res.st)):
        e = np.nonzero(nowhere[j])[0]
        e = e[np.lexsort((pos[j, e], -sc[j, e].astype(np.float64)))]
        own = res.bank_owner[j, :res.Gl[j]]
        s = np.nonzero((own < 0) | can[j, np.maximum(own, 0)])[0]
        out += [(k, j, int(a), int(b)) for k, (a, b) in enumerate(zip(e, s))]
    out.sort(reverse=True)                           # (taken from the end)
    st["queue"], st["n"] = out, len(out)
    if out:
        _LOG(f"K31_DUO_MODES: {len(out)} records to read into the bank "
             f"({'this' if st['lock'] else 'the other'} station's half)")


def feed(res) -> None:
    st = getattr(res, "_k31_mode", None)
    if st is None or not st["queue"]:
        return
    if R.DET is not None and res.det_step % R.DET[0]:
        return                                       # (the next tick starts no refills)
    q, can = st["queue"], st["ok"](None)
    room = 3 * res._caps()[1] - len(res.bank_flight) - len(res.feed_bjobs)
    while q and room > 0:
        _k, j, e, slot = q.pop()
        own = int(res.bank_owner[j, slot])
        if own >= 0 and not can[j, own] or res.bank_busy[j, slot] or res.bank_ref[j, slot] > 0 or \
                res.resident[j, e] or res.coming_m[j, e] or res.banded[j, e] or res.bank_coming[j, e] or \
                res.bank_slot[j, e] >= 0:
            continue
        res.feed_bjobs.append((j, e, slot))
        room -= 1
    if not q:
        if st["then"] is not None:
            res.PB, st["then"] = st["then"], None
        _LOG(f"K31_DUO_MODES: the last of {st['n']} records for the bank is being read")


def _bank_swaps_own(res, scores, bupd, bjobs) -> None:
    """Residency._bank_swaps with the own experts' slots left alone (K31_BANK_OWN)."""
    if res.skip is None:
        return R.Residency._bank_swaps(res, scores, bupd, bjobs)
    n = np.arange(len(res.st))[:, None]
    own = (res.bank_owner >= 0) & ~res.skip[n, np.maximum(res.bank_owner, 0)]
    busy = res.bank_busy.copy()
    res.bank_busy |= own
    try:
        R.Residency._bank_swaps(res, scores, bupd, bjobs)
    finally:
        res.bank_busy[own] = busy[own]


def _restart(res) -> None:
    """The residency's counters and the scores as at start_serving(); what is being read lands when it would have."""
    torch.cuda.synchronize()                         # (idle: no step's bookkeeping may still add to the scores)
    for t in (res.score, res.stats, res.acc, res.pend_w2, res.pend_t):
        t.zero_()
    res.pend_ids.fill_(-1)
    res.acc_seen = res.eager_tokens = 0
    res.credit[:] = res.bcredit[:] = res.fcredit[:] = 0
    res.last_scores = res.last_stats = None
    res.ring_tail = res.ring_head
    s = res.det_step
    res.det_apply = {k: max(0, at - s) for k, at in res.det_apply.items()}
    res.plan_late = {}
    res.det_step, res.det_tok, res.det_ring_step = 0, 0, [-1] * R.RING


def begin_epoch(res) -> None:
    """(after set_mode(res, True))"""
    if not R.PLAN or res.plan is None:
        return                                       # each station's rows are its own business: nothing to agree on
    if hasattr(res, "split_discard"):                # (K31_RES_SPLIT: the old plan's decision dropped before the new one)
        res.split_discard()
    _restart(res)
    owners, start, me, _cks = res.plan_args
    res.plan = owner.Plan(owners, start, res.P, res.cw, P=R.DET[0], D=R.DET[1], max_pending=R.PLAN_FLIGHT)
    wait = []
    for j in range(len(res.st)):
        have = res.resident[j] | res.coming_m[j]
        ins, outs = np.nonzero(start[me][j] & ~have)[0], np.nonzero(have & ~start[me][j])[0]
        wait += [(j, int(e), int(v), R.DET[1]) for e, v in zip(ins, outs)]
    res.plan_wait = wait
    res._plan_word_write()
    if wait:
        _LOG(f"K31_DUO_MODES: {len(wait)} rows to bring back from what this station held alone")
