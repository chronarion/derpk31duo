"""CPU check of the tick's band landings (k31_engine/residency.py, K31_RES_DET): an acknowledged entry lands through
band_key (no search of the waiting and posted entries, no posting pass) with the same result as the search path
(_det_band_seq), on random states: L layers, entries posted / waiting / acknowledged / never posted, hand-feed (victim -2),
feed (a victim), band swaps, statuses 1 (entered) and 0 (failed), with and without K31_BANK_OWN:
  same     every attribute the landing touches, and the bank / band map updates it returns, equal on both paths
  index    band_key names exactly the posted entries, after posts and landings
  fallback an entry not in band_key (or whose seq is not acknowledged yet) takes the search path and lands the same
  python3 tests/test_tick_band_cpu.py      (in the image: torch and numpy on CPU)          ("TICK BAND CPU: ALL PASS")
(K31_RES_BAND_INDEX is off by default since its port onto 1.9; the test sets residency.BAND_INDEX itself.)"""
import copy
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import residency  # noqa: E402

residency.BAND_INDEX = True                               # (K31_RES_BAND_INDEX=1: off by default; this test is its form)

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class FakeCmd:
    """The sidecar's command ring: post() gives increasing sequence numbers, poll() the acknowledgements queued."""
    def __init__(self, seq0):
        self.seq = seq0
        self.acks = []

    def post(self, idx, e, slot, rec=0):
        self.seq += 1
        return self.seq

    def poll(self):
        out, self.acks = self.acks, []
        return out


def state(rng, L=4, E=896):
    r = object.__new__(residency.Residency)
    r.st = [type("St", (), {"idx": 10 + j})() for j in range(L)]
    r.band_cmd = FakeCmd(1000)
    r.band_pending, r.band_key, r.det_acks = {}, {}, {}
    r.band_wait, r.ring_copy, r.ring_free, r.rec_ring = [], [], [], None
    r.band_coming = np.zeros((L, E), bool)
    r.band_slot = np.full((L, E), -1, np.int64)
    r.banded = np.zeros((L, E), bool)
    r.bank_slot = np.full((L, E), -1, np.int64)
    r.bank_owner = np.full((L, 64), -1, np.int64)
    r.bank_busy = np.zeros((L, 64), bool)
    r.bank_ref = np.zeros((L, 64), np.int64)
    r.resident = np.zeros((L, E), bool)
    r.bank_coming = np.zeros((L, E), bool)
    r.band_free = [[] for _ in range(L)]
    r.feed_bjobs = []
    r.n_bswap_ok = r.n_handfeed_ok = r.n_feed_ok = r.n_feed_fail = r.n_ring = r.n_ring_drive = 0
    r.n_band_back = r.n_band_unfit = r.n_band_err = 0     # (1.9's _band_ack counts these)
    for j in range(L):                                    # some bank records, some residents
        for e in rng.sample(range(E), 40):
            b = rng.randrange(64)
            if r.bank_owner[j, b] < 0:
                r.bank_owner[j, b], r.bank_slot[j, e] = e, b
        for e in rng.sample(range(E), 30):
            r.resident[j, e] = True
    used = set()
    for _ in range(rng.randrange(5, 40)):                 # entries: (j, e, slot, victim)
        j, e = rng.randrange(L), rng.randrange(E)
        if (j, e) in used:
            continue
        used.add((j, e))
        victim = rng.choice([-2, -1, rng.randrange(E)])
        w = [None, j, e, rng.randrange(118), victim]
        r.band_coming[j, e] = True
        kind = rng.random()
        if kind < 0.75:                                   # posted (its event done)
            r._band_post(w, -1)
        else:                                             # still waiting for its unmap event (never posted here)
            r.band_wait.append(w)
    for seq in list(r.band_pending):
        if rng.random() < 0.8:
            r.det_acks[seq] = rng.choice([1, 1, 1, 0])
    return r


TOUCHED = ("band_pending", "band_key", "det_acks", "band_wait", "ring_free", "band_coming", "band_slot", "banded",
           "bank_slot", "bank_owner", "feed_bjobs", "band_free", "n_bswap_ok", "n_handfeed_ok", "n_feed_ok", "n_feed_fail")


def snap(r, bupd, band_upd):
    out = {}
    for k in TOUCHED:
        v = getattr(r, k)
        out[k] = v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)
    out["bupd"], out["band_upd"] = list(bupd), list(band_upd)
    return out


def equal(a, b):
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray):
            if not np.array_equal(x, y):
                return k
        elif k == "band_wait":
            if [w[1:] for w in x] != [w[1:] for w in y]:
                return k
        elif x != y:
            return k
    return None


rng = random.Random(9)
n_fast = n_slow_same = bad_same = bad_index = bad_fall = 0
for bank_own in (False, True):
    residency.BANK_OWN = bank_own
    for trial in range(150):
        base = state(rng)
        acked = [(int(v[0]), int(v[1])) for sq, v in base.band_pending.items() if sq in base.det_acks]
        if not acked:
            continue
        j, e = rng.choice(acked)
        fast = copy.deepcopy(base)
        slow = copy.deepcopy(base)
        slow.band_key = {}                                # no index: the search path
        b1, u1, b2, u2 = [], [], [], []
        residency.Residency._det_land_band(fast, j, e, b1, u1)
        residency.Residency._det_land_band(slow, j, e, b2, u2)
        n_fast += 1
        sa, sb = snap(fast, b1, u1), snap(slow, b2, u2)
        sa.pop("band_key"), sb.pop("band_key")
        k = equal(sa, sb)
        if k is not None:
            bad_same += 1
            if bad_same <= 3:
                print(f"  differs in {k} (trial {trial}, bank_own {bank_own})")
        if fast.band_key != {(int(v[0]), int(v[1])): sq for sq, v in fast.band_pending.items()}:
            bad_index += 1
        # fallback: an acknowledged entry whose key the index has lost, and one not acknowledged until the poll
        fb = copy.deepcopy(base)
        fb.band_key.pop((j, e), None)
        b3, u3 = [], []
        residency.Residency._det_land_band(fb, j, e, b3, u3)
        sc = snap(fb, b3, u3)
        sc.pop("band_key")
        if equal(sa, sc) is not None:
            bad_fall += 1
        late = [(int(v[0]), int(v[1]), sq) for sq, v in base.band_pending.items() if sq not in base.det_acks]
        if late:
            jj, ee, sq = rng.choice(late)
            lt = copy.deepcopy(base)
            lt.band_cmd.acks = [(sq, 1)]                  # acknowledged at the search's poll
            b4, u4 = [], []
            residency.Residency._det_land_band(lt, jj, ee, b4, u4)
            n_slow_same += int(sq not in lt.band_pending and lt.band_key.get((jj, ee)) is None)

check("same", bad_same == 0, f"({n_fast} landings through band_key against the search: {bad_same} differ)")
check("index", bad_index == 0, f"(band_key against the posted entries after the landing: {bad_index} differ)")
check("fallback", bad_fall == 0 and n_slow_same > 50,
      f"(a lost key: {bad_fall} differ; entries acknowledged at the search's poll landed and unindexed: {n_slow_same})")
print(f"TICK BAND CPU: {'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
