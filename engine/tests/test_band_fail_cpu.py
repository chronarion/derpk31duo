"""A band entry that is not entered (CPU only, numpy, on a namespace like test_hand_feed.py): residency._band_ack with a
forced failure (status 3, a read error in the sidecar) and with an unfit record (status 2), for each kind of entry: a
feed (against a victim member), a band swap (a promoted member's slot, victim -1) and a hand-feed (a free slot, -2).
The rule: the entrant stays out of the band map, nothing maps the slot (its victim left the map before the post and
stays out; the slot may hold part of a record), the entrant's bank map entry is left alone (its picks go where an unfit
entry's go: the bank), and the slot goes to the layer's free list, which the next feed fills first, with or without
K31_HAND_FEED (until 12-14 a feed's or a swap's slot was lost for good: window D3W's B48 arm, ~8,800 of 10,204 slots
per station). The deterministic lockstep's landing (_det_land_band) takes the same path. Status 1 is the control.
  python3 engine/tests/test_band_fail_cpu.py      (in the image, no GPU; "BAND FAIL: ALL PASS")"""
import os
import sys
import types

import numpy as np

os.environ["K31_BAND_FEED"] = "0.25"
os.environ["K31_HAND_FEED"] = "1"
sys.path.insert(0, os.environ.get("ENGINE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from k31_engine import residency as R  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


N, SLOTS = 2, 10


def make(bank_own):
    """Layers 0 and 1: experts 50..59 in band slots 0..9 (layer 1: 10..19), bank records for experts 100..199 (with
    K31_BANK_OWN the band's members have bank records too, out of the device's bank map), rows for 0..49."""
    R.BANK_OWN = bank_own
    R.DET = None
    ns = types.SimpleNamespace()
    ns.bank_slot = np.full((N, 896), -1, dtype=np.int64)
    ns.bank_slot[:, 100:200] = np.arange(100)
    if bank_own:
        ns.bank_slot[:, 50:60] = np.arange(100, 110)
    ns.bank_owner = np.full((N, 120), -1, dtype=np.int64)
    for j in range(N):
        for e in np.nonzero(ns.bank_slot[j] >= 0)[0]:
            ns.bank_owner[j, ns.bank_slot[j, e]] = e
    ns.bank_busy = np.zeros((N, 120), dtype=bool)
    ns.bank_ref = np.zeros((N, 120), dtype=np.int64)
    ns.bank_coming = np.zeros((N, 896), dtype=bool)
    ns.resident = np.zeros((N, 896), dtype=bool)
    ns.resident[:, :50] = True
    ns.coming_m = np.zeros((N, 896), dtype=bool)
    ns.band_slot = np.full((N, 896), -1, dtype=np.int64)
    ns.band_slot[0, 50:60] = np.arange(SLOTS)
    ns.band_slot[1, 50:60] = np.arange(SLOTS, 2 * SLOTS)
    ns.banded = ns.band_slot >= 0
    ns.band_coming = np.zeros((N, 896), dtype=bool)
    ns.band_ok = np.ones(N, dtype=bool)
    ns.band_free = [[] for _ in range(N)]
    ns.band_wait, ns.band_pending, ns.ring_copy, ns.feed_bjobs = [], {}, [], []
    ns.ring_free = []
    ns.skip = None
    ns.cw = np.ones(N)
    ns.fcredit = np.zeros(N)
    for k in ("n_feed", "n_feed_ok", "n_feed_fail", "n_handfeed", "n_handfeed_ok", "n_bswap_ok", "n_band_back",
              "n_band_unfit", "n_band_err"):
        setattr(ns, k, 0)
    ns.det_acks, ns.det_apply = {}, {}
    ns.band_cmd = types.SimpleNamespace(in_flight=lambda: 0, poll=lambda: [])
    ns.st = [types.SimpleNamespace(idx=j + 1) for j in range(N)]
    for name in ("_band_ack", "_band_feed", "_band_busy", "_out_of_band", "_det_land_band", "_band_post_ready"):
        setattr(ns, name, types.MethodType(getattr(R.Residency, name), ns))
    return ns


def maps_slot(upd, j, slot):
    return [t for t in upd if int(t[0]) == j and int(t[2]) == slot]


def scores():
    s = np.zeros((N, 896), dtype=np.float32)
    s[:, 50:60] = np.linspace(0.01, 0.1, 10)              # band members: 50 the weakest
    s[:, 100:200] = np.linspace(0.2, 0.4, 100)
    s[:, 150] = 0.9                                       # each layer's best bank candidate
    return s


for bank_own in (False, True):
    tag = "K31_BANK_OWN=1" if bank_own else "K31_BANK_OWN=0"
    for status in (3, 2):
        what = "failed (3)" if status == 3 else "unfit (2)"
        # ---- a feed: entrant 150 against the weakest member 50 (slot 0), posted, then not entered
        ns = make(bank_own)
        ns.fcredit[:] = 1.0
        band_upd, bupd = [], []
        ns._band_feed(scores(), band_upd, bupd)
        w = [x for x in ns.band_wait if x[1] == 0]
        check(f"{tag}, feed {what}: posted against the weakest member, which left the map at once",
              len(w) == 1 and w[0][2] == 150 and w[0][3] == 0 and w[0][4] == 50 and (0, 50, -1) in band_upd and
              ns.band_slot[0, 50] == -1, f"{w} {band_upd}")
        ns.band_pending[7] = (0, 150, 0, 50, 3)                # (posted, with record ring row 3)
        ns.band_wait = [x for x in ns.band_wait if x[1] != 0]
        band_upd2, bupd2 = [], []
        ns._band_ack(*ns.band_pending.pop(7), status, bupd2, band_upd2)
        check(f"{tag}, feed {what}: the entrant is not in the band map, nothing maps slot 0",
              ns.band_slot[0, 150] == -1 and not ns.banded[0, 150] and not maps_slot(band_upd2, 0, 0) and
              not (ns.band_slot[0] == 0).any(), f"{band_upd2}")
        check(f"{tag}, feed {what}: the victim stays out of the band map",
              ns.band_slot[0, 50] == -1 and not ns.banded[0, 50])
        check(f"{tag}, feed {what}: the entrant's bank map entry is left alone (its picks go to the bank)",
              not [t for t in bupd2 if int(t[1]) == 150] and ns.bank_slot[0, 150] >= 0, f"{bupd2}")
        check(f"{tag}, feed {what}: slot 0 back on the free list, the ring row back, counted",
              ns.band_free[0] == [0] and ns.ring_free == [3] and not ns.band_coming[0, 150] and ns.n_feed_fail == 1 and
              ns.n_band_back == 1 and (ns.n_band_err, ns.n_band_unfit) == ((1, 0) if status == 3 else (0, 1)),
              f"free {ns.band_free[0]}, ring {ns.ring_free}, counters {ns.n_feed_fail} {ns.n_band_back} "
              f"{ns.n_band_err} {ns.n_band_unfit}")
        # the next feed fills the free slot first: the layer's best bank candidate, no victim (with and without
        # K31_HAND_FEED; layer 1 still has its feed going)
        for hand in (True, False):
            R.HAND_FEED = hand
            ns.band_wait = []
            ns.band_coming[:] = False
            ns.band_free[0] = [0]
            ns.fcredit[:] = 0.0
            ns._band_feed(scores(), [], [])
            w = [x for x in ns.band_wait if x[1] == 0]
            check(f"{tag}, feed {what}, K31_HAND_FEED={int(hand)}: the next feed posts slot 0 to the layer's best bank "
                  f"candidate, no victim", len(w) == 1 and w[0][3] == 0 and w[0][4] == -2 and w[0][2] == 150 and
                  ns.band_free[0] == [], f"{w}")
        R.HAND_FEED = True
        # ---- a band swap (victim -1): evicted expert 30 into promoted member 55's slot 5
        ns = make(bank_own)
        ns.band_slot[0, 55] = -1
        ns.banded[0, 55] = False
        ns.band_pending[8] = (0, 30, 5, -1, -1)
        band_upd2, bupd2 = [], []
        ns._band_ack(*ns.band_pending.pop(8), status, bupd2, band_upd2)
        check(f"{tag}, band swap {what}: nothing maps slot 5, slot back on the free list",
              not maps_slot(band_upd2, 0, 5) and not (ns.band_slot[0] == 5).any() and ns.band_free[0] == [5] and
              ns.n_band_back == 1 and ns.n_feed_fail == 0, f"{band_upd2} {ns.band_free[0]}")
        # ---- a hand-feed (-2): entrant 151 into free slot 6 (as before 12-14)
        ns = make(bank_own)
        ns.band_slot[0, 56] = -1
        ns.banded[0, 56] = False
        ns.band_pending[9] = (0, 151, 6, -2, -1)
        band_upd2, bupd2 = [], []
        ns._band_ack(*ns.band_pending.pop(9), status, bupd2, band_upd2)
        check(f"{tag}, hand-feed {what}: nothing maps slot 6, slot back on the free list, its bank record kept",
              not maps_slot(band_upd2, 0, 6) and ns.band_free[0] == [6] and ns.bank_slot[0, 151] >= 0 and
              not [t for t in bupd2 if int(t[1]) == 151], f"{band_upd2} {bupd2} {ns.band_free[0]}")
        # ---- the deterministic lockstep's landing: the same path
        ns = make(bank_own)
        R.DET = (3, 3)
        ns.band_slot[0, 52] = -1
        ns.banded[0, 52] = False
        ns.band_coming[0, 160] = True
        ns.band_pending[11] = (0, 160, 2, 52, -1)
        ns.det_acks[11] = status
        band_upd2, bupd2 = [], []
        ns._det_land_band(0, 160, bupd2, band_upd2)
        check(f"{tag}, _det_land_band, feed {what}: nothing maps slot 2, slot back on the free list",
              11 not in ns.band_pending and not maps_slot(band_upd2, 0, 2) and ns.band_free[0] == [2] and
              ns.band_slot[0, 160] == -1 and not ns.band_coming[0, 160] and ns.n_feed_fail == 1,
              f"{band_upd2} {ns.band_free[0]}")
        R.DET = None
    # ---- the control: status 1 maps the entrant into its slot and frees nothing
    ns = make(bank_own)
    ns.band_slot[0, 50] = -1
    ns.banded[0, 50] = False
    ns.band_pending[12] = (0, 150, 0, 50, -1)
    band_upd2, bupd2 = [], []
    ns._band_ack(*ns.band_pending.pop(12), 1, bupd2, band_upd2)
    check(f"{tag}, entered (1, control): the entrant maps slot 0, nothing on the free list",
          (0, 150, 0) in band_upd2 and ns.band_slot[0, 150] == 0 and ns.banded[0, 150] and ns.band_free[0] == [] and
          ns.n_band_back == 0 and ns.n_feed_ok == 1 and ((0, 150, -1) in bupd2) == bank_own, f"{band_upd2} {bupd2}")

# without K31_HAND_FEED and with no free slot, the feed's first pass stays off (today's behaviour)
R.HAND_FEED = False
ns = make(False)
ns._band_feed(scores(), [], [])
check("K31_HAND_FEED=0, no free slot: no post without a victim", not ns.band_wait, f"{ns.band_wait}")
print("BAND FAIL: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
