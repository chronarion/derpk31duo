"""k31_engine.cpupool (K31_POOL, the Grace pool's engine-side wrapper) on the CPU: no GPU. Needs
engine/band/libcpustage.so (./build.sh or engine/pool/build.sh) and at least 2 cores (with 3 or more the pool leaves
one for this process).

Run in the engine image, from engine/ (the CPU set picks the pool's cores: the highest ones, up to 4 threads):
    docker run --rm --network none --cpuset-cpus 67-69 --user $(id -u):$(id -g) -e HOME=/tmp \
        -v "$PWD":/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 /engine/tests/test_cpupool.py
Exit 0 and "CPUPOOL: PASS" =
  1. from_env without K31_POOL=1 returns None and starts nothing (the default path);
  2. the library's segment layout equals the module's (cpustage_layout), the magic is written;
  3. start(): the process's other threads move to the host cores, each pool thread is pinned to its own core;
  4. jobs posted through the ring (1 / 2 / 3 / 8 records, 1-5 rows) give rows bit-equal to run_single on the same
     records; a refused job (bad slot) reports status 1; jobs held and released run in order (FIFO); land() and
     result() address the right slot; next_seq() is above every tag seen; stats() count what happened;
  5. selfcheck() passes; a pool on a core outside the CPU set does not start;
  6. from_env with K31_POOL=1: banks registered from (idx, bank, nrec), started, self-check line, cpupool.POOL set.
  7. sparse jobs (engine/pool/cpustage_sparse.h): the mask helpers (mask_from_keep / keep_from_mask / unit_mask /
     mask_from_energy / mask_cost); run_sparse without masks and with all-ones masks = run_single bit for bit; masked
     neurons' activations are +0 and the work counters are what the masks say; jobs through the ring with the layer's
     mask table, unit masks, neuron masks and the gate-first rule bit-equal to run_sparse on the same masks; the
     header's gate-first word; a bad gate-first parameter refused; set_slot_mask; the sparse counters.
  8. hi2-k2 records (recfmt.py): the library's encoder writes the reference encoder's bytes and its unpacking gives
     the hi2-k1 record back (records with exception entries too); run_single / run_sparse and jobs through the ring on
     hi2-k2 records, scales read in place and unpacked first, bit-equal to the hi2-k1 kernel on the same experts; a
     bank of the other format is refused; from_env on a hi2-k2 store; late.decode_hi2 reads both formats.
On an x86-64 host: build the library with `engine/pool/build.sh emu OUT` and copy OUT/emu/libcpustage.so to
engine/band/ (the intrinsics as scalar code, the same results).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
os.environ.pop("K31_POOL", None)
from k31_engine import cpupool as cp  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def make_bank(n, seed):
    """n synthetic hi2-k1 records: random codes, scale bytes 110-121 (a few 0: empty blocks)."""
    rng = np.random.default_rng(seed)
    bank = np.empty((n, cp.REC_BYTES), dtype=np.uint8)
    codes = 3584 * 768 + 6144 * 896
    for e in range(n):
        bank[e, :codes] = rng.integers(0, 256, size=codes, dtype=np.uint8)
        sc = rng.integers(110, 122, size=cp.REC_BYTES - codes, dtype=np.uint8)
        sc[rng.integers(0, sc.size, size=40)] = 0
        bank[e, codes:] = sc
    return bank


def rows(rng, T):
    x = (rng.standard_normal((T, cp.H)) * 0.5).astype(np.float32)
    x[:, 64:96] = 0.0
    return x


def weights(rng, n, T):
    w = np.zeros((n, T), dtype=np.float32)
    for p in range(n):
        w[p, rng.integers(0, T, size=1 + int(rng.integers(0, min(T, 3))))] = rng.uniform(0.02, 0.3)
    return w


def same(a, b):
    return np.array_equal(np.ascontiguousarray(a).view(np.uint32), np.ascontiguousarray(b).view(np.uint32))


# 1. the default path
check("from_env without K31_POOL", cp.from_env([(7, None, 0)]) is None and cp.POOL is None)

cpus = sorted(os.sched_getaffinity(0))
if len(cpus) < 2:
    print("CPUPOOL: need at least 2 cores")
    sys.exit(1)
nt = min(4, len(cpus) - 1)
core0 = cpus[-nt]
if cpus[-nt:] != list(range(core0, core0 + nt)):
    nt, core0 = 1, cpus[-1]
host = set(cpus) - set(range(core0, core0 + nt))

# 2. layout
pool = cp.CpuPool(threads=nt, core0=core0)
check("segment magic", pool.word(0) == cp.MAGIC and pool.word(8) == cp.SEG_BYTES, f"{pool.word(0):#x}")
bank = make_bank(6, 1)
pool.set_layer(7, bank)
pool.set_layer(9, bank, 3)
rng_m = np.random.default_rng(99)                       # 7: layer 8 = the same bank with a mask table
table = np.stack([cp.mask_from_energy(rng_m.random(cp.NEURONS), pairs_per_unit=4) for _ in range(6)])
pool.set_layer(8, bank)
pool.set_masks(8, table)

# 3. start and pinning
pool.start(host)
masks = {}
for tid in os.listdir("/proc/self/task"):
    try:
        masks[int(tid)] = os.sched_getaffinity(int(tid))
    except ProcessLookupError:
        pass
pinned = sorted(next(iter(m)) for m in masks.values() if len(m) == 1 and next(iter(m)) >= core0)
others = [m for m in masks.values() if not (len(m) == 1 and next(iter(m)) >= core0)]
check("pool threads pinned one per core", pinned == list(range(core0, core0 + nt)), f"{pinned}")
check("other threads on the host cores", all(m == host for m in others), f"{len(others)} threads")
check("running word", pool.stats()["running"] == 1)

# 4. jobs through the ring against run_single
rng = np.random.default_rng(5)
seq, bad, njobs = pool.next_seq(), 0, 0
for P in (1, 2, 3, 8):
    for T in (1, 3, 5):
        slots = [int(s) for s in rng.integers(0, 6, size=P)]
        x, w = rows(rng, T), weights(rng, P, T)
        want = pool.run_single([bank[s] for s in slots], x, w)
        tg = pool.post(seq, 7, slots, x, w)
        st = pool.wait(tg, 30.0)
        ok = st == 0 and same(pool.result(tg, T), want)
        bad += not ok
        njobs += 1
        seq += 1
check("ring jobs bit-equal to run_single", bad == 0, f"{njobs - bad} of {njobs}")
# what post() wrote (the library's own header and quantizer) against job_header / planar_index / run_single's rows
slots, x, w = [3, 1, 4], rows(rng, 5), weights(rng, 3, 5)
pool.hold(True)
time.sleep(0.002)
tg = pool.post(seq, 7, slots, x, w)
s = seq % cp.NSLOT
hdr = pool.u8[cp.OFF_JOB + s * cp.JOB_BYTES:cp.OFF_JOB + s * cp.JOB_BYTES + cp.JOB2_BYTES]
_, xq, xe = pool.run_single([bank[i] for i in slots], x, w, want_q=True)
xo = cp.OFF_X + s * cp.X_STRIDE
xp = pool.u8[xo:xo + 5 * cp.H].view(np.int8).reshape(5, cp.H)
check("job_header equals the library's header", np.array_equal(hdr, cp.job_header(tg, slots, w, 5, 7)))
check("slot rows: row-planar int8 + exponent bytes", np.array_equal(xp[:, cp.planar_index()], xq)
      and np.array_equal(pool.u8[xo + cp.X_OFF_E:xo + cp.X_OFF_E + 5 * cp.KB].reshape(5, cp.KB), xe))
pool.hold(False)
check("that job runs", pool.wait(tg, 30.0) == 0)
seq += 1
njobs += 1
x, w = rows(rng, 2), weights(rng, 1, 2)
tg = pool.post(seq, 7, [6], x, w)
seq += 1
check("a bad slot is refused", pool.wait(tg, 30.0) == 1)
tg = pool.post(seq, 9, [4], x, w)                       # layer 9 holds 3 records
seq += 1
check("a slot beyond the layer's records is refused", pool.wait(tg, 30.0) == 1)
s0 = pool.stats()
pool.hold(True)
time.sleep(0.002)
jobs = []
for k in range(3):
    slots = [int(s) for s in rng.integers(0, 6, size=2)]
    x, w = rows(rng, 4), weights(rng, 2, 4)
    jobs.append((pool.post(seq, 7, slots, x, w), pool.run_single([bank[s] for s in slots], x, w)))
    seq += 1
pool.hold(False)
okq = all(pool.wait(tg, 30.0) == 0 for tg, _ in jobs) and all(same(pool.result(tg, 4), want) for tg, want in jobs)
s1 = pool.stats()
check("held jobs run in order", okq and s1["done"] - s0["done"] == 3 and s1["queue_max"] >= 2,
      f"queue_max {s1['queue_max']}")
fake = rng.standard_normal((3, cp.H)).astype(np.float32)
ft = cp.tag(seq + 5, 11, 3)
pool.land(ft, fake, 0)
check("land / result / done address the tag's slot",
      same(pool.result(ft, 3), fake) and pool.done((seq + 5) % 4) == (ft, 0))
check("next_seq above every tag", pool.next_seq() == seq + 6, f"{pool.next_seq()} vs {seq + 6}")
st = pool.stats()
check("stats", st["refused"] == 2 and st["done"] == njobs + 3 and st["picks"] > 0 and st["mean_job_us"] > 0,
      f"{st}")

# 7. sparse jobs
F = cp.FLAG_OUT_BF16
keep = rng_m.random((6, cp.NEURONS)) < 0.3
m6 = cp.mask_from_keep(keep)
check("mask words round-trip", m6.dtype == np.uint32 and m6.shape == (6, cp.MASK_WORDS)
      and np.array_equal(cp.keep_from_mask(m6), keep) and bool(m6[0, 2] >> 5 & 1) == bool(keep[0, 69]))
en = rng_m.random(cp.NEURONS)
pe = en.reshape(cp.UNITS, cp.UNIT_PAIRS, 2).sum(-1)
k4 = cp.keep_from_mask(cp.mask_from_energy(en, pairs_per_unit=4)).reshape(cp.UNITS, cp.UNIT_PAIRS, 2)
top4 = np.sort(np.argsort(-pe, axis=1, kind="stable")[:, :4], axis=1)
check("mask_from_energy: the 4 strongest pairs of every unit, whole pairs",
      np.array_equal(k4[..., 0], k4[..., 1]) and all(np.array_equal(np.nonzero(k4[u, :, 0])[0], top4[u])
                                                     for u in range(cp.UNITS)))
kp = cp.keep_from_mask(cp.mask_from_energy(en, pairs=384)).reshape(-1, 2)
check("mask_from_energy: the 384 strongest pairs of the record",
      int(kp[:, 0].sum()) == 384 and np.array_equal(kp[:, 0], kp[:, 1])
      and pe.reshape(-1)[kp[:, 0]].min() >= pe.reshape(-1)[~kp[:, 0]].max())
mu = cp.mask_from_energy(en, pairs_per_unit=4, units=72)
ku = cp.keep_from_mask(mu).reshape(cp.UNITS, 32)
check("mask_from_energy: 72 units", int(ku.any(-1).sum()) == 72 and set(ku.sum(-1).tolist()) == {0, 8})
close = lambda a, b: abs(a - b) < 1e-9  # noqa: E731
mpar = cp.mask_from_energy(en, pairs_per_unit=4, parity=True)
kpar = cp.keep_from_mask(mpar).reshape(cp.UNITS, cp.UNIT_PAIRS, 2)[..., 0]
check("mask_from_energy: 4 pairs of one parity per unit, the better parity",
      all(kpar[u].sum() == 4 and len(set(np.nonzero(kpar[u])[0] % 2)) == 1 for u in range(cp.UNITS))
      and all(pe[u][kpar[u]].sum() >= max(np.sort(pe[u, par::2])[-4:].sum() for par in (0, 1)) - 1e-12
              for u in range(cp.UNITS)))
check("mask_cost", close(cp.mask_cost(None), 1.0) and close(cp.mask_cost(None, 4), (2 / 3) * (20 / 32) + 1 / 3)
      and close(cp.mask_cost(mpar), (2 / 3) * 0.25 + (1 / 3) * 0.75)
      and close(cp.mask_cost(cp.mask_from_keep(np.tile(np.arange(32) < 16, 96))), (2 / 3) * 0.5 + 1 / 3)
      and close(cp.mask_cost(mu), (2 / 3) * 0.75 * 0.25 + (1 / 3) * 0.75 *
                (0.5 + 0.5 * cp.keep_from_mask(mu).reshape(96, 8, 4).any(1).sum() / (72 * 4)))
      and close(cp.work_cost(cp.L1_PAIRS, cp.L2_UNITS, cp.L2_PLANES), 1.0))
slots, x, w = [1, 4, 2], rows(rng_m, 5), weights(rng_m, 3, 5)
recs3 = [bank[i] for i in slots]
full = pool.run_single(recs3, x, w)
o1, wk1 = pool.run_sparse(recs3, x, w)
o2, wk2 = pool.run_sparse(recs3, x, w, masks=np.full((3, cp.MASK_WORDS), 0xFFFFFFFF, dtype=np.uint32))
check("run_sparse without masks, and with all-ones masks = run_single",
      same(o1, full) and same(o2, full) and wk1 == wk2 == (3 * cp.L1_PAIRS, 3 * cp.L2_UNITS, 3 * cp.L2_PLANES),
      f"{wk1} {wk2}")
msk = np.stack([cp.mask_from_energy(rng_m.random(cp.NEURONS), pairs_per_unit=k) for k in (4, 8, 2)])
o3, wk3, act = pool.run_sparse(recs3, x, w, masks=msk, want_act=True)
kept3 = cp.keep_from_mask(msk)
used3 = w != 0
check("masked activations are +0, kept ones are there",
      not act[~np.broadcast_to(kept3[:, None, :], act.shape)].any() and not act[~used3].any()
      and all(np.count_nonzero(act[p, t]) > 0.9 * kept3[p].sum() for p in range(3) for t in range(5) if used3[p, t]))
check("the job's work is what the masks say", wk3[:2] == (cp.UNITS * 2 * (4 + 8 + 2), 3 * cp.L2_UNITS)
      and wk3[2] == int(kept3.reshape(3, cp.UNITS, 8, 4).any(2).sum())
      and close(cp.work_cost(*wk3), sum(cp.mask_cost(m) for m in msk)), f"{wk3}")
o4, wk4 = pool.run_sparse(recs3[:1], x, w[:1], masks=mpar[None])
check("a one-parity mask reads half the planes", wk4 == (cp.UNITS * 8, cp.UNITS, 2 * cp.UNITS), f"{wk4}")
check("a masked job differs from the full one", not same(o3, full))
seq = pool.next_seq()
s0 = pool.stats()
tg = pool.post(seq, 8, slots, x, w, flags=F | cp.FLAG_MASK_TABLE)
seq += 1
check("ring job with the layer's mask table = run_sparse on those rows",
      pool.wait(tg, 30.0) == 0 and same(pool.result(tg, 5), pool.run_sparse(recs3, x, w, masks=table[slots])[0]))
tg = pool.post(seq, 7, slots, x, w, flags=F | cp.FLAG_MASK_TABLE)
seq += 1
check("the table flag on a layer without a table: the full job", pool.wait(tg, 30.0) == 0 and same(pool.result(tg, 5), full))
units = rng_m.random((3, cp.UNITS)) < 0.5
tg = pool.post(seq, 7, slots, x, w, flags=F | cp.FLAG_MASK_UNITS, umasks=cp.unit_mask(units))
seq += 1
want_u, wk_u = pool.run_sparse(recs3, x, w, masks=cp.mask_from_keep(np.repeat(units, 32, axis=-1)))
check("ring job with unit masks", pool.wait(tg, 30.0) == 0 and same(pool.result(tg, 5), want_u)
      and wk_u == (int(units.sum()) * 32, int(units.sum()), int(units.sum()) * 4), f"{wk_u}")
pool.hold(True)
time.sleep(0.002)
tg = pool.post(seq, 8, slots, x, w, flags=F | cp.FLAG_MASK_TABLE | cp.FLAG_MASK_NEURONS | cp.FLAG_GATE_KEEP,
               nmasks=m6[:3], gate_keep=3)
sl = seq % cp.NSLOT
hdr = pool.u8[cp.OFF_JOB + sl * cp.JOB_BYTES:cp.OFF_JOB + sl * cp.JOB_BYTES + cp.JOB2_BYTES].copy()
xo = cp.OFF_X + sl * cp.X_STRIDE + cp.X_OFF_NMASK
nm_seen = pool.u8[xo:xo + 3 * cp.MASK_WORDS * 4].view(np.uint32).reshape(3, cp.MASK_WORDS).copy()
pool.hold(False)
seq += 1
check("job_header with the gate-first word equals the library's header; neuron masks in the activation slot",
      np.array_equal(hdr, cp.job_header(tg, slots, w, 5, 8, flags=F | cp.FLAG_MASK_TABLE | cp.FLAG_MASK_NEURONS |
                                        cp.FLAG_GATE_KEEP, gate_keep=3)) and np.array_equal(nm_seen, m6[:3]))
check("ring job with table + neuron masks + the gate-first rule",
      pool.wait(tg, 30.0) == 0 and same(pool.result(tg, 5), pool.run_sparse(recs3, x, w, masks=table[slots] & m6[:3],
                                                                             gate_keep=3)[0]))
tg = pool.post(seq, 7, slots, x, w, flags=F | cp.FLAG_GATE_KEEP, gate_keep=17)
seq += 1
check("a gate-first parameter above 16 is refused", pool.wait(tg, 30.0) == 1)
pool.set_slot_mask(8, slots[0], msk[1])                 # slot 1 of layer 8 "holds another record" now
pool.set_slot_mask(8, slots[1], None)
t2 = table[slots].copy()
check("set_slot_mask writes the table's rows", np.array_equal(t2[0], msk[1]) and bool((t2[1] == 0xFFFFFFFF).all()))
tg = pool.post(seq, 8, slots, x, w, flags=F | cp.FLAG_MASK_TABLE)
seq += 1
check("ring job after set_slot_mask", pool.wait(tg, 30.0) == 0
      and same(pool.result(tg, 5), pool.run_sparse(recs3, x, w, masks=t2)[0]))
s1 = pool.stats()
check("sparse counters", s1["sparse"] - s0["sparse"] == 4 and s1["refused"] - s0["refused"] == 1
      and 0 < s1["work_share"] < 1 and s1["l1_pairs"] > s0["l1_pairs"], f"{s1}")

# 5. self-check; a pool that cannot pin
r0 = pool.stats()["resets"]
us = pool.selfcheck(7)
check("selfcheck", us > 0, f"{us:.0f} us")
fresh = pool.door() == 0 and all(pool.done(s) == (0, 0) for s in range(cp.NSLOT)) and pool.next_seq() == 1
check("selfcheck leaves a fresh ring the pool has followed", fresh and pool.stats()["resets"] == r0 + 1)
slots, x, w = [2, 5], rows(rng, 5), weights(rng, 2, 5)
tg = pool.post(1, 7, slots, x, w)
check("a sender starting at 1 after the self-check is served",
      pool.wait(tg, 30.0) == 0 and same(pool.result(tg, 5), pool.run_single([bank[i] for i in slots], x, w)))
pool.stop()
check("stopped", pool.stats()["running"] == 0)
outside = next((c for c in range(1024) if c not in set(cpus)), None)
if outside is not None:
    p2 = cp.CpuPool(threads=1, core0=outside)
    try:
        p2.start()
        check("a core outside the CPU set refuses to start", False)
        p2.stop()
    except RuntimeError as e:
        check("a core outside the CPU set refuses to start", "not all in" in str(e))

# 6. from_env
os.environ.update({"K31_POOL": "1", "K31_POOL_THREADS": str(nt), "K31_POOL_CORE0": str(core0)})
lines = []
p3 = cp.from_env([(7, bank, 6), (8, None, 0), (9, bank, 2)], log=lines.append)
check("from_env started", p3 is not None and cp.POOL is p3 and p3.started and sorted(p3.layers) == [7, 9],
      lines[0] if lines else "")
check("from_env self-check", bool(lines) and "bit-equal" in lines[0])
p3.stop()

# 8. hi2-k2 records (packed block scales): the same experts in both formats give the same bits
import torch  # noqa: E402
from k31_engine import late, recfmt  # noqa: E402


def make_bank_k2able(n, seed):
    """n hi2-k1 records hi2-k2 can hold: every scale row a level and 1-4 values from it; then a few bytes outside
    their row's window (a far value, or 0), at most four per 128-row tile, in half of the records."""
    rng = np.random.default_rng(seed)
    codes = 3584 * 768 + 6144 * 896
    bank = np.empty((n, cp.REC_BYTES), dtype=np.uint8)
    for e in range(n):
        bank[e, :codes] = rng.integers(0, 256, size=codes, dtype=np.uint8)
        o = codes
        for rows_, kq in ((6144, 28), (3584, 24)):
            level = rng.integers(109, 118, size=(1, rows_, 1))
            span = rng.integers(1, 5, size=(1, rows_, 1))
            v = level + rng.integers(0, 4, size=(kq, rows_, 4)) % span
            if e % 2 == 1:
                for tile in rng.choice(rows_ // 128, size=9, replace=False):
                    for _ in range(int(rng.integers(1, 5))):
                        r = 128 * int(tile) + int(rng.choice([0, 127, int(rng.integers(0, 128))]))
                        v[int(rng.integers(0, kq)), r, int(rng.integers(0, 4))] = int(rng.choice([0, 96, 140, 200]))
            bank[e, o:o + kq * rows_ * 4] = v.astype(np.uint8).reshape(-1)
            o += kq * rows_ * 4
    return bank


LAY = late._LAYOUT
bank1 = make_bank_k2able(6, 21)
t2, ok2 = recfmt.k1_to_k2(torch.from_numpy(bank1), LAY)              # the reference encoder (torch)
bank2 = np.ascontiguousarray(t2.numpy())
check("k2: the test records fit hi2-k2 (reference encoder)", bool(ok2.all()) and bank2.shape[1] == cp.REC_BYTES_K2)
nexc = sum(len(x) for x in recfmt.exceptions(t2, LAY))
check("k2: the test records hold exception entries", nexc >= 20, f"{nexc} entries")
pk = cp.CpuPool(threads=1, core0=core0, fmt=cp.K1)                   # library calls only: never started
enc = [pk.k1_to_k2(bank1[e]) for e in range(6)]
check("k2: the library's encoder writes the reference encoder's bytes",
      all(over == 0 and np.array_equal(r, bank2[e]) for e, (r, over) in enumerate(enc)))
dec = [pk.k2_to_k1(bank2[e]) for e in range(6)]
check("k2: the pool's unpacking gives back the hi2-k1 records", all(st == 0 and np.array_equal(r, bank1[e])
                                                                    for e, (r, st) in enumerate(dec)))
w1 = late.decode_hi2(torch.from_numpy(bank1[1]))
w2 = late.decode_hi2(torch.from_numpy(bank2[1]))
check("k2: late.decode_hi2 of a hi2-k2 record = of its hi2-k1 record", all(torch.equal(a, b) for a, b in zip(w1, w2)))
rng8 = np.random.default_rng(88)
cases = []
for P, T in ((1, 1), (2, 5), (5, 5), (8, 5), (3, 8)):
    slots, x, w = [int(v) for v in rng8.integers(0, 6, size=P)], rows(rng8, T), weights(rng8, P, T)
    cases.append((slots, x, w, pk.run_single([bank1[i] for i in slots], x, w)))
mk = np.stack([cp.mask_from_energy(rng8.random(cp.NEURONS), pairs_per_unit=5) for _ in range(6)])
sp_want, _ = pk.run_sparse([bank1[i] for i in cases[2][0]], cases[2][1], cases[2][2], masks=mk[cases[2][0]],
                           gate_keep=6)
for mode in cp.K2_MODES:
    p8 = cp.CpuPool(threads=nt, core0=core0, fmt=cp.K2, k2_mode=mode)
    check(f"k2 {mode}: record size", p8.rec_bytes == cp.REC_BYTES_K2 and p8.lib.cpustage_record_bytes() == cp.REC_BYTES_K2)
    ok = all(same(p8.run_single([bank2[i] for i in slots], x, w), want) for slots, x, w, want in cases)
    sp, _ = p8.run_sparse([bank2[i] for i in cases[2][0]], cases[2][1], cases[2][2], masks=mk[cases[2][0]], gate_keep=6)
    check(f"k2 {mode}: run_single / run_sparse bit-equal to hi2-k1", ok and same(sp, sp_want))
    try:
        p8.set_layer(7, bank1)
        check(f"k2 {mode}: a hi2-k1 bank is refused", False)
    except ValueError as e:
        check(f"k2 {mode}: a hi2-k1 bank is refused", "hi2-k2" in str(e))
    p8.set_layer(7, bank2)
    p8.start(host)
    bad, seq = 0, p8.next_seq()
    for rep in range(2):
        for slots, x, w, want in cases:
            tg = p8.post(seq, 7, slots, x, w)
            bad += not (p8.wait(tg, 60.0) == 0 and same(p8.result(tg, x.shape[0]), want))
            seq += 1
    check(f"k2 {mode}: ring jobs bit-equal to the hi2-k1 kernel", bad == 0, f"{2 * len(cases) - bad} of {2 * len(cases)}")
    check(f"k2 {mode}: selfcheck", p8.selfcheck(7) > 0)
    p8.stop()
cp.POOL = None
os.environ["K31_POOL_K2"] = "unpack"
lines = []
p9 = cp.from_env([(7, bank2, 6)], log=lines.append, fmt=cp.K2)
check("k2: from_env on a hi2-k2 store (K31_POOL_K2=unpack)", p9 is not None and p9.fmt == cp.K2 and
      p9.k2_mode == "unpack" and bool(lines) and "bit-equal" in lines[0] and "hi2-k2" in lines[0],
      lines[0] if lines else "")
p9.stop()
cp.POOL = None
try:
    cp.from_env([(7, bank1, 6)], log=lines.append, fmt=cp.K2)
    check("k2: from_env refuses a bank of the other format", False)
except ValueError as e:
    check("k2: from_env refuses a bank of the other format", "hi2-k2" in str(e))
cp.POOL = None
del os.environ["K31_POOL_K2"]
pk = cp.CpuPool(threads=1, core0=core0, fmt=cp.K1)                   # back to hi2-k1
slots, x, w, want = cases[1]
check("k2: back on hi2-k1", pk.rec_bytes == cp.REC_BYTES and same(pk.run_single([bank1[i] for i in slots], x, w), want))

print("CPUPOOL: PASS" if not fails else f"CPUPOOL: FAIL ({', '.join(fails)})")
sys.exit(0 if not fails else 1)
