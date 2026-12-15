"""Unit SHU for the lo2 shelf (docs/prefill.md "The lo2 shelf"; the build ahead of design review 18D section 5 row 10's
window), on one GB300: the engine's own prompt path, prompt_path.forward_prompt with K31_PROMPT_STATIC, celane.Pool and
shelf.pick, with real copies from pinned host memory, stager2's expand and merge_map, and real streams. MegaMoE and the
dense part are stand-ins; the static plan's kernel is replaced by a torch reading of its rule
(tests/test_prompt_static.py checks the kernel against the same rule).

Sections:
  bits  three layers in the order 48, 60, 72 (48 with a whole shelf, 60 none, 72 half a shelf), each with 340 records of
        its own experts in its bank, 62 of them resident (278 staged), every record distinct (synthetic hi2-k2 and lo2
        records whose codes differ by layer and expert), two forwards with the plan's scores redrawn between them (layer
        48's copies ahead, made at the end of the first forward, were chosen under the old scores). At every MegaMoE
        round each staged row is hashed and compared with its expert's reference row, made apart by one record's
        kernel (stager2.expand: 2-bit, stager2.merge: exact): exact for exactly the experts the reference choice names
        (the n greatest scores among the staged shelf experts, ties by the rank order). Budgets of 0 / 43 / 86 / 187
        records a layer, two and three buffers, the carried records first and last.
  time  eight shelf layers sharing one bank and one shelf (their bytes do not matter here), three forwards, over a dense
        stand-in of 8.0 and 6.0 ms and MegaMoE stand-ins of 1.2 / 0.7 / 0.3 ms a round (as unit M5): ms a layer (median)
        for today's lane (two buffers, no lo2), three buffers without lo2, and the shelf at 0.4 / 0.8 / 1.74 GB a layer
        with three buffers (0.8 also with two, and with the carried records last); the share of lo2 records copied ahead
        of their plan.
Output: PASS / FAIL lines, "SHU ..." lines with the numbers, and "SHU: ALL PASS" or "SHU: FAILED (...)". The script ends
itself after WATCHDOG_S (900 s).
   python3 tests/test_shelf_gpu.py            (the window wrapper win/shu.sh runs it in the image)"""
import os
import statistics
import sys
import threading
import time
import types

os.environ.setdefault("K31_MERGE_FAST", "1")           # (the duo's merge: the exact reference record by record)
os.environ.setdefault("K31_PDL", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

WATCHDOG_S = int(os.environ.get("WATCHDOG_S", "900"))


def _timeout():
    print(f"SHU: FAILED (watchdog after {WATCHDOG_S} s)", flush=True)
    os._exit(3)


_wd = threading.Timer(WATCHDOG_S, _timeout)
_wd.daemon = True
_wd.start()
T0 = time.time()

import numpy as np  # noqa: E402

import k2_testlib as tl  # noqa: E402
from k2_testlib import LAYOUT_K1, LAYOUT_K2, recfmt  # noqa: E402
from k31_engine import celane, flags, sf6, shelf, stager2  # noqa: E402
from k31_engine import prompt_path as pp  # noqa: E402

dev = torch.device("cuda")
torch.zeros(1, device=dev)
G = recfmt.geom(LAYOUT_K1)
R2 = LAYOUT_K2["record_bytes"]                         # a hi2-k2 record: 8,527,872 B
RL = recfmt.lo2_bytes(LAYOUT_K2)                       # a lo2 record: 9,289,728 B
XB = int(os.environ.get("XBLOCKS", "4864"))            # K31_PROMPT_CELANE_XBLOCKS
REPS = int(os.environ.get("REPS", "3"))
SECTIONS = (os.environ.get("SECTIONS") or "bits time").split()
E, K, ROWS = 896, 16, 128
OWN, RES = 340, 62                                     # a layer's own experts in its bank; of them resident: 278 staged
fails = []
KEEP = []                                              # pinned host memory stays mapped (and registered) to the end


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def say(msg):
    print(f"SHU {msg}", flush=True)


def setflag(name, value=None):
    if value is None:
        flags._over.pop(name, None)
    else:
        flags._over[name] = str(value)


for _n, _v in (("K31_PROMPT_STATIC", 1), ("K31_PROMPT_STATIC_ROWS", 1), ("K31_PROMPT_SPEC", 1), ("K31_PROMPT_SPEC_ROWS", 0),
               ("K31_PROMPT_CELANE", 1.0), ("K31_PROMPT_CELANE_LANES", 2), ("K31_PROMPT_CELANE_XSIDE", 1),
               ("K31_PROMPT_CELANE_XBLOCKS", XB), ("K31_PROMPT_BANK", "all"), ("K31_PROMPT_AHEAD", 0),
               ("K31_PROMPT_NOBAND", 0), ("K31_PROMPT_SUB", 0)):
    setflag(_n, _v)


class Mod:
    """The shared staging rows (rows 0-127) of the four kernel tensors as vLLM registers them, with 6-bit scale banks
    (as the duo runs, K31_SF6=1; tests/test_stager2.py's)."""

    def __init__(self, rows):
        self.w13_weight = torch.zeros((rows, 6144, 1792), dtype=torch.int8, device=dev)
        self.w2_weight = torch.zeros((rows, 3584, 1536), dtype=torch.int8, device=dev)
        self.w13_weight_scale = torch.zeros((rows, 28, 6144), dtype=torch.int32, device=dev).transpose(1, 2)
        self.w2_weight_scale = torch.zeros((rows, 24, 3584), dtype=torch.int32, device=dev).transpose(1, 2)
        self._k31_sf6 = (torch.zeros((rows, sf6.row_bytes(6144, 28)), dtype=torch.uint8, device=dev),
                         torch.zeros((rows, sf6.row_bytes(3584, 24)), dtype=torch.uint8, device=dev))


_W: dict = {}


def row_hash(mod, a: int, b: int) -> torch.Tensor:
    """int64 [b - a]: a weighted sum (wrapping) of every byte of rows a .. b - 1 of the codes and the 6-bit scale banks."""
    out = torch.zeros(b - a, dtype=torch.int64, device=dev)
    for k, t in enumerate((mod.w13_weight, mod.w2_weight) + tuple(stager2.coded(mod))):
        flat = t.reshape(t.shape[0], -1)
        n = flat.shape[1]
        if n % 8 == 0:
            words = lambda x: x.contiguous().view(torch.int64)          # noqa: E731
            L = n // 8
        else:
            words = lambda x: x.to(torch.int64)                          # noqa: E731
            L = n
        w = _W.get((k, L))
        if w is None:
            g = torch.Generator(device=dev).manual_seed(77 + k)
            w = _W[(k, L)] = torch.randint(-(1 << 62), 1 << 62, (L,), generator=g, device=dev, dtype=torch.int64)
        for r0 in range(a, b, 8):
            r1 = min(b, r0 + 8)
            out[r0 - a:r1 - a] += (words(flat[r0:r1]) * w).sum(1)
    return out


# ------------------------------------------------------------------------------------------------------- records
NU = 4
_g = torch.Generator().manual_seed(1805)
_codes = torch.randint(0, 256, (NU, 2 * G["codes"]), dtype=torch.uint8, generator=_g)
_scales = tl.synth_scales(NU, _g, wide_rows=4)
_his, _los = [], []
for _i in range(NU):
    _row = {"w13": _codes[_i, :2 * G["c13"]], "w2": _codes[_i, 2 * G["c13"]:], "w13s": _scales[_i, :G["s13"]],
            "w2s": _scales[_i, G["s13"]:]}
    _hi, _lo = tl.records_k1(_row)
    _his.append(_hi)
    _los.append(_lo)
HK2, _ok = recfmt.k1_to_k2(torch.stack(_his), LAYOUT_K2)
assert bool(_ok.all()), "a synthetic record does not fit hi2-k2"
HK2 = HK2.to(dev).contiguous()
LO = torch.stack(_los).to(dev).contiguous()
assert HK2.shape[1] == R2 and LO.shape[1] == RL


def rec(idx: int, e: int, lo: bool) -> torch.Tensor:
    """Expert e of layer idx: a base record with its code bytes changed by a stream drawn from (idx, e, half)."""
    r = (LO if lo else HK2)[e % NU].clone()
    g = torch.Generator(device=dev).manual_seed((idx * 1000 + e) * 2 + int(lo))
    r[:G["codes"]] ^= torch.randint(0, 256, (G["codes"],), generator=g, device=dev, dtype=torch.uint8)
    return r


class FakeRes:
    """residency.Residency's fields the pool and the shelf read, in K31_BANK_OWN's form."""

    def __init__(self, layers: dict):
        self.idx = sorted(layers)
        n = len(self.idx)
        Gm = max(len(st.bank) for st in layers.values())
        self.bank_own, self.skip, self.last_scores = True, None, None
        self.bank_owner = np.full((n, Gm), -1, dtype=np.int64)
        self.bank_gen = np.zeros((n, Gm), dtype=np.int64)
        self.resident = np.zeros((n, E), dtype=bool)
        self.banded = np.zeros((n, E), dtype=bool)
        self.band_slot = np.full((n, E), -1, dtype=np.int64)
        for j, i in enumerate(self.idx):
            st = layers[i]
            self.bank_owner[j, :len(st.bank)] = st.bank
            self.resident[j, st.hbm] = True

    def rescore(self, rng):
        self.last_scores = rng.integers(0, 1 << 20, size=(len(self.idx), E), dtype=np.int64)


def plan_static_t(topk_ids, row_map, band_map, places, rounds):
    """prompt_path.plan_static's rule in torch (rows [rounds, T, 16], cut [T, 16], no band slots)."""
    ids = topk_ids.long()
    valid = ids >= 0
    i = ids.clamp_min(0)
    m1 = torch.full_like(i, -1)
    nat = torch.where(valid, row_map.long()[i], m1)
    pl = torch.where(valid & (nat < 0), torch.from_numpy(places.astype(np.int64)).to(ids.device)[i], m1)
    rows = torch.stack([torch.where((pl >= r * ROWS) & (pl < (r + 1) * ROWS), pl - r * ROWS, nat if r == 0 else m1)
                        for r in range(rounds)])
    return rows.to(torch.int32), torch.where(valid & (nat < 0) & (pl < 0), -1, 0).to(torch.int32), None


pp.plan_static = plan_static_t
_noop = [lambda *a, **k: None] * pp.GROUPS
MOD = Mod(ROWS)


def layer_state(idx, own, hbm, bank_t):
    row_map = torch.full((E,), -1, dtype=torch.int32)
    for k, e in enumerate(hbm):
        row_map[e] = ROWS + k
    bank_map = torch.full((E,), -1, dtype=torch.int32)
    for k, e in enumerate(own):
        bank_map[e] = k
    return types.SimpleNamespace(idx=idx, mod=MOD, row_map=row_map.to(dev), bank_map=bank_map.to(dev), band_map=None,
                                 band_ok=True, bank_n=len(own), bank=list(own), hbm=list(hbm), band=[], strong=1,
                                 stagers=_noop, bank_ptr=bank_t.data_ptr(), bank_cpu=bank_t, layout=LAYOUT_K2,
                                 cut_mean=None)


def ref_choice(res, idx, n_max):
    lay = shelf.LAYERS.get(idx)
    if lay is None or n_max <= 0:
        return set()
    j = res.idx.index(idx)
    staged = [int(e) for e in res.bank_owner[j] if e >= 0 and not res.resident[j, e]]
    cand = [e for e in staged if lay.slot[e] >= 0]
    sc = res.last_scores
    key = (lambda e: (-int(sc[j, e]), int(lay.rank[e]))) if sc is not None else (lambda e: int(lay.rank[e]))
    return set(sorted(cand, key=key)[:n_max])


def reset_pool():
    torch.cuda.synchronize()
    celane._LANE.clear()
    celane._J.clear()
    pp._LANE_ON[0] = False
    for k in shelf.STATS:
        shelf.STATS[k] = 0


# ---------------------------------------------------------------------------------------------------------- bits
def bits():
    rng = np.random.default_rng(18)
    order = [48, 60, 72]
    frac = {48: 1.0, 60: 0.0, 72: 0.5}
    layers, refs = {}, {}
    refmod = Mod(2)
    for idx in order:
        own = sorted(rng.choice(E, OWN, replace=False).tolist())
        hbm = sorted(rng.choice(own, RES, replace=False).tolist())
        buf, bank = shelf.host_rows(OWN, R2)
        shelf.pin(bank, f"layer {idx}'s test bank")
        KEEP.append((buf, bank))
        st = layer_state(idx, own, hbm, bank)
        layers[idx] = st
        rank = rng.permutation(E).tolist()
        mem = shelf.members(own, hbm, [], rank)
        n_sh = int(len(mem) * frac[idx])
        lay = None
        if n_sh:
            lay = shelf.Layer(idx, mem[:n_sh], RL, shelf.rank_positions(mem))
            lay.buf, lay.cpu = shelf.host_rows(lay.n, RL)
            shelf.pin(lay.cpu, f"layer {idx}'s test shelf")
            lay.ptr = lay.cpu.data_ptr()
            KEEP.append(lay)
        two, exact = {}, {}
        for k, e in enumerate(own):
            h = rec(idx, e, False)
            bank[k].copy_(h)
            if e in hbm:
                continue
            stager2.expand(h.data_ptr(), R2, 1, refmod, 0, LAYOUT_K2, XB)
            two[e] = row_hash(refmod, 0, 1)
            if lay is not None and lay.slot[e] >= 0:
                lo = rec(idx, e, True)
                lay.cpu[int(lay.slot[e])].copy_(lo)
                stager2.merge(h.data_ptr(), lo.data_ptr(), refmod, 1, LAYOUT_K2)
                exact[e] = row_hash(refmod, 1, 2)
        if lay is not None:
            shelf.LAYERS[idx] = lay
        torch.cuda.synchronize()
        refs[idx] = ({e: int(v) for e, v in two.items()}, {e: int(v) for e, v in exact.items()})
    say(f"[{time.time() - T0:.0f} s] bits: layers {order}, {OWN} own experts each ({RES} resident), shelves "
        f"{ {i: shelf.LAYERS[i].n for i in shelf.LAYERS} }; references made one record at a time")
    res = FakeRes(layers)
    cfgs = [(0, 2, "first"), (86, 3, "first"), (187, 3, "first"), (86, 2, "first"), (43, 3, "last"), (187, 2, "last")]
    T = 2048
    for n_max, bufs, at in cfgs:
        reset_pool()
        setflag("K31_PROMPT_CELANE_BUFS", bufs)
        setflag("K31_PROMPT_SHELF_GB", (n_max + 0.5) * RL / 1e9)
        setflag("K31_PROMPT_SHELF_AT", at)
        snaps, bad, n_rows, n_exact = [], [], 0, 0
        for f in range(2):
            res.rescore(rng)                         # (a decision between two forwards)
            for li, idx in enumerate(order):
                st = layers[idx]
                ids = torch.from_numpy(np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.int32))
                ids_d = ids.to(dev)
                chosen = ref_choice(res, idx, n_max)
                calls = []

                def orig(mod, x, w_, rows_, shared, calls=calls):
                    calls.append((rows_.clone(), row_hash(mod, 0, ROWS)))
                    return torch.zeros(x.shape[0], 4, device=dev)
                pp.forward_prompt(MOD, st, torch.zeros(T, 4, device=dev), torch.rand(T, K, device=dev), ids_d, None,
                                  orig=orig, res=None, resv=[res], next_st=layers[order[(li + 1) % len(order)]])
                snaps.append((idx, ids, chosen, calls))
        torch.cuda.synchronize()
        for idx, ids, chosen, calls in snaps:
            two, exact = refs[idx]
            for r, (rows_, h) in enumerate(calls):
                rows_h, h = rows_.cpu(), h.cpu()
                for rho in range(ROWS):
                    es = torch.unique(ids[rows_h == rho]).tolist()
                    if not es:
                        continue
                    n_rows += 1
                    if len(es) != 1:
                        bad.append(f"layer {idx} round {r} row {rho}: experts {es[:4]} share it")
                        continue
                    e = es[0]
                    want = exact.get(e) if e in chosen else two.get(e)
                    n_exact += e in chosen
                    if want is None or int(h[rho]) != want:
                        what = "exact" if e in chosen else "2-bit"
                        bad.append(f"layer {idx} round {r} row {rho}: expert {e} ({what}) does not hold its reference")
        s = dict(shelf.STATS)
        good = not bad and n_rows > 0 and s["lo_short"] == 0 and (n_exact > 0) == (n_max > 0)
        check(f"budget {n_max} records, {bufs} buffers, carried {at}: every staged row holds its expert's reference "
              f"(exact exactly when chosen)", good,
              f"({n_rows} rows checked, {n_exact} exact; merged {s['merged']}, lo2 copied ahead and used {s['lo_ahead']} "
              f"of {s['lo_copied']}, dropped {s['lo_dropped']}, no slot {s['lo_short']}"
              + (f"; {len(bad)} bad, first: {bad[0]}" if bad else "") + ")")
    reset_pool()
    shelf.LAYERS.clear()


# ---------------------------------------------------------------------------------------------------------- time
def ms_of(fn, reps=5):
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def timing():
    rng = np.random.default_rng(31)
    own = sorted(rng.choice(E, OWN, replace=False).tolist())
    hbm = sorted(rng.choice(own, RES, replace=False).tolist())
    buf, bank = shelf.host_rows(OWN, R2)
    shelf.pin(bank, "the timing bank")
    KEEP.append((buf, bank))
    for k in range(OWN):
        bank[k].copy_(HK2[k % NU])
    mem = shelf.members(own, hbm, [], rng.permutation(E).tolist())
    lbuf, lcpu = shelf.host_rows(len(mem), RL)
    shelf.pin(lcpu, "the timing shelf")
    KEEP.append((lbuf, lcpu))
    for k in range(len(mem)):
        lcpu[k].copy_(LO[k % NU])
    order = list(range(48, 56))
    layers = {i: layer_state(i, own, hbm, bank) for i in order}
    for i in order:
        lay = shelf.Layer(i, mem, RL, shelf.rank_positions(mem))
        lay.buf, lay.cpu, lay.ptr = None, lcpu, lcpu.data_ptr()
        shelf.LAYERS[i] = lay
    res = FakeRes(layers)
    res.rescore(rng)
    A = torch.randn(8192, 7168, device=dev, dtype=torch.bfloat16)
    W = torch.randn(7168, 7168, device=dev, dtype=torch.bfloat16) * 0.01
    X = torch.randn(8192, 3584, device=dev, dtype=torch.bfloat16)
    V = torch.randn(3584, 3584, device=dev, dtype=torch.bfloat16) * 0.01
    t_d, t_m = ms_of(lambda: A @ W), ms_of(lambda: X @ V)
    mm = [max(1, round(x / t_m)) for x in (1.2, 0.7, 0.3)]
    say(f"[{time.time() - T0:.0f} s] time: 8 layers of {OWN - RES} staged records (128, 128, 22), one bank and one shelf; "
        f"dense GEMM {t_d:.3f} ms, MegaMoE GEMM {t_m:.3f} ms ({mm} a round)")
    T = 8192
    ids_d = torch.from_numpy(np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.int32)).to(dev)
    w_d = torch.rand(T, K, device=dev)
    x_d = torch.zeros(T, 4, device=dev)

    def run(dense_ms, forwards=3):
        nd = max(1, round(dense_ms / t_d))
        starts = []
        for f in range(forwards):
            for li, idx in enumerate(order):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                starts.append(ev)
                for _ in range(nd):
                    A @ W
                k = [0]

                def orig(mod, x, w_, rows_, shared, k=k):
                    for _ in range(mm[min(k[0], 2)]):
                        X @ V
                    k[0] += 1
                    return torch.zeros(x.shape[0], 4, device=dev)
                pp.forward_prompt(MOD, layers[idx], x_d, w_d, ids_d, None, orig=orig, res=None, resv=[res],
                                  next_st=layers[order[(li + 1) % len(order)]])
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        starts.append(ev)
        torch.cuda.synchronize()
        per = [starts[i].elapsed_time(starts[i + 1]) for i in range(len(starts) - 1)]
        return statistics.median(per[2:])

    cfgs = [("today: 2 buffers, no lo2", 2, 0.0, "first"), ("3 buffers, no lo2", 3, 0.0, "first"),
            ("0.4 GB, 3 buffers", 3, 0.4, "first"), ("0.8 GB, 3 buffers", 3, 0.8, "first"),
            ("1.74 GB, 3 buffers", 3, 1.74, "first"), ("0.8 GB, 2 buffers", 2, 0.8, "first"),
            ("0.8 GB, 3 buffers, last", 3, 0.8, "last")]
    out = {}
    for dense_ms in (8.0, 6.0):
        for _ in range(REPS):
            for name, bufs, gb, at in cfgs:
                reset_pool()
                setflag("K31_PROMPT_CELANE_BUFS", bufs)
                setflag("K31_PROMPT_SHELF_GB", gb)
                setflag("K31_PROMPT_SHELF_AT", at)
                run(dense_ms, 1)                         # (warm: the lane, the scratches, the kernels)
                for k in shelf.STATS:
                    shelf.STATS[k] = 0
                ms = run(dense_ms)
                s = dict(shelf.STATS)
                out.setdefault((dense_ms, name), []).append((ms, s["merged"], s["lo_ahead"], s["lo_copied"], s["layers"]))
        base = statistics.median(m[0] for m in out[(dense_ms, cfgs[0][0])])
        for name, *_ in cfgs:
            v = out[(dense_ms, name)]
            ms = statistics.median(m[0] for m in v)
            merged = v[-1][1] / max(1, v[-1][4])
            ahead = v[-1][2] / max(1, v[-1][3])
            say(f"time: dense {dense_ms} ms, {name}: {ms:.2f} ms a layer ({ms - base:+.2f} against today; "
                f"{merged:.0f} rows merged a layer; lo2 copied ahead and used {100 * ahead:.0f}%)")
    reset_pool()
    shelf.LAYERS.clear()
    return out


def main():
    try:
        if "bits" in SECTIONS:
            bits()
        if "time" in SECTIONS:
            timing()
    except Exception as ex:                            # noqa: BLE001
        import traceback
        traceback.print_exc()
        fails.append(f"{type(ex).__name__}: {str(ex)[:300]}")
    say(f"[{time.time() - T0:.0f} s] done")
    print(f"SHU: {'ALL PASS' if not fails else 'FAILED (' + '; '.join(fails[:4]) + ')'}", flush=True)
    sys.stdout.flush()
    os._exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
