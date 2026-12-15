"""The lo2 shelf (k31_engine/shelf.py, K31_SHELF) and its records in the copy lane's pool (celane.Pool), CPU only.

1. The pure parts: layer_order, members, rank_positions, cut, room and size_for (automatic and exact sizes, the plain
   refusal), budget_records, choose (the greatest scores, ties and no scores by the rank order, slots without an
   expert, any input order), arrange.
2. fill() from a small store of lo2 files (4 KiB records whose bytes name their layer and expert): the members, the
   cut by size (whole layers in the fill order, the next one in part), every record's bytes, one pin per layer
   (cudaHostRegister stubbed), the self-check, the start line; an exact size that does not fit stops with SHELF_GB=N.
3. A prompt piece's static plan (K31_PROMPT_STATIC) with the shelf on simulated streams (test_celane_cpu's Sim:
   copies, expands, merges and MegaMoE calls queued per stream with their events, run in random legal orders): layers
   with and without a shelf (one in part), a residency in K31_BANK_OWN's form (resident experts keep their bank
   records), copies ahead of the plan, scores that change between forwards, bank slots rewritten under the pool.
   Every staged pick must read a row with its expert's hi2 bytes, merged with its lo2 bytes exactly when the expert
   is one of the layer's chosen (a reference choice computed apart: the n greatest scores among the staged shelf
   experts); with the budget at 0 the calls must equal those without a shelf; no unit may lack a lo2 slot; lo2
   records copied ahead must be used. Buffers 1-3, copy streams 1-2, the expand beside the stager or not, the carried
   records first or last, 6 seeds of stream order.
4. The promotion rider: shelf.record gives a shelf expert's pinned lo2 record, None for the others and with
   K31_SHELF_PROMOTE=0.
Run in the engine image, CPU only (from the repository root):
    docker run --rm --network none --cpuset-cpus 60-63 --user $(id -u):$(id -g) -e HOME=/tmp \\
        -v "$PWD/engine":/engine:ro --entrypoint nice vllm/vllm-openai:kimi-k31 -n 19 python3 /engine/tests/test_shelf_cpu.py
Exit 0 and "SHELF CPU: ALL PASS" = all cases agree.
"""
import json
import os
import random
import sys
import tempfile
import types

import numpy as np
import torch

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_celane_cpu as base  # noqa: E402  (Sim, SimStream, SimEvent, setflag; it also patches torch.cuda)
from k31_engine import celane, shelf, stager2  # noqa: E402
from k31_engine import prompt_path as pp  # noqa: E402

E, K, R = 896, 16, 128
GIB = 1 << 30
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def raises(f, *a, **kw):
    try:
        f(*a, **kw)
    except Exception as e:                                    # noqa: BLE001
        return e
    return None


# ------------------------------------------------------------------------------------------- 1. the pure parts
def part1():
    lo = shelf.layer_order("72-83,84-92,48-59,60-71")
    check("layer_order: the default fill order, 45 layers, each once",
          lo == list(range(72, 84)) + list(range(84, 93)) + list(range(48, 60)) + list(range(60, 72)) and len(set(lo)) == 45)
    check("layer_order: only the layers the engine has, in the given order; repeats once",
          shelf.layer_order("72-83,84-92,48-59,60-71", have={50, 72, 90, 100}) == [72, 90, 50]
          and shelf.layer_order("5, 3-4,5") == [5, 3, 4])
    check("layer_order: a range that runs backwards and a word are refused",
          isinstance(raises(shelf.layer_order, "9-3"), ValueError) and isinstance(raises(shelf.layer_order, "a-b"),
                                                                                    ValueError))
    m = shelf.members(range(1, 11), hbm=[2, 3], band=[4], rank=[10, 9, 3, 1, 10])
    check("members: bank less rows and band, in the rank order, then the unranked by number", m == [10, 9, 1, 5, 6, 7, 8],
          f"({m})")
    check("members: no rank file: by number", shelf.members([7, 3, 5], [], [5]) == [3, 7])
    pos = shelf.rank_positions([30, 10, 20])
    check("rank_positions: the members first in their order, everyone else after them",
          pos[30] == 0 and pos[10] == 1 and pos[20] == 2 and pos[0] >= 3 and len(set(pos.tolist())) == E)
    c1 = shelf.cut([72, 73, 48], {72: 3, 73: 0, 48: 5}, 10, 65)
    c2 = shelf.cut([72, 73, 48], {72: 3, 73: 0, 48: 5}, 10, 5)
    c3 = shelf.cut([72, 73, 48, 49], {72: 3, 73: 0, 48: 5, 49: 2}, 10, 80)
    c4 = shelf.cut([72, 48, 49], {72: 3, 48: 5, 49: 2}, 10, 30)
    check("cut: whole layers in order, the next one in part, none after it; layers without members passed over",
          c1 == {72: 3, 48: 3} and c2 == {} and c3 == {72: 3, 48: 5} and c4 == {72: 3}, f"({c1} {c2} {c3} {c4})")
    mi = {"MemAvailable": 100 * GIB}
    a, _ = shelf.room(52 * GIB, mi=mi, cg=None, reserve_gb=20)
    b, _ = shelf.room(90 * GIB, mi=mi, cg=None, reserve_gb=20)
    c, why = shelf.room(90 * GIB, mi=mi, cg=(500 * GIB, 50 * GIB), reserve_gb=20)
    d, _ = shelf.room(90 * GIB, mi={"MemAvailable": 15 * GIB}, cg=None, reserve_gb=20)
    check("room: the cap, 20 GiB of available memory kept, 4 GiB of the container's room kept, never below 0",
          a == 52 * GIB and b == 80 * GIB and c == 46 * GIB and d == 0 and "room under the engine's memory limit" in why)
    shelf.AUTO = True
    s1, w1 = shelf.size_for(60 * GIB, 52 * GIB, True, mi=mi, cg=None)
    s2, _ = shelf.size_for(60 * GIB, 52 * GIB, True, mi={"MemAvailable": 60 * GIB}, cg=None)
    s3, _ = shelf.size_for(30 * GIB, 52 * GIB, False, mi=mi, cg=None)
    e = raises(shelf.size_for, 60 * GIB, 52 * GIB, False, mi={"MemAvailable": 60 * GIB}, cg=None)
    check("size_for: automatic = what fits up to the cap; exact = the cap (or every member), refused when it does not "
          "fit, naming the size that does", s1 == 52 * GIB and s2 == 40 * GIB and s3 == 30 * GIB
          and isinstance(e, RuntimeError) and "SHELF_GB=40 or less fits" in str(e) and "SHELF_GB=0" in str(e)
          and "automatically" in w1, f"({s1 / GIB} {s2 / GIB} {s3 / GIB}; {e})")
    # an automatic shelf smaller than the full one (1.6's default, up to 52 GiB): one plain line; none when it is full,
    # within a record of it, exact (SHELF_GB=N) or when the members alone are less than the cap and all on the shelf
    R9 = 9289728
    full52 = shelf.shortfall(52 * GIB - R9 // 2, 73 * GIB, R9, [72, 73], [84], True, 52)
    short = shelf.shortfall(int(21.3 * GIB), 73 * GIB, R9, list(range(72, 84)), [84], True, 52)
    none = shelf.shortfall(0, 73 * GIB, R9, [], [], True, 52)
    exact = shelf.shortfall(int(21.3 * GIB), 73 * GIB, R9, list(range(72, 84)), [84], False, 52)
    small = shelf.shortfall(30 * GIB, 30 * GIB, R9, list(range(72, 84)), [], True, 52)
    check("shortfall: a smaller automatic shelf says what it holds and what that means; nothing when full or exact",
          full52 == "" and exact == "" and small == ""
          and short == ("lo2 shelf: 21.3 GiB of 52: layers 72-83, layer 84 in part; long prompts gain less closeness; free "
                        "host memory for the full shelf, or SHELF_GB=0 turns it off")
          and none.startswith("lo2 shelf: none of 52 GiB fits in host memory now; long prompts gain less closeness"),
          f"({full52!r} {short!r} {none!r} {exact!r} {small!r})")
    RL = 9289728
    got = []
    for v in ("0.8", "0.4", "1.74", "0", "-1"):
        base.setflag("K31_PROMPT_SHELF_GB", v)
        got.append(shelf.budget_records(RL))
    base.setflag("K31_PROMPT_SHELF_GB")
    got.append(shelf.budget_records(RL))
    check("budget_records: 0.8 GB a layer = 86 records, 0.4 = 43, 1.74 = 187, 0 or less = none; unset = 0.8",
          got == [86, 43, 187, 0, 0, 86], f"({got})")
    # choose: experts 10, 20, 30, 40, 50 on the shelf (shelf slots 0-4); rank order 50, 40, 30, 20, 10
    lay = shelf.Layer(72, [50, 10, 40, 20, 30], 64, shelf.rank_positions([50, 40, 30, 20, 10]))
    slots = [0, 1, 2, 3, 4, 5, 6]
    owners = [10, 99, 20, -1, 30, 40, 50]
    sc = np.zeros(E, dtype=np.int64)
    sc[[10, 20, 30, 40, 50, 99]] = [5, 9, 9, 1, 0, 100]
    r2 = shelf.choose(lay, slots, owners, sc, 2)
    r1 = shelf.choose(lay, slots, owners, sc, 1)
    r0 = shelf.choose(lay, slots, owners, None, 2)
    rall = shelf.choose(lay, slots, owners, sc, 50)
    rz = shelf.choose(lay, slots, owners, sc, 0)
    rf = shelf.choose(lay, slots, owners, sc.astype(np.float32), 2)
    perm = [6, 2, 0, 5, 1, 4, 3]
    rp = shelf.choose(lay, [slots[i] for i in perm], [owners[i] for i in perm], sc, 3)
    check("choose: the greatest scores, a tie by the rank order, no scores by the rank order, never an expert off the "
          "shelf or an empty slot, any input order",
          r2 == {2: 1, 4: 2} and r1 == {4: 2} and r0 == {6: 4, 5: 3} and rall == {0: 0, 2: 1, 4: 2, 5: 3, 6: 4}
          and rz == {} and rf == r2 and rp == {0: 0, 2: 1, 4: 2}, f"({r2} {r1} {r0} {rall} {rf} {rp})")
    check("arrange: the carried records first (or last), each group in its order",
          shelf.arrange([5, 1, 9, 3], {9: 0, 1: 2}) == [1, 9, 5, 3] and
          shelf.arrange([5, 1, 9, 3], {9: 0, 1: 2}, last=True) == [5, 3, 1, 9] and shelf.arrange([5, 1], {}) == [5, 1])


# ------------------------------------------------------------------------------------------- 2. fill from a store
class _Cudart:
    def __init__(self):
        self.calls = []

    def cudaHostRegister(self, ptr, n, flags):
        self.calls.append((ptr, n, flags))
        return 0


def _rec(idx, e, RL):
    b = np.full(RL, (idx * 7 + e) % 251, dtype=np.uint8)
    b[:4] = np.frombuffer(np.int32(idx).tobytes(), dtype=np.uint8)
    b[4:8] = np.frombuffer(np.int32(e).tobytes(), dtype=np.uint8)
    return b


def part2():
    RL = 4096
    layout = {"record_bytes": 8192, "lo2_record_bytes": RL}
    rng = random.Random(3)
    with tempfile.TemporaryDirectory() as d:
        layers, rank = {}, {}
        for idx in (47, 48, 49, 72, 73, 84):
            if idx != 49:                                    # (layer 49 has no lo2 file: left out)
                with open(os.path.join(d, f"L{idx:02d}.lo2"), "wb") as f:
                    for e in range(E):
                        f.write(_rec(idx, e, RL).tobytes())
            own = sorted(rng.sample(range(E), 40))
            hbm, band = own[:8], own[8:12]
            layers[idx] = types.SimpleNamespace(idx=idx, bank=own, hbm=hbm, band=band)
            rank[str(idx)] = rng.sample(range(E), E)
        rp = os.path.join(d, "rank.json")
        json.dump({"layers": rank}, open(rp, "w"))
        cud = _Cudart()
        torch_cudart = torch.cuda.cudart
        torch.cuda.cudart = lambda: cud
        logs = []
        log0 = shelf._LOG
        shelf._LOG = logs.append
        shelf.LAYERS_SPEC = "72-83,84-92,48-59,60-71"
        try:
            # members: 40 - 8 rows - 4 band = 28 a layer: 72, 73, 84 whole (84 records), 48 in part (5 of 28)
            shelf.LAYERS.clear()
            shelf.AUTO, shelf.CAP_GB = False, (84 + 5) * RL / GIB
            out = shelf.fill(layers, layout, d, rank_path=rp, selfcheck=True, mi={"MemAvailable": 100 * GIB}, cg=None)
            sizes = {i: lay.n for i, lay in out.items()}
            good = sizes == {72: 28, 73: 28, 84: 28, 48: 5}
            for idx, lay in out.items():
                st = layers[idx]
                want = shelf.members(st.bank, st.hbm, st.band, rank[str(idx)])[:lay.n]
                good &= sorted(want) == lay.experts.tolist()
                for s, e in enumerate(lay.experts.tolist()):
                    good &= np.array_equal(lay.cpu[s].numpy(), _rec(idx, e, RL)) and lay.slot[e] == s
                good &= int((lay.slot >= 0).sum()) == lay.n and lay.ptr == lay.cpu.data_ptr()
            good &= len(cud.calls) == 4 and all(n == out[i].n * RL for (_, n, _), i in zip(cud.calls, out))
            line = [m for m in logs if m.startswith("lo2 shelf: ") and "pinned" in m]
            good &= len(line) == 1 and "layers 72-73, 84" in line[0] and "layer 48 in part (5 of 28)" in line[0] \
                and any("no lo2 file for layers [49]" in m for m in logs)
            check("fill: the members of the layers in order, whole then in part, every record's bytes, one pin a layer, "
                  "the start line", good, f"({sizes}; {line[:1]})")
            # the size exact and too large: a plain refusal before anything is read
            shelf.LAYERS.clear()
            cud.calls.clear()
            shelf.CAP_GB = 1.0
            e = raises(shelf.fill, layers, layout, d, rank_path=rp, mi={"MemAvailable": 20 * GIB + 50 * RL}, cg=None)
            check("fill: an exact size that does not fit stops the start with the size that does, reading nothing",
                  isinstance(e, RuntimeError) and "SHELF_GB=0 or less fits" in str(e) and not cud.calls
                  and not shelf.LAYERS, f"({e})")
            # automatic: what the host has; a layer of 3 records after the reserve
            shelf.LAYERS.clear()
            shelf.AUTO, shelf.CAP_GB = True, 73.0
            out = shelf.fill(layers, layout, d, rank_path=rp, mi={"MemAvailable": 20 * GIB + 31 * RL}, cg=None)
            check("fill: automatic size: the most that leaves 20 GiB available (31 records: layer 72 and 3 of 73)",
                  {i: lay.n for i, lay in out.items()} == {72: 28, 73: 3}, f"({ {i: lay.n for i, lay in out.items()} })")
            # the rider
            lay = shelf.LAYERS[72]
            e_on, e_off = int(lay.experts[1]), next(e for e in range(E) if lay.slot[e] < 0)
            r_on, r_off = shelf.record(72, e_on), shelf.record(72, e_off)
            base.setflag("K31_SHELF_PROMOTE", 0)
            r_no = shelf.record(72, e_on)
            base.setflag("K31_SHELF_PROMOTE")
            check("the promotion rider: a shelf expert's lo2 record (pinned, its bytes), None off the shelf, on another "
                  "layer and with K31_SHELF_PROMOTE=0", r_on is not None and np.array_equal(r_on.numpy(), _rec(72, e_on, RL))
                  and r_off is None and r_no is None and shelf.record(47, e_on) is None)
        finally:
            torch.cuda.cudart = torch_cudart
            shelf._LOG = log0
            shelf.LAYERS.clear()


# ------------------------------------------------------------------------------------------- 3. the pool, simulated
REC = base.SIM_REC
SIM_RL = 48                                   # a lo2 record here (the hi2 one: 80 bytes)
SHELF_BASE = 1 << 52                          # the simulated shelves' addresses (layer << 40 above it)


def lo_id(idx, e):
    return 10_000_000 + idx * 1000 + e


class FakeRes:
    """residency.Residency's fields the pool and the shelf read, in K31_BANK_OWN's form: bank slot k holds own[k] for
    good (unless a test rewrites it), resident experts keep their bank records (the pool leaves them out)."""

    def __init__(self, layers):
        self.idx = sorted(layers)
        n = len(self.idx)
        G = max(len(st.bank) for st in layers.values())
        self.bank_own = True
        self.skip = None
        self.bank_owner = np.full((n, G), -1, dtype=np.int64)
        self.bank_gen = np.zeros((n, G), dtype=np.int64)
        self.resident = np.zeros((n, E), dtype=bool)
        self.banded = np.zeros((n, E), dtype=bool)
        self.band_slot = np.full((n, E), -1, dtype=np.int64)
        self.last_scores = None
        for j, idx in enumerate(self.idx):
            st = layers[idx]
            for k, e in enumerate(st.bank):
                self.bank_owner[j, k] = e
            self.resident[j, st.hbm] = True


class World:
    def __init__(self, rng, ids, G, H, shelf_layers):
        self.rng = rng
        self.layers = {}
        self.content = {}
        self.next_id = [1000]
        self.rows = [(-1, -1)] * R
        self.scratch, self.lo_scratch = {}, {}
        self.runs = []                                  # runs of consecutive slots and rows in each expand call
        self.pending = []
        self.n_tick = 0
        for idx in ids:
            own = sorted(rng.sample(range(E), G))
            perm = own[:]
            rng.shuffle(perm)
            row_map = torch.full((E,), -1, dtype=torch.int32)
            bank_map = torch.full((E,), -1, dtype=torch.int32)
            for i, e in enumerate(perm[:H]):
                row_map[e] = R + i
            for k, e in enumerate(own):
                bank_map[e] = k
                self.content[(idx, k)] = self._id()
            spare = [e for e in range(E) if e not in set(own)]
            rng.shuffle(spare)
            st = types.SimpleNamespace(idx=idx, mod=None, row_map=row_map, bank_map=bank_map, band_map=None,
                                       band_ok=True, bank_n=G, bank=list(own), hbm=perm[:H], band=[], strong=1,
                                       stagers=None, bank_ptr=base.SIM_BANK + (idx << 40), bank_cpu=None,
                                       layout=base.SIM_LAYOUT, cut_mean=None, spare=spare)
            self.layers[idx] = st
        self.res = FakeRes(self.layers)
        for idx, frac in shelf_layers.items():          # (drawn with the shelf off too: the same picks follow)
            st = self.layers[idx]
            rank = rng.sample(range(E), E)
            if frac <= 0:
                continue
            mem = shelf.members(st.bank, st.hbm, st.band, rank)
            lay = shelf.Layer(idx, mem[:max(1, int(len(mem) * frac))], SIM_RL, shelf.rank_positions(mem))
            lay.ptr = SHELF_BASE + (idx << 40)
            shelf.LAYERS[idx] = lay

    def _id(self):
        self.next_id[0] += 1
        return self.next_id[0]


class ShelfMod:
    """celane's extension on the simulated streams: a copy from a bank fills the hi2 scratch with the slot's content
    id, from a shelf the lo2 scratch with the expert's lo2 id; the expand writes (hi2 id, 0) into a row."""

    def __init__(self, world):
        self.w = world

    def copy(self, dst, src, triples):
        w, items = self.w, []
        for i in range(0, len(triples), 3):
            d, s_, nb = triples[i:i + 3]
            if src >= SHELF_BASE:
                layer = (src - SHELF_BASE) >> 40
                lay = shelf.LAYERS[layer]
                assert d % SIM_RL == 0 and s_ % SIM_RL == 0 and nb % SIM_RL == 0
                items += [("lo", dst + d + k * SIM_RL, lo_id(layer, int(lay.experts[s_ // SIM_RL + k])))
                          for k in range(nb // SIM_RL)]
            else:
                layer = (src - base.SIM_BANK) >> 40
                items += [("hi", dst + d + k * REC, (layer, s_ // REC + k)) for k in range(nb // REC)]

        def work():
            for kind, addr, v in items:
                if kind == "lo":
                    w.lo_scratch[addr] = v
                else:
                    w.scratch[addr] = w.content.get(v, -3)
        base.SIM[0].cur.push(work)
        return len(triples) // 3

    def expand_map(self, src, rec_bytes, src_idx, dst_row, bases, strides, segs, lut, blocks):
        w = self.w
        assert rec_bytes == REC and len(src_idx) == len(dst_row) <= 128 and len(set(dst_row)) == len(dst_row)
        pairs = [(src + p * REC, r_) for p, r_ in zip(src_idx, dst_row)]
        w.runs.append(1 + sum(1 for i in range(1, len(src_idx)) if src_idx[i] != src_idx[i - 1] + 1
                              or dst_row[i] != dst_row[i - 1] + 1))   # (stager2's expand: one launch a run)

        def work():
            for a, r_ in pairs:
                w.rows[r_] = (w.scratch.get(a, -2), 0)
        base.SIM[0].cur.push(work)


def sim_merge_map(world, counter):
    def merge_map(hi_ptr, hi_bytes, lo_ptr, lo_bytes, his, los, dst_rows, mod, layout, blocks):
        assert hi_bytes == REC and lo_bytes == SIM_RL and len(his) == len(los) == len(dst_rows) <= 128
        assert len(set(dst_rows)) == len(dst_rows) and all(0 <= r_ < R for r_ in dst_rows)
        trip = [(hi_ptr + p * hi_bytes, lo_ptr + q * lo_bytes, r_) for p, q, r_ in zip(his, los, dst_rows)]
        counter[0] += 1

        def work():
            for a, b, r_ in trip:
                world.rows[r_] = (world.scratch.get(a, -2), world.lo_scratch.get(b, -4))
        base.SIM[0].cur.push(work)
    return merge_map


def fake_plan_static(topk_ids, row_map, band_map, places, rounds):
    """prompt_path.plan_static's rule (tests/test_prompt_static.py's reading of it), on the host."""
    ids = topk_ids.long()
    valid = ids >= 0
    i = ids.clamp_min(0)
    nat = torch.where(valid, row_map.long()[i], torch.full_like(i, -1))
    pl = torch.where(valid & (nat < 0), torch.from_numpy(places.astype(np.int64))[i], torch.full_like(i, -1))
    rows = torch.stack([torch.where((pl >= r * R) & (pl < (r + 1) * R), pl - r * R,
                                    nat if r == 0 else torch.full_like(nat, -1)) for r in range(rounds)])
    cut = torch.where(valid & (nat < 0) & (pl < 0), -1, 0)
    return rows.to(torch.int32), cut.to(torch.int32), None


def ref_choice(world, idx, n_max):
    """The experts a piece of layer idx should carry: of the staged ones (own records, not resident) those on the shelf,
    the n_max greatest scores first, ties by the rank order (computed apart from shelf.choose)."""
    lay = shelf.LAYERS.get(idx)
    if lay is None or n_max <= 0:
        return set()
    res = world.res
    j = res.idx.index(idx)
    own = res.bank_owner[j]
    staged = [int(e) for e in own if e >= 0 and not res.resident[j, e]]
    cand = [e for e in staged if lay.slot[e] >= 0]
    sc = res.last_scores
    key = (lambda e: (-int(sc[j, e]), int(lay.rank[e]))) if sc is not None else (lambda e: int(lay.rank[e]))
    return set(sorted(cand, key=key)[:n_max])


def tick(world, rate, sim):
    """A residency tick as test_celane_pool_cpu.py's: map the rewrites of two ticks ago, then unmap some slots and queue
    their new bytes behind the main stream."""
    w, res = world, world.res
    w.n_tick += 1
    due = [x for x in w.pending if w.n_tick - x[4] >= 2]
    if due:
        sim.drain()
        for (idx, slot, e, ev, _) in due:
            assert ev.query()
            lst = w.layers[idx]
            j = res.idx.index(idx)
            lst.bank_map[e] = slot
            res.bank_owner[j, slot] = e
            res.bank_gen[j, slot] += 1
        w.pending = [x for x in w.pending if w.n_tick - x[4] < 2]
    if rate <= 0:
        return
    for idx, lst in w.layers.items():
        j = res.idx.index(idx)
        for slot in range(lst.bank_n):
            old = int(res.bank_owner[j, slot])
            if w.rng.random() >= rate or old < 0 or res.resident[j, old] or not lst.spare:
                continue
            lst.bank_map[old] = -1
            res.bank_owner[j, slot] = -1
            lst.spare.append(old)
            e = lst.spare.pop(0)
            new_id = w._id()
            ev_u = base.SimEvent()
            ev_u.record(sim.main)
            w.writer.wait_event(ev_u)
            w.writer.push(lambda idx=idx, slot=slot, new_id=new_id: w.content.__setitem__((idx, slot), new_id))
            ev_w = base.SimEvent()
            ev_w.record(w.writer)
            w.pending.append((idx, slot, e, ev_w, w.n_tick))


def run_seq(seed, n_max, bufs, lanes, xside, at_last=False, rate=0.0, forwards=3, T=180, shelf_on=True,
            scores=True, rescore=False, G=300, H=60, first_shelf=False):
    """`forwards` prompt forwards over five layers (three of them shelf layers, one in part; with first_shelf the
    first layer too, whose copies ahead are made before the decision between two forwards) -> (calls, bad, stats)."""
    rng = random.Random(seed * 7919 + 29)
    shelf.LAYERS.clear()
    for k in shelf.STATS:
        shelf.STATS[k] = 0
    ids_l = [47, 48, 72, 73, 90]
    sl = {48: 1.0, 72: 1.0, 73: 0.5, **({47: 1.0} if first_shelf else {})}
    world = World(rng, ids_l, G, H, sl if shelf_on else {k: 0 for k in sl})
    if scores:
        world.res.last_scores = np.asarray([[rng.randrange(0, 50) for _ in range(E)] for _ in ids_l], dtype=np.int64)
    sim = base.Sim(seed)
    base.SIM[0] = sim
    torch.cuda.current_stream = lambda device=None: sim.cur
    torch.cuda.Stream = lambda device=None, **kw: base.SimStream(sim)
    torch.cuda.Event = lambda **kw: base.SimEvent()
    torch.cuda.stream = base._sim_stream
    torch.cuda.synchronize = lambda device=None: sim.drain()
    pp._AH["stream"], celane._XS["stream"] = None, None
    celane._LANE.clear()
    celane._J.clear()
    pp._LANE_ON[0] = False
    celane._MOD[:] = [ShelfMod(world)]
    n_merge = [0]
    stager2.merge_map = sim_merge_map(world, n_merge)
    pp.plan_static = fake_plan_static
    world.writer = base.SimStream(sim)
    for st in world.layers.values():
        st.stagers = [lambda *a, **k: None] * pp.GROUPS
        st.mod = types.SimpleNamespace(**{n: torch.zeros(R, 16, dtype=torch.uint8) for n in
                                          ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")})
    for name, v in (("K31_PROMPT_AHEAD", 0), ("K31_PROMPT_BANK", "all"), ("K31_PROMPT_CELANE_XSIDE", int(xside)),
                    ("K31_PROMPT_CELANE", 1.0), ("K31_PROMPT_CELANE_LANES", lanes), ("K31_PROMPT_CELANE_BUFS", bufs),
                    ("K31_PROMPT_SPEC", 1), ("K31_PROMPT_SPEC_ROWS", 0), ("K31_PROMPT_STATIC", 1),
                    ("K31_PROMPT_STATIC_ROWS", 1), ("K31_PROMPT_NOBAND", 0),
                    ("K31_PROMPT_SHELF_GB", (n_max + 0.5) * SIM_RL / 1e9),
                    ("K31_PROMPT_SHELF_AT", "last" if at_last else "first")):
        base.setflag(name, v)
    calls, bad = [], []
    order = sorted(world.layers)
    for f in range(forwards):
        if f:
            for _ in range(3):
                tick(world, rate * 4, sim)
                if rng.random() < 0.5:
                    sim.drain()
            if rescore and world.res.last_scores is not None:    # a decision between two forwards
                world.res.last_scores = np.asarray([[rng.randrange(0, 50) for _ in range(E)] for _ in ids_l],
                                                   dtype=np.int64)
        for li, idx in enumerate(order):
            st = world.layers[idx]
            tick(world, rate, sim)
            ids = torch.tensor([rng.sample(range(E), K) for _ in range(T)], dtype=torch.int32)
            wts = torch.rand(T, K)
            chosen = ref_choice(world, idx, n_max)
            want = {}
            for e in set(ids.flatten().tolist()):
                b = int(st.bank_map[e])
                if int(st.row_map[e]) < 0 and b >= 0:
                    want[e] = (world.content.get((idx, b), -9), lo_id(idx, e) if e in chosen else 0)

            def orig(mod, x, w_, ids_, shared, idx=idx, want=want, ids=ids):
                rows_ = ids_.clone()

                def work():
                    got = []
                    for t in range(rows_.shape[0]):
                        for k in range(K):
                            r_ = int(rows_[t, k])
                            if 0 <= r_ < R:
                                e = int(ids[t, k])
                                if world.rows[r_] != want.get(e, (-7, -7)):
                                    bad.append(f"layer {idx}: expert {e}'s pick read row {r_} = {world.rows[r_]}, "
                                               f"want {want.get(e)}")
                                got.append((t, k, world.rows[r_]))
                    calls.append((idx, rows_.clone(), got[:64]))
                base.SIM[0].cur.push(work)
                return torch.zeros(x.shape[0], 4, dtype=torch.float64)

            nxt = world.layers[order[(li + 1) % len(order)]]
            pp.forward_prompt(st.mod, st, torch.zeros(T, 4), wts, ids, None, orig=orig, res=None, resv=[world.res],
                              next_st=nxt)
            if rng.random() < 0.5:
                sim.drain()
    sim.drain()
    stats = dict(shelf.STATS)
    stats["merge_launches"] = n_merge[0]
    pool = celane._LANE[0].pool if celane._LANE and getattr(celane._LANE[0], "pool", None) is not None else None
    stats["NL"] = pool.NL if pool is not None else 0
    stats["max_runs"] = max(world.runs) if world.runs else 0
    stats.update({"pool_" + k: v for k, v in (pool.n.items() if pool is not None else ())})
    return calls, bad, stats


def same_calls(a, b):
    return len(a) == len(b) and all(x[0] == y[0] and torch.equal(x[1], y[1]) and x[2] == y[2] for x, y in zip(a, b))


def part3():
    n, failed = 0, []
    cfgs = [(1, 1, False, False), (2, 2, True, False), (3, 2, True, False), (3, 1, False, True), (2, 1, True, True),
            (3, 2, False, False)]
    for n_max in (86, 20, 200):
        for bufs, lanes, xside, at_last in cfgs:
            for rate, rescore in ((0.0, False), (0.0, True), (0.03, True)):
                for seed in range(2):
                    n += 1
                    try:
                        _, bad, s = run_seq(seed, n_max, bufs, lanes, xside, at_last, rate=rate, rescore=rescore)
                    except AssertionError as e:
                        failed.append(f"n {n_max} bufs {bufs} lanes {lanes} xside {xside} last {at_last} rate {rate}: "
                                      f"assert {e}")
                        continue
                    tag = f"n {n_max} bufs {bufs} lanes {lanes} xside {xside} last {at_last} rate {rate} seed {seed}"
                    if bad:
                        failed.append(f"{tag}: {bad[0]}")
                    elif s["merged"] == 0 or s["lo_short"]:
                        failed.append(f"{tag}: {s['merged']} merged, {s['lo_short']} without a lo2 slot")
                    elif s["NL"] != bufs * min(R, n_max):
                        failed.append(f"{tag}: lo2 scratch of {s['NL']} slots")
    check(f"static pieces with the shelf on simulated streams: every staged pick reads its expert's hi2 bytes, merged "
          f"with its lo2 bytes exactly when chosen; every unit had its lo2 slots ({n} runs)", not failed,
          f"({len(failed)} failing: {'; '.join(failed[:4])})" if failed else "")
    # budget 0 and no shelf: the same calls, nothing merged, no lo2 scratch
    ok, detail = True, []
    for seed in range(3):
        for bufs, lanes, xside, at_last in cfgs[:4]:
            a, bad_a, sa = run_seq(seed, 0, bufs, lanes, xside, at_last, rate=0.03, rescore=True)
            b, bad_b, sb = run_seq(seed, 86, bufs, lanes, xside, at_last, rate=0.03, rescore=True, shelf_on=False)
            good = not bad_a and not bad_b and same_calls(a, b) and sa["merged"] == 0 and sa["NL"] == 0 \
                and sa["merge_launches"] == 0 and sb["merge_launches"] == 0
            ok &= good
            if not good:
                detail.append(f"seed {seed} bufs {bufs}: {len(a)} / {len(b)} calls, {sa['merged']} merged, NL {sa['NL']}")
    check("budget 0 = no shelf: the same MegaMoE calls reading the same rows; no merge, no lo2 scratch", ok,
          "(" + "; ".join(detail[:3]) + ")" if detail else "")
    # copies ahead carry lo2 and are used; scores that change between forwards drop some, never wrongly
    _, bad, s = run_seq(1, 86, 3, 2, True, rate=0.0, rescore=False, forwards=4, first_shelf=True)
    check("lo2 records copied ahead of the plan are used; none dropped while the scores stand still; one run of "
          "slots and rows in every expand",
          not bad and s["lo_ahead"] > 0 and s["lo_dropped"] == 0 and 0 <= s["lo_copied"] - s["lo_ahead"] <= 86
          and s["max_runs"] == 1, f"({s['lo_ahead']} of {s['lo_copied']} used (the last forward's copies ahead for a "
                                  f"next one are not), {s['lo_dropped']} dropped, "
                                  f"{s['merged']} merged, most runs in an expand {s['max_runs']})")
    drop = ok2 = 0
    for seed in range(4):
        for bufs in (1, 2, 3):
            _, bad2, s2 = run_seq(seed, 30, bufs, 2, True, rate=0.0, rescore=True, forwards=4, first_shelf=True)
            ok2 += not bad2 and s2["lo_ahead"] > 0
            drop += s2["lo_dropped"]
    check("a decision between two forwards: the first layer's lo2 copied ahead under the old scores is dropped where "
          "the new choice differs, and the rows stay right", ok2 == 12 and drop > 0,
          f"({ok2} of 12 runs right, {drop} lo2 records dropped)")
    # no scores yet: the rank order
    _, bad, s = run_seq(2, 40, 2, 2, True, scores=False)
    check("no decision yet (no scores): the shelf's rank order chooses; the rows are right", not bad and s["merged"] > 0,
          f"({s['merged']} merged)")
    # one merge launch per unit at most
    _, bad, s = run_seq(0, 86, 3, 2, True, forwards=2)
    units = s["pool_layers"]
    check("at most one merge launch a unit (the carried records lead the order)",
          not bad and 0 < s["merge_launches"] <= 3 * units, f"({s['merge_launches']} launches, {units} layer calls)")


def main():
    torch.set_num_threads(1)
    part1()
    part2()
    part3()
    print(f"SHELF CPU: {'ALL PASS' if not fails else f'FAIL ({len(fails)} checks, first: ' + '; '.join(fails[:3]) + ')'}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
