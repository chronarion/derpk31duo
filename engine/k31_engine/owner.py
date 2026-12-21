"""Expert ownership for the sharded lockstep: every routed expert of every MoE layer has exactly one owner station in
0 .. N - 1, given by a fixed function of (layer, expert) against per-layer split thresholds, so every station knows
who computes every pick without exchanging a pick list.

  u(L, e)      a 32-bit mix of (layer, expert): murmur3's finalizer of ((L << 10) | e) ^ SEED (the same on any host)
  owner(L, e)  for N = 2: 0 (station A) when u(L, e) < theta[L] * 2^32 / Q, else 1 (station B);
               for N >= 2: count of k in 0 .. N - 2 with u(L, e) >= theta[L, k] * 2^32 / Q, where
               0 <= theta[L, 0] <= ... <= theta[L, N - 2] <= Q (Q = 4096), e.g. uniform N = 3 splits at 1365, 2731
  table        int8 [layers, 896], the same bytes on every station; checksum() (64-bit FNV-1a over theta and the table)
               rides in the exchange headers: stations with different tables show different checksums

Split changes are a function of the identical pick stream, decided by every station at the same step and applied at a
later named step (Schedule): rebalance() moves each layer's thresholds towards target shares of the layer's load (any
per-expert load every station holds identically, e.g. the planner's decayed routing-weight scores), at most `max_move`
steps per decision, never inside a dead band; the experts that change owner are known to all (moved()): the new owner
loads them during the lead, and until the apply step the old owner computes them.
All arithmetic is integer or float64 numpy in a fixed order: the same inputs give the same bytes on every station.
"""
import time

import numpy as np

E = 896
SEED = 0x5EEDD0E5
Q = 4096                         # split resolution: theta in 0 .. Q
_SHIFT = 32 - 12                 # log2(2^32 / Q)


def rank_name(u: int) -> str:
    """Short label for rank u (0 -> 'A', 1 -> 'B', 2 -> 'C', ...)."""
    return chr(65 + u) if 0 <= u < 26 else f"R{u}"


def mix32(x: np.ndarray) -> np.ndarray:
    """murmur3's 32-bit finalizer, elementwise on uint32 values (as uint64 to keep the products exact)."""
    x = np.asarray(x, dtype=np.uint64) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def hash_u(layers, seed: int = SEED) -> np.ndarray:
    """uint64 [len(layers), 896] holding u(L, e) < 2^32."""
    L = np.asarray(list(layers), dtype=np.uint64)[:, None]
    e = np.arange(E, dtype=np.uint64)[None, :]
    return mix32(((L << 10) | e) ^ np.uint64(seed & 0xFFFFFFFF))


def _fnv64_py(*arrays) -> int:
    """fnv64's definition, in Python."""
    h = 0xCBF29CE484222325
    for a in arrays:
        b = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
        # 8 bytes at a time with a fixed tail: fast enough for a few hundred KB, and the same on any host
        n8 = b.size // 8
        w = b[:n8 * 8].view(np.uint64)
        for v in w.tolist():
            h ^= v
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        for v in b[n8 * 8:].tolist():
            h ^= v
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


# K31_FNV_NATIVE=1 (1.10's tick item (c); off by default): fnv64 by k31_fnv64 in libk31host.so (csrc/k31host.c, built by
# build.sh into engine/band; K31_HOST_LIB names another copy): the same words, xors, multiplies and tail as the Python
# loop, ~10 us for the plan's ~48 KB instead of ~1-1.5 ms on the decision tick's host path. Checked against the Python
# loop on fixed vectors at first use; on a mismatch, or without the library, the Python loop serves (and says so once).
_NAT = {"tried": False, "lib": None}


def _native():
    if _NAT["tried"]:
        return _NAT["lib"]
    _NAT["tried"] = True
    import os
    import sys
    if os.environ.get("K31_FNV_NATIVE", "0") != "1":
        return None
    path = os.environ.get("K31_HOST_LIB", "") or \
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "band", "libk31host.so")
    try:
        import ctypes
        lib = ctypes.CDLL(path)
        lib.k31_fnv64.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
        lib.k31_fnv64.restype = ctypes.c_uint64
    except Exception as ex:                                  # noqa: BLE001
        sys.stderr.write(f"K31 K31_FNV_NATIVE: {path} not usable ({type(ex).__name__}: {ex}); the plan hash in Python\n")
        return None
    rng = np.random.default_rng(20261219)                  # (known answers: lengths around the 8-byte words and tail)
    vecs = [rng.integers(0, 256, size=n, dtype=np.uint8) for n in (0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1000, 4099)]
    vecs += [np.array([0xFF] * 13, dtype=np.uint8), np.packbits(rng.integers(0, 2, size=(2, 3, 896)).astype(bool)),
             np.array([-1, 3, 1 << 62], dtype="<i8")]
    ok = all(_fnv64_lib(lib, v) == _fnv64_py(v) for v in vecs) and _fnv64_lib(lib, *vecs) == _fnv64_py(*vecs)
    if not ok:
        sys.stderr.write(f"K31 K31_FNV_NATIVE: {path} disagrees with the Python loop on the fixed vectors; the plan "
                         f"hash in Python\n")
        return None
    _NAT["lib"] = lib
    sys.stderr.write(f"K31 K31_FNV_NATIVE: the plan hash by {path} (its known answers match the Python loop)\n")
    return lib


def _fnv64_lib(lib, *arrays) -> int:
    h = 0xCBF29CE484222325
    for a in arrays:
        b = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
        h = int(lib.k31_fnv64(h, b.ctypes.data, b.size))
    return h


def native_on() -> bool:
    """Whether fnv64 runs natively (K31_FNV_NATIVE=1, the library found and its known answers right)."""
    return _native() is not None


def fnv64(*arrays, python: bool = False) -> int:
    """64-bit FNV-1a over the arrays' bytes in order (a desync checksum, not a cryptographic one): each array's bytes as
    the host's 64-bit words in order (xor, then multiply by the FNV prime modulo 2^64), then its tail bytes one at a
    time; the hash runs on from one array to the next. python: the Python loop whatever K31_FNV_NATIVE says."""
    lib = None if python else _native()
    if lib is None:
        return _fnv64_py(*arrays)
    return _fnv64_lib(lib, *arrays)


def _quant(s: float) -> int:
    return int(round(min(max(float(s), 0.0), 1.0) * Q))


class Owners:
    """The owner table of the MoE layers `layers` (sorted layer indices) across `n_ranks` >= 2 stations.
    `split`: for N = 2, a float (station A's share, default 0.5) or {layer: float}; for N >= 2, a sequence of N - 1
    ordered cumulative fractions in [0, 1] (default uniform k / N), {layer: sequence}, or [layers, N - 1]."""

    def __init__(self, layers, split=None, seed: int = SEED, n_ranks: int = None):
        self.layers = sorted(int(L) for L in layers)
        self._j = {L: j for j, L in enumerate(self.layers)}
        self.seed = seed
        self.u = hash_u(self.layers, seed)
        if split is None:
            nr = 2 if n_ranks is None else int(n_ranks)
            if not 2 <= nr <= 127:
                raise ValueError(f"Owners: n_ranks={nr} (expected 2..127)")
            self.n_ranks = nr
            if nr == 2:
                self.theta = np.full(len(self.layers), _quant(0.5), dtype=np.int64)
            else:
                row = [_quant(k / nr) for k in range(1, nr)]
                self.theta = np.broadcast_to(np.array(row, dtype=np.int64), (len(self.layers), nr - 1)).copy()
        elif isinstance(split, dict):
            if n_ranks is None:
                if split:
                    v0 = next(iter(split.values()))
                    nr = 2 if np.ndim(v0) == 0 else len(v0) + 1
                else:
                    nr = 2
            else:
                nr = int(n_ranks)
            if not 2 <= nr <= 127:
                raise ValueError(f"Owners: n_ranks={nr} (expected 2..127)")
            self.n_ranks = nr
            if nr == 2:
                sp = [split.get(L, 0.5) for L in self.layers]
                self.theta = np.array([_quant(x[0] if np.ndim(x) > 0 else x) for x in sp], dtype=np.int64)
            else:
                dflt = tuple(k / nr for k in range(1, nr))
                rows = []
                for L in self.layers:
                    v = split.get(L, dflt)
                    if np.ndim(v) == 0 or len(v) != nr - 1:
                        raise ValueError(f"Owners: layer {L} split {v!r} does not have {nr - 1} thresholds")
                    rows.append([_quant(x) for x in v])
                self.theta = np.array(rows, dtype=np.int64).reshape(len(self.layers), nr - 1)
        elif np.ndim(split) == 0:
            nr = 2 if n_ranks is None else int(n_ranks)
            if nr != 2:
                raise ValueError(f"Owners: scalar split={split} requires n_ranks=2, got {nr}")
            self.n_ranks = 2
            self.theta = np.full(len(self.layers), _quant(float(split)), dtype=np.int64)
        else:
            arr = np.asarray(split, dtype=np.float64)
            if arr.ndim == 1:
                m = arr.shape[0]
                nr = m + 1 if n_ranks is None else int(n_ranks)
                if not 2 <= nr <= 127 or m != nr - 1:
                    raise ValueError(f"Owners: split length {m} does not match n_ranks={nr}")
                self.n_ranks = nr
                if nr == 2:
                    self.theta = np.full(len(self.layers), _quant(arr[0]), dtype=np.int64)
                else:
                    row = [_quant(x) for x in arr.tolist()]
                    self.theta = np.broadcast_to(np.array(row, dtype=np.int64), (len(self.layers), nr - 1)).copy()
            elif arr.ndim == 2:
                if arr.shape[0] != len(self.layers):
                    raise ValueError(f"Owners: split has {arr.shape[0]} rows for {len(self.layers)} layers")
                m = arr.shape[1]
                nr = m + 1 if n_ranks is None else int(n_ranks)
                if not 2 <= nr <= 127 or m != nr - 1:
                    raise ValueError(f"Owners: split width {m} does not match n_ranks={nr}")
                self.n_ranks = nr
                if nr == 2:
                    self.theta = np.array([_quant(x) for x in arr[:, 0].tolist()], dtype=np.int64)
                else:
                    self.theta = np.array([[_quant(x) for x in row] for row in arr.tolist()], dtype=np.int64)
            else:
                raise ValueError(f"Owners: split has shape {arr.shape}")
        self.table = self.table_of(self.theta)

    def _theta2d(self, theta: np.ndarray) -> np.ndarray:
        th = np.asarray(theta, dtype=np.int64)
        if th.ndim == 1 and self.n_ranks == 2:
            th = th[:, None]
        if th.shape != (len(self.layers), self.n_ranks - 1):
            raise ValueError(f"Owners: theta shape {th.shape} != {(len(self.layers), self.n_ranks - 1)}")
        if th.size and (int(th.min()) < 0 or int(th.max()) > Q):
            raise ValueError(f"Owners: theta out of range 0..{Q}")
        if self.n_ranks > 2 and th.size and (np.diff(th, axis=1) < 0).any():
            raise ValueError("Owners: theta thresholds must be non-decreasing per layer")
        return th

    def table_of(self, theta: np.ndarray) -> np.ndarray:
        """int8 [layers, 896]: owner rank in 0 .. n_ranks - 1."""
        if self.n_ranks == 2:
            th = np.asarray(theta, dtype=np.int64)
            if th.ndim == 2 and th.shape[1] == 1:
                th = th[:, 0]
            if th.shape != (len(self.layers),):
                raise ValueError(f"Owners: theta shape {th.shape} != {(len(self.layers),)}")
            if th.size and (int(th.min()) < 0 or int(th.max()) > Q):
                raise ValueError(f"Owners: theta out of range 0..{Q}")
            bound = th.astype(np.uint64)[:, None] << np.uint64(_SHIFT)
            return (self.u >= bound).astype(np.int8)
        th = self._theta2d(theta)
        bounds = th.astype(np.uint64)[:, :, None] << np.uint64(_SHIFT)
        return (self.u[:, None, :] >= bounds).sum(axis=1, dtype=np.int8)

    def owner(self, layer: int, expert: int) -> int:
        """Owner rank in 0 .. n_ranks - 1 for MoE layer `layer` and expert `expert`."""
        return int(self.table[self._j[int(layer)], int(expert)])

    def checksum(self) -> int:
        return fnv64(self.theta.astype("<i8"), self.table)

    def owned(self, station: int) -> np.ndarray:
        """bool [layers, 896]: the experts station `station` (0 .. n_ranks - 1) owns."""
        s = int(station)
        if not 0 <= s < self.n_ranks:
            raise ValueError(f"Owners: station {s} out of range 0..{self.n_ranks - 1}")
        return self.table == s

    def shares(self, load: np.ndarray) -> np.ndarray:
        """float64 [layers, n_ranks]: each station's share of each layer's load; 1 / n_ranks for a layer with none."""
        ld = np.asarray(load, dtype=np.float64)
        tot = ld.sum(axis=1)
        denom = np.where(tot > 0, tot, 1.0)
        dflt = 1.0 / self.n_ranks
        return np.stack([np.where(tot > 0, np.where(self.table == r, ld, 0.0).sum(axis=1) / denom, dflt)
                         for r in range(self.n_ranks)], axis=1)

    def share(self, load: np.ndarray, station: int = 0) -> np.ndarray:
        """float64 [layers]: station `station` (0 .. n_ranks - 1)'s share of each layer's load (1 / n_ranks for a
        layer with none)."""
        s = int(station)
        if not 0 <= s < self.n_ranks:
            raise ValueError(f"Owners: station {s} out of range 0..{self.n_ranks - 1}")
        ld = np.asarray(load, dtype=np.float64)
        tot = ld.sum(axis=1)
        a = np.where(self.table == s, ld, 0.0).sum(axis=1)
        return np.where(tot > 0, a / np.where(tot > 0, tot, 1.0), 1.0 / self.n_ranks)

    def rebalance(self, load: np.ndarray, target=None, max_move: int = 64, dead: float = 0.02) -> np.ndarray:
        """The next theta (a new array; the table is not changed): per layer, thresholds within max_move steps of the
        current ones whose shares of `load` are nearest `target`; layers whose shares are within `dead` of target keep
        theta. Ties go to the smaller move, then to the lower threshold."""
        ld = np.asarray(load, dtype=np.float64)
        if self.n_ranks == 2:
            tgt = np.broadcast_to(np.asarray(0.5 if target is None else target, dtype=np.float64), (len(self.layers),))
            cur = self.share(ld)
            new = self.theta.copy()
            for j in range(len(self.layers)):
                if abs(cur[j] - tgt[j]) <= dead:
                    continue
                tot = ld[j].sum()
                if tot <= 0:
                    continue
                # A's load as a function of theta: experts sorted by u; owner A when u < theta << SHIFT
                order = np.argsort(self.u[j], kind="stable")
                cum = np.concatenate([[0.0], np.cumsum(ld[j][order])])
                us = self.u[j][order]
                lo, hi = max(0, int(self.theta[j]) - max_move), min(Q, int(self.theta[j]) + max_move)
                cand = np.arange(lo, hi + 1, dtype=np.int64)
                nA = np.searchsorted(us, cand.astype(np.uint64) << np.uint64(_SHIFT), side="left")
                err = np.abs(cum[nA] / tot - tgt[j])
                mv = np.abs(cand - self.theta[j])
                best = np.lexsort((cand, mv, np.round(err, 12)))[0]
                new[j] = cand[best]
            return new
        L, N = len(self.layers), self.n_ranks
        if target is None:
            rtgt = np.full((L, N), 1.0 / N, dtype=np.float64)
            ctgt = np.cumsum(rtgt, axis=1)[:, :-1]
        else:
            t = np.asarray(target, dtype=np.float64)
            if t.ndim >= 1 and t.shape[-1] == N:
                rtgt = np.broadcast_to(t, (L, N))
                ctgt = np.cumsum(rtgt, axis=1)[:, :-1]
            elif t.ndim >= 1 and t.shape[-1] == N - 1:
                ctgt = np.broadcast_to(t, (L, N - 1))
                rtgt = np.diff(np.concatenate([np.zeros((L, 1)), ctgt, np.ones((L, 1))], axis=1), axis=1)
            else:
                raise ValueError(f"Owners.rebalance: target shape {t.shape} incompatible with n_ranks={N}")
        cur = self.shares(ld)
        new = self.theta.copy()
        for j in range(L):
            if np.max(np.abs(cur[j] - rtgt[j])) <= dead:
                continue
            tot = ld[j].sum()
            if tot <= 0:
                continue
            order = np.argsort(self.u[j], kind="stable")
            cum = np.concatenate([[0.0], np.cumsum(ld[j][order])])
            us = self.u[j][order]
            for k in range(N - 1):
                lo = max(0 if k == 0 else int(new[j, k - 1]), int(self.theta[j, k]) - max_move)
                hi = min(Q, int(self.theta[j, k]) + max_move)
                cand = np.arange(lo, hi + 1, dtype=np.int64)
                n_le = np.searchsorted(us, cand.astype(np.uint64) << np.uint64(_SHIFT), side="left")
                err = np.abs(cum[n_le] / tot - ctgt[j, k])
                mv = np.abs(cand - self.theta[j, k])
                best = np.lexsort((cand, mv, np.round(err, 12)))[0]
                new[j, k] = cand[best]
        return new

    def moved(self, theta_new: np.ndarray) -> np.ndarray:
        """int8 [layers, 896]: (new_owner + 1) in 1 .. n_ranks where an expert changed owner, 0 elsewhere."""
        t1 = self.table_of(theta_new)
        return np.where(self.table != t1, t1.astype(np.int16) + 1, 0).astype(np.int8)

    def apply(self, theta_new: np.ndarray) -> None:
        if self.n_ranks == 2:
            th = np.asarray(theta_new, dtype=np.int64)
            if th.ndim == 2 and th.shape[1] == 1:
                th = th[:, 0]
            self.table = self.table_of(th)
            self.theta = th.copy()
        else:
            th = self._theta2d(theta_new)
            self.table = self.table_of(th)
            self.theta = th.copy()


class Schedule:
    """Split changes at named steps: a decision at every step S with S % period == 0 (S >= period) takes effect at
    S + lead. Every station calls step(S, load) with the same S and the same load and gets the same answers."""

    def __init__(self, owners: Owners, period: int = 4096, lead: int = 512, target=None, max_move: int = 64,
                 dead: float = 0.02):
        assert lead < period, "one decision in flight at a time"
        self.o, self.period, self.lead = owners, period, lead
        self.target, self.max_move, self.dead = target, max_move, dead
        self.pending = None                      # (apply step, theta)
        self.log = []                            # (decision step, apply step, experts moved, checksum after)

    def step(self, S: int, load=None):
        """Call once per step, in order. Returns ('apply', moved) at an apply step (the table has changed),
        ('decide', moved) at a decision step (what will change at S + lead: the new owners start loading), else
        None. `load` is read only at decision steps."""
        out = None
        if self.pending is not None and S == self.pending[0]:
            mv = self.o.moved(self.pending[1])
            self.o.apply(self.pending[1])
            self.log.append((S - self.lead, S, int((mv != 0).sum()), self.o.checksum()))
            self.pending = None
            out = ("apply", mv)
        if S > 0 and S % self.period == 0 and load is not None and self.pending is None:
            th = self.o.rebalance(load, self.target, self.max_move, self.dead)
            if not np.array_equal(th, self.o.theta):
                self.pending = (S + self.lead, th)
                out = ("decide", self.o.moved(th))
        return out


# ------------------------------------------------------------------------------------------------- the residency plan
# Round 9 (docs/residency-plan.md; design review 9, section 5): one residency plan for the exact tier of BOTH universes,
# computed identically on both stations from replicated inputs only (the unmasked accepted picks, the forward counter,
# constants of the session), so each station knows what the other holds exactly without a message. Integer arithmetic
# throughout: the same inputs give the same bytes on any host and in any process.

SCORE_BITS = 16                  # q = floor(w x 2^16): a pick adds q^2 to its expert's int64 score
DECAY_C1 = 64132                 # the per-token decay as (score x 64132) >> 16: a half-life of 32.0 tokens, today's
                                 # K31_HALFLIFE (the review's 64119 is 31.7: its decisions differ from today's float scores)


def decay_table(n: int) -> np.ndarray:
    """int64 [n + 1]: c[A] = the decay of A accepted tokens as a 16-bit fraction, by an integer recurrence (c[0] =
    2^16, c[A] = (c[A - 1] x DECAY_C1) >> 16): the same table on any host, no floating point."""
    c = [1 << SCORE_BITS]
    for _ in range(n):
        c.append((c[-1] * DECAY_C1) >> SCORE_BITS)
    return np.array(c, dtype=np.int64)


Q_MAX = 1 << 18                  # q's clamp (weights up to 4): q^2 <= 2^36, a decayed score stays under 2^43
PRICE_MAX = 1 << 19              # a layer's price (K31_RES_PROMPT_PRICE) under 2^19: price x gain stays under 2^62
PRICE_TAG, SHELF_TAG = 0x50524943, 0x5348454C   # (the hash's markers before the price table and the shelf)
AGE_TAG = 0x41474532                             # (and in its constants before a score age other than 1: "AGE2")


def q_weights(w) -> np.ndarray:
    """int64 q = min(floor(w x 2^16), 2^18) of routing weights >= 0 (float32 or BF16 values: exact in float64, and
    w x 2^16 is exact in float32 too, so the kernel's floor is the same)."""
    return np.minimum(np.floor(np.asarray(w, dtype=np.float64) * float(1 << SCORE_BITS)), float(Q_MAX)).astype(np.int64)


def score_step(score: np.ndarray, ids: np.ndarray, w, A: int, table: np.ndarray) -> None:
    """The integer commit, in place (the reference for unitk's K31_SCORE_INT kernel): every score decays by A accepted
    tokens, (score x c[A]) >> 16, then each accepted pick (ids [L, n, 16] >= 0) adds q^2 to its expert's score
    (score int64 [L, 896]; w float [L, n, 16])."""
    if A > 0:
        np.right_shift(score * table[A], SCORE_BITS, out=score)
    q = q_weights(w)
    ids = np.asarray(ids, dtype=np.int64)
    ok = ids >= 0
    Lr = np.broadcast_to(np.arange(score.shape[0])[:, None, None], ids.shape)
    np.add.at(score, (Lr[ok], ids[ok]), q[ok] * q[ok])


class Plan:
    """The exact tier of all N universes (u = 0 .. N - 1) as K31_RES_DET's residency decides it, from the integer
    scores, on every station alike:
      members[u]   bool [layers, 896]: decided-in experts (an entrant joins at its landing tick; a victim leaves at
                   its decision, for the decisions' sake, but keeps its row until the entrant lands)
      coming[u]    entrants decided and not landed; leaving[u]: victims decided and not landed
      pending      (landing tick, universe, layer, entrant, victim), in decision order
      credit[u]    int64 [layers], units of 1 / 1024 swap
    step(ntok, scores) is one tick (one forward of the lockstep): the swaps due land, then at every P-th tick each
    universe decides with K31_RES_DET's rule (Residency._swaps_all on the plan's own state; nothing measured):
      entrant  the layer's best-scored expert of the universe that is neither a member nor coming (ties: lower id)
      victim   the layer's worst-scored member (ties: lower id); a swap when the entrant scores more
      order    larger credit-weighted gain first, ties to the lower layer; at most `max_pending` swaps pending per
               universe; credits as _tick_det's, in integer units
    A swap decided at tick S lands at S + D. exact(u) is what u holds exactly at the current tick.
    prompt = (n_big, pending, rounds, lead) (K31_RES_PROMPT, residency.py; None: off): a tick whose previous forward read at
    least n_big prompt rows (step(..., big=True): every station counts the same rows) decides as well, whatever its place
    in the period, with its own pending cap, rounds per layer and lead: the cache follows a long prompt chunk by chunk.
    The four values are part of the hash.
    now (K31_RES_PROMPT_NOW, with prompt): the station feeds a prompt tick the scores of that tick's own forward instead of
    the forward's before it (Residency._tick_det, residency.det_source): the same rule, one forward sooner. The plan cannot
    tell the two apart from its inputs, so the switch is part of the hash: two stations configured apart differ from the
    first forward.
    price (K31_RES_PROMPT_PRICE, with prompt): int64 [layers], each > 0 (the 2-bit error's price of a layer's
    picks). A prompt decision then takes one order across layers instead of rounds of one swap a layer: every candidate
    swap of every layer with credit, the layer's k-th best-scored entrant against its k-th worst-scored member (ties:
    lower ids) while the entrant scores more, valued price[layer] x (entrant's score - victim's score); the best of
    them up to the pending room, larger values first (ties: lower layer, then lower k), several a layer, each within
    the layer's credit. A prompt's last decision (step(..., last=True): the forward after which fewer than prompt[0]
    rows of a prompt are left, so the answer's rows are what that decision serves) and every period decision keep the
    rule above. The table is part of the hash; None: as before, and the hash as before.
    shelf (set_shelf, for the lo2 shelf): bool [2, layers, 896], experts each universe serves exactly at prompt ticks
    without a row; a price decision does not promote them. Part of the hash when set: both stations must pass the
    same."""

    UNIT = 1024

    def __init__(self, owners: Owners, start, promote: float, cw=None, P: int = 8, D: int = 32,
                 max_pending: int = 16, rounds: int = 4, epoch: int = 0, prompt=None, now: bool = False, price=None,
                 age: int = 1):
        self.o = owners
        self.n_ranks = owners.n_ranks
        U = self.n_ranks
        n = len(owners.layers)
        self.P, self.D, self.max_pending, self.rounds, self.epoch = int(P), int(D), int(max_pending), int(rounds), epoch
        self.prompt = None if prompt is None else tuple(int(x) for x in prompt)
        if self.prompt is not None and (len(self.prompt) != 4 or min(self.prompt) < 1):
            raise ValueError(f"Plan: prompt={prompt}: (rows, pending, rounds, lead), each at least 1")
        self.n_prompt = 0                                # (decisions made at a prompt tick)
        self.n_price = self.n_last = 0                   # (of them: by price; a prompt's last, by the rule above)
        self.now = bool(now) and self.prompt is not None # (K31_RES_PROMPT_NOW: in the hash)
        self.age = int(age)                              # (K31_RES_SCORE_AGE: in the hash when not 1)
        self.hash_ns = (0, 0)                            # (CLOCK_REALTIME ns around the last decision's hash)
        self.price = None                                # (K31_RES_PROMPT_PRICE: in the hash when set)
        if price is not None:
            pr = np.asarray(price, dtype=np.int64)
            if self.prompt is None:
                raise ValueError("Plan: a price table needs the prompt plan (K31_RES_PROMPT)")
            if pr.shape != (n,) or (pr <= 0).any() or (pr >= PRICE_MAX).any():
                raise ValueError(f"Plan: the price table must hold {n} integers in 1 .. {PRICE_MAX - 1}")
            self.price = pr
        self.shelf = None                                # (set_shelf: in the hash when set)
        cw = np.ones(n) if cw is None else np.asarray(cw, dtype=np.float64)
        # per layer and token, the credit in 1/1024 swap: rounded once, from the session's configuration
        self.inc = np.array([int(round(promote * c * self.UNIT)) for c in cw.tolist()], dtype=np.int64)
        self.cwi = np.array([int(round(c * self.UNIT)) for c in cw.tolist()], dtype=np.int64)
        start = np.asarray(start, dtype=bool)
        assert start.shape == (U, n, E)
        self.owned = np.stack([owners.owned(u) for u in range(U)])
        if (start & ~self.owned).any():
            raise ValueError("Plan: a start set holds an expert its universe does not own")
        self.members = start.copy()
        self.coming = np.zeros_like(start)
        self.leaving = np.zeros_like(start)
        self.credit = np.zeros((U, n), dtype=np.int64)
        self.pending = []
        self.t = 0
        self.tok = 0
        self.n_decided = [0] * U
        self.on_decide = None                            # (tests) called before a decision tick's decisions
        self.last_hash = self.hash()

    def need_scores(self, big: bool = False) -> bool:
        """Whether the next step() decides (and so needs the scores as of the tick before)."""
        return self.t > 0 and (self.t % self.P == 0 or (big and self.prompt is not None))

    def exact(self, u: int) -> np.ndarray:
        return self.members[u] | self.leaving[u]

    def step(self, ntok: int, scores=None, big: bool = False, last: bool = False) -> dict:
        """One tick. ntok: the tokens accepted since the last tick; scores: int64 [layers, 896] as of the tick before
        (needed when need_scores(big)); big: the previous forward read at least prompt[0] prompt rows (K31_RES_PROMPT);
        last: that forward left fewer than prompt[0] rows of its prompt (the prompt's last decision: the rule above, not
        the price order). Returns {"landed": [(u, j, e, v)], "decided": [(u, j, e, v, landing tick)]}."""
        S = self.t
        landed = []
        if self.pending and any(p[0] <= S for p in self.pending):   # (prompt swaps may land before earlier ones)
            keep = []
            for p in self.pending:                       # decision order; every landing tick is <= S or > S
                if p[0] <= S:
                    _, u, j, e, v = p
                    self.members[u, j, e] = True
                    self.coming[u, j, e] = False
                    self.leaving[u, j, v] = False
                    landed.append((u, j, e, v))
                else:
                    keep.append(p)
            self.pending = keep
        self.tok += int(ntok)
        decided = []
        pbig = bool(big) and self.prompt is not None and S > 0
        if (S > 0 and S % self.P == 0) or pbig:
            if scores is None:
                raise ValueError(f"Plan.step: tick {S} decides and needs the scores")
            sc = np.asarray(scores)
            if self.on_decide is not None:
                self.on_decide(self, sc)
            cap, rounds, lead = (self.prompt[1], self.prompt[2], self.prompt[3]) if pbig else \
                (self.max_pending, self.rounds, self.D)
            byprice = pbig and self.price is not None and not last
            for u in range(self.n_ranks):
                decided += self._decide_price(u, sc, self.tok, cap, lead) if byprice else \
                    self._decide(u, sc, self.tok, rounds, cap, lead)
            self.n_prompt += int(pbig)
            self.n_price += int(byprice)
            self.n_last += int(pbig and self.price is not None and bool(last))
            self.tok = 0
            h0 = time.time_ns()
            self.last_hash = self.hash()
            self.hash_ns = (h0, time.time_ns())                  # (the residency trace's hash0 / hash1)
            # K31_RES_TICK_CHECK with the native hash (check_py = n): every n-th decision's hash again by the Python loop,
            # here, on the same state. After this step the tick count is the next one, which the hash includes, so a
            # comparison made after step() returns always differs (RESTK's a4fTq, 12-19: 758 of 758).
            n = getattr(self, "check_py", 0)
            if n > 0:
                self.n_dec_py = getattr(self, "n_dec_py", 0) + 1
                if self.n_dec_py % n == 0:
                    self.n_py_checked = getattr(self, "n_py_checked", 0) + 1
                    if self.hash(python=True) != self.last_hash:
                        self.n_py_bad = getattr(self, "n_py_bad", 0) + 1
        self.t += 1
        return {"landed": landed, "decided": decided}

    def _decide(self, u: int, scores: np.ndarray, ntok: int, rounds: int = None, cap: int = None,
                lead: int = None) -> list:
        inc = self.inc * int(ntok)
        self.credit[u] = np.minimum(self.credit[u] + inc, np.maximum(self.UNIT, inc) + self.UNIT)
        out = []
        rounds = self.rounds if rounds is None else rounds
        for _ in range(min(rounds, int(self.credit[u].max()) // self.UNIT)):
            got = self._swaps(u, scores, cap, lead)
            if not got:
                break
            out += got
        return out

    def _swaps(self, u: int, scores: np.ndarray, cap: int = None, lead: int = None) -> list:
        """Residency._swaps_all on the plan's state: at most one swap per layer with credit."""
        npend = sum(1 for p in self.pending if p[1] == u)
        room = (self.max_pending if cap is None else cap) - npend
        lead = self.D if lead is None else lead
        cl = np.nonzero(self.credit[u] >= self.UNIT)[0]
        if room <= 0 or cl.size == 0:
            return []
        S = scores[cl]
        held = self.members[u][cl] | self.coming[u][cl] | ~self.owned[u][cl]
        integer = np.issubdtype(S.dtype, np.integer)
        lo, hi = (np.int64(-1), np.int64(np.iinfo(np.int64).max)) if integer else (-np.inf, np.inf)
        cs = np.where(held, lo, S)
        e_in = cs.argmax(1)                              # (first maximum: the lower expert id)
        best = cs[np.arange(cl.size), e_in]
        mem = np.where(self.members[u][cl], S, hi)
        vi = mem.argmin(1)                               # (first minimum: the lower expert id)
        worst = mem[np.arange(cl.size), vi]
        do = np.nonzero((best > worst) & (best != lo) & (worst != hi))[0]
        gain = self.cwi[cl[do]] * (best[do] - worst[do])
        order = do[np.argsort(-gain, kind="stable")][:room]   # larger gain first, ties to the lower layer
        out = []
        for k in order.tolist():
            j, e, v = int(cl[k]), int(e_in[k]), int(vi[k])
            self.members[u, j, v] = False
            self.leaving[u, j, v] = True
            self.coming[u, j, e] = True
            self.pending.append((self.t + lead, u, j, e, v))
            self.credit[u, j] -= self.UNIT
            out.append((u, j, e, v, self.t + lead))
        cand = np.zeros(cl.size, dtype=bool)                 # (as _swaps_all: a layer with a swap on offer keeps
        cand[do] = True                                      # its credit even when the room cut it; others cap at 1)
        self.credit[u][cl] = np.minimum(self.credit[u][cl], np.where(cand, self.credit[u][cl], self.UNIT))
        self.n_decided[u] += len(out)
        return out

    def price_candidates(self, u: int, scores: np.ndarray, room: int, shelf=None) -> list:
        """The price decision's candidates of universe u, best first: [(value, j, k, entrant, victim)], at most `room`.
        Layer j offers, for k = 0, 1, ...: its k-th best-scored expert that is owned, not a member, not coming, not on
        the shelf (ties: lower id) against its k-th worst-scored member (ties: lower id), while the entrant scores more
        and k is under the layer's credit in swaps. value = price[j] x (entrant's score - victim's score); the order is
        value descending, then layer, then k: integer keys, the same on any host."""
        cl = np.nonzero(self.credit[u] >= self.UNIT)[0]
        if room <= 0 or cl.size == 0:
            return []
        ids = np.arange(E, dtype=np.int64)
        vals, js, ks, es, vs = [], [], [], [], []
        for j in cl.tolist():
            row = np.asarray(scores[j])
            held = self.members[u, j] | self.coming[u, j] | ~self.owned[u, j]
            if shelf is not None:
                held = held | shelf[u, j]
            ent = ids[~held]
            mem = ids[self.members[u, j]]
            m = min(ent.size, mem.size, int(self.credit[u, j]) // self.UNIT, int(room))
            if m <= 0:
                continue
            ent = ent[np.lexsort((ent, -row[ent]))][:m]          # best first, ties to the lower id
            mem = mem[np.lexsort((mem, row[mem]))][:m]           # worst first, ties to the lower id
            gain = row[ent] - row[mem]
            kv = int(np.argmin(gain > 0)) if (gain <= 0).any() else m   # (gains fall with k: a prefix is positive)
            if kv <= 0:
                continue
            vals.append(gain[:kv] * self.price[j] if np.issubdtype(gain.dtype, np.integer)
                        else gain[:kv] * float(self.price[j]))
            js.append(np.full(kv, j, dtype=np.int64))
            ks.append(np.arange(kv, dtype=np.int64))
            es.append(ent[:kv])
            vs.append(mem[:kv])
        if not vals:
            return []
        val, j_, k_, e_, v_ = (np.concatenate(x) for x in (vals, js, ks, es, vs))
        order = np.lexsort((k_, j_, -val))[:int(room)]          # value descending, then layer, then k
        return [(val[i], int(j_[i]), int(k_[i]), int(e_[i]), int(v_[i])) for i in order.tolist()]

    def _decide_price(self, u: int, scores: np.ndarray, ntok: int, cap: int, lead: int) -> list:
        """A prompt decision by price (see the class): credits as _decide's, then the best candidates across layers."""
        inc = self.inc * int(ntok)
        self.credit[u] = np.minimum(self.credit[u] + inc, np.maximum(self.UNIT, inc) + self.UNIT)
        npend = sum(1 for p in self.pending if p[1] == u)
        room = int(cap) - npend
        cl = np.nonzero(self.credit[u] >= self.UNIT)[0]
        if room <= 0 or cl.size == 0:                       # (as _swaps: nothing decided, the credits as they are)
            return []
        cands = self.price_candidates(u, scores, room, self.shelf)
        out = []
        for _, j, _, e, v in cands:
            self.members[u, j, v] = False
            self.leaving[u, j, v] = True
            self.coming[u, j, e] = True
            self.pending.append((self.t + lead, u, j, e, v))
            self.credit[u, j] -= self.UNIT
            out.append((u, j, e, v, self.t + lead))
        offer = np.zeros(self.credit.shape[1], dtype=bool)  # (as _swaps: a layer with a swap still on offer keeps its
        sc = np.asarray(scores)                             # credit, the others cap at one swap)
        for j in cl.tolist():
            held = self.members[u, j] | self.coming[u, j] | ~self.owned[u, j]
            if self.shelf is not None:
                held = held | self.shelf[u, j]
            if (~held).any() and self.members[u, j].any():
                offer[j] = sc[j][~held].max() > sc[j][self.members[u, j]].min()
        self.credit[u][cl] = np.minimum(self.credit[u][cl], np.where(offer[cl], self.credit[u][cl], self.UNIT))
        self.n_decided[u] += len(out)
        return out

    def set_shelf(self, mask) -> None:
        """The lo2 shelf's hook: bool [2, layers, 896], the experts each universe serves exactly at prompt ticks without
        a row (both stations must pass the same mask: it joins the hash). None removes it."""
        if mask is None:
            self.shelf = None
        else:
            m = np.asarray(mask, dtype=bool)
            if m.shape != self.members.shape:
                raise ValueError(f"Plan.set_shelf: a mask of shape {self.members.shape}")
            self.shelf = m.copy()
        self.last_hash = self.hash()

    def hash(self, python: bool = False) -> int:
        """64-bit FNV-1a over the tick, the epoch, the session's constants (period, lead, pending cap, rounds, the credit
        rates and weights: stations configured apart differ from the first forward; a score age other than 1), all
        universes' members and coming sets (bit-packed), the credits and the pending list: what the trailer carries;
        then, when set, the price table and the shelf (without them the hash is the one before they existed). python:
        fnv64's Python loop whatever K31_FNV_NATIVE says (the same value)."""
        pend = np.array(self.pending, dtype=np.int64).reshape(-1, 5)
        const = np.array([self.P, self.D, self.max_pending, self.rounds] + list(self.prompt or ()) +
                         ([1] if getattr(self, "now", False) else []) +
                         ([AGE_TAG, self.age] if getattr(self, "age", 1) != 1 else []), dtype="<i8")
        extra = []
        if getattr(self, "price", None) is not None:
            extra += [np.array([PRICE_TAG], dtype="<i8"), self.price.astype("<i8")]
        if getattr(self, "shelf", None) is not None:
            extra += [np.array([SHELF_TAG], dtype="<i8"), np.packbits(self.shelf)]
        return fnv64(np.array([self.t, self.epoch], dtype="<i8"), const, self.inc.astype("<i8"), self.cwi.astype("<i8"),
                     np.packbits(self.members), np.packbits(self.coming), self.credit.astype("<i8"), pend.astype("<i8"),
                     *extra, python=python)


def plan_start(owners: Owners, order, slots) -> np.ndarray:
    """bool [n_ranks, layers, 896]: each universe's start set, the first slots[j] experts of the shared rank order of
    layer j (order[j]: experts, best first) that the universe owns. One rank file defines all start sets."""
    U = owners.n_ranks
    n = len(owners.layers)
    out = np.zeros((U, n, E), dtype=bool)
    for j in range(n):
        for u in range(U):
            mine = [int(e) for e in order[j] if owners.table[j, int(e)] == u][:int(slots[j])]
            out[u, j, mine] = True
    return out
