"""Expert ownership for the sharded lockstep: every routed expert of every MoE layer has exactly one owner station,
given by a fixed function of (layer, expert) against a per-layer split, so both stations know who computes every
pick without exchanging a pick list.

  u(L, e)      a 32-bit mix of (layer, expert): murmur3's finalizer of ((L << 10) | e) ^ SEED (the same on any host)
  owner(L, e)  0 (station A) when u(L, e) < theta[L] * 2^32 / Q, else 1 (station B); theta[L] in 0 .. Q (Q = 4096),
               so a split moves in steps of 1/Q of the hash space
  table        int8 [layers, 896], the same bytes on both stations; checksum() (64-bit FNV-1a over theta and the table)
               rides in the exchange headers: two stations with different tables show different checksums

Split changes are a function of the identical pick stream, decided by both stations at the same step and applied
at a later named step (Schedule): rebalance() moves each layer's theta towards a target share of the layer's load
(any per-expert load both stations hold identically, e.g. the planner's decayed routing-weight scores), at most
`max_move` steps per decision, never inside a dead band; the experts that change owner are known to both (moved()):
the new owner loads them during the lead, and until the apply step the old owner computes them.
All arithmetic is integer or float64 numpy in a fixed order: the same inputs give the same bytes on both stations.
"""
import numpy as np

E = 896
SEED = 0x5EEDD0E5
Q = 4096                         # split resolution: theta in 0 .. Q
_SHIFT = 32 - 12                 # log2(2^32 / Q)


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


def fnv64(*arrays) -> int:
    """64-bit FNV-1a over the arrays' bytes in order (a desync checksum, not a cryptographic one)."""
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


class Owners:
    """The owner table of the MoE layers `layers` (sorted layer indices), split `split` (a float for every layer, or
    {layer: float}): the share of the hash space station A owns."""

    def __init__(self, layers, split=0.5, seed: int = SEED):
        self.layers = sorted(int(L) for L in layers)
        self.seed = seed
        self.u = hash_u(self.layers, seed)
        sp = [split.get(L, 0.5) if isinstance(split, dict) else float(split) for L in self.layers]
        self.theta = np.array([int(round(min(max(s, 0.0), 1.0) * Q)) for s in sp], dtype=np.int64)
        self.table = self.table_of(self.theta)

    def table_of(self, theta: np.ndarray) -> np.ndarray:
        """int8 [layers, 896]: 0 = A owns, 1 = B owns."""
        bound = np.asarray(theta, dtype=np.uint64)[:, None] << np.uint64(_SHIFT)
        return (self.u >= bound).astype(np.int8)

    def checksum(self) -> int:
        return fnv64(self.theta.astype("<i8"), self.table)

    def owned(self, station: int) -> np.ndarray:
        """bool [layers, 896]: the experts station 0 (A) or 1 (B) owns."""
        return self.table == station

    def share(self, load: np.ndarray) -> np.ndarray:
        """float64 [layers]: A's share of each layer's load (load [layers, 896], >= 0); 0.5 for a layer with none."""
        ld = np.asarray(load, dtype=np.float64)
        tot = ld.sum(axis=1)
        a = np.where(self.table == 0, ld, 0.0).sum(axis=1)
        return np.where(tot > 0, a / np.where(tot > 0, tot, 1.0), 0.5)

    def rebalance(self, load: np.ndarray, target=0.5, max_move: int = 64, dead: float = 0.02) -> np.ndarray:
        """The next theta (a new array; the table is not changed): per layer, the theta within max_move steps of the
        current one whose share of `load` is nearest `target` (a float or [layers]); layers whose share is within
        `dead` of the target keep theta. Ties go to the smaller move, then to the lower theta."""
        ld = np.asarray(load, dtype=np.float64)
        tgt = np.broadcast_to(np.asarray(target, dtype=np.float64), (len(self.layers),))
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

    def moved(self, theta_new: np.ndarray) -> np.ndarray:
        """int8 [layers, 896]: +1 where an expert moves to A, -1 where it moves to B, 0 elsewhere."""
        t1 = self.table_of(theta_new)
        return (self.table.astype(np.int16) - t1.astype(np.int16)).astype(np.int8)

    def apply(self, theta_new: np.ndarray) -> None:
        self.theta = np.asarray(theta_new, dtype=np.int64).copy()
        self.table = self.table_of(self.theta)


class Schedule:
    """Split changes at named steps: a decision at every step S with S % period == 0 (S >= period) takes effect at
    S + lead. Both stations call step(S, load) with the same S and the same load and get the same answers."""

    def __init__(self, owners: Owners, period: int = 4096, lead: int = 512, target=0.5, max_move: int = 64,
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
            self.log.append((S - self.lead, S, int(np.abs(mv).sum()), self.o.checksum()))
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
    """The exact tier of both universes (u = 0: station A, 1: B) as K31_RES_DET's residency decides it, from the
    integer scores, on both stations alike:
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
    least n_big prompt rows (step(..., big=True): both stations count the same rows) decides as well, whatever its place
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
                 max_pending: int = 16, rounds: int = 4, epoch: int = 0, prompt=None, now: bool = False, price=None):
        self.o = owners
        n = len(owners.layers)
        self.P, self.D, self.max_pending, self.rounds, self.epoch = int(P), int(D), int(max_pending), int(rounds), epoch
        self.prompt = None if prompt is None else tuple(int(x) for x in prompt)
        if self.prompt is not None and (len(self.prompt) != 4 or min(self.prompt) < 1):
            raise ValueError(f"Plan: prompt={prompt}: (rows, pending, rounds, lead), each at least 1")
        self.n_prompt = 0                                # (decisions made at a prompt tick)
        self.n_price = self.n_last = 0                   # (of them: by price; a prompt's last, by the rule above)
        self.now = bool(now) and self.prompt is not None # (K31_RES_PROMPT_NOW: in the hash)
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
        assert start.shape == (2, n, E)
        self.owned = np.stack([owners.owned(0), owners.owned(1)])
        if (start & ~self.owned).any():
            raise ValueError("Plan: a start set holds an expert its universe does not own")
        self.members = start.copy()
        self.coming = np.zeros_like(start)
        self.leaving = np.zeros_like(start)
        self.credit = np.zeros((2, n), dtype=np.int64)
        self.pending = []
        self.t = 0
        self.tok = 0
        self.n_decided = [0, 0]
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
            for u in (0, 1):
                decided += self._decide_price(u, sc, self.tok, cap, lead) if byprice else \
                    self._decide(u, sc, self.tok, rounds, cap, lead)
            self.n_prompt += int(pbig)
            self.n_price += int(byprice)
            self.n_last += int(pbig and self.price is not None and bool(last))
            self.tok = 0
            self.last_hash = self.hash()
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

    def hash(self) -> int:
        """64-bit FNV-1a over the tick, the epoch, the session's constants (period, lead, pending cap, rounds, the credit
        rates and weights: two stations configured apart differ from the first forward), both universes' members and
        coming sets (bit-packed), the credits and the pending list: what the trailer carries; then, when set, the price
        table and the shelf (without them the hash is the one before they existed)."""
        pend = np.array(self.pending, dtype=np.int64).reshape(-1, 5)
        const = np.array([self.P, self.D, self.max_pending, self.rounds] + list(self.prompt or ()) +
                         ([1] if getattr(self, "now", False) else []), dtype="<i8")
        extra = []
        if getattr(self, "price", None) is not None:
            extra += [np.array([PRICE_TAG], dtype="<i8"), self.price.astype("<i8")]
        if getattr(self, "shelf", None) is not None:
            extra += [np.array([SHELF_TAG], dtype="<i8"), np.packbits(self.shelf)]
        return fnv64(np.array([self.t, self.epoch], dtype="<i8"), const, self.inc.astype("<i8"), self.cwi.astype("<i8"),
                     np.packbits(self.members), np.packbits(self.coming), self.credit.astype("<i8"), pend.astype("<i8"),
                     *extra)


def plan_start(owners: Owners, order, slots) -> np.ndarray:
    """bool [2, layers, 896]: each universe's start set, the first slots[j] experts of the shared rank order of layer j
    (order[j]: experts, best first) that the universe owns. One rank file defines both start sets."""
    n = len(owners.layers)
    out = np.zeros((2, n, E), dtype=bool)
    for j in range(n):
        for u in (0, 1):
            mine = [int(e) for e in order[j] if owners.table[j, int(e)] == u][:int(slots[j])]
            out[u, j, mine] = True
    return out
