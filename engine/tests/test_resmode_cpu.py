"""CPU check of resmode.py (K31_DUO_MODES: the residency in the lockstep and alone): two simulated stations
(test_bank_own_cpu.py's, the engine's own Residency) serve together, then alone and apart, then together again, with
and without the replicated plan (K31_RES_PLAN) and the own bank (K31_BANK_OWN), reads late and some failing.
  1. after every tick every mapped place (row, bank slot, band slot) holds its expert's weights;
  2. alone: the other half's experts come into the rows and the bank, and soon hold most of what is picked there;
  3. together again with the plan: both stations' plans are equal at every tick, and the rows become the plan's;
  4. together again: each station's own half comes back, and with K31_BANK_OWN every own expert has its record again.
  python3 tests/test_resmode_cpu.py            (in the image, no GPU; "RESMODE: ALL PASS")"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "test_bank_own_cpu.py")).read().split("\nfor det in (None")[0]
assert src.count("        me = 1\n") == 1
src = src.replace("        me = 1\n", "        me = ME[0]\n")
ME = [1]
T = {"__file__": __file__, "__name__": "bank_own", "ME": ME}
exec(compile(src, "test_bank_own_cpu.py", "exec"), T)
np, torch, R, O, Sim, SIM, NOW, Event, check, fails = (T[k] for k in (
    "np", "torch", "R", "O", "Sim", "SIM", "NOW", "Event", "check", "fails"))
N, E, NROW = T["N"], T["E"], T["NROW"]
torch.cuda.synchronize = lambda *a: None
os.environ["K31_BANK_PROMOTE"] = "0.2"
from k31_engine import resmode  # noqa: E402


class Station(Sim):
    def __init__(self, me, seed, own_bank, plan, fail):
        ME[0] = me
        SIM[0] = self
        super().__init__(seed, own_bank, (3, 3), fail)
        r = self.r
        self.me, self.words = me, []
        if plan:
            r.score = torch.zeros((N, E), dtype=torch.int64)
            mk = lambda: (torch.zeros((N, E), dtype=torch.int64), torch.zeros((N, 6), dtype=torch.int32),  # noqa: E731
                          torch.zeros(1, dtype=torch.int64))
            r.ring, r.snap = [mk() for _ in range(R.RING)], [mk() for _ in range(R.RING)]
        r.pend_ids = torch.zeros(1, dtype=torch.int32)
        r.pend_w2, r.pend_t = torch.zeros(1), torch.zeros(1)
        self.start = np.stack([np.asarray(x) >= 0 for x in r.row_of])

    def tick(self, picks, tok):
        """One forward: picks [layer] -> (experts, weights), the same on both stations in the lockstep."""
        SIM[0], r = self, self.r
        sc = r.score.numpy()
        whole = sc.dtype == np.int64
        sc[:] = sc * 15 // 16 if whole else sc * 0.9375
        for j, (e, w) in enumerate(picks):
            k = np.ones(e.size, dtype=bool) if r.skip is None or R.PLAN else ~r.skip[j, e]
            np.add.at(sc[j], e[k], (w[k] * 65536).astype(np.int64) if whole else w[k])
        r.acc += tok
        r.tick(5)
        self.forward()


class Talk:
    """A conversation: what its tokens pick."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.pop = np.stack([self.rng.permutation(E) for _ in range(N)])
        self.w = 1.0 / np.arange(1, E + 1) ** 0.9
        self.w /= self.w.sum()

    def step(self):
        rng = self.rng
        if rng.random() < 0.01:
            for j in range(N):
                k = rng.permutation(E)[:200]
                self.pop[j, np.sort(k)] = self.pop[j, k]
        tok = int(rng.integers(1, 5))
        out = []
        for j in range(N):
            e = self.pop[j, rng.choice(E, size=8 * tok, p=self.w)]
            out.append((e, rng.random(e.size).astype(np.float32) ** 2))
        return out, tok


def held(s, talk, half):
    """Of what the conversation picks of one half of the experts: the share in rows, band or bank."""
    r = s.r
    have = r.resident | r.banded | (r.bank_slot >= 0)
    got = tot = 0.0
    for j in range(N):
        ok = half[j][talk.pop[j]]
        got += float(talk.w[ok & have[j][talk.pop[j]]].sum())
        tot += float(talk.w[ok].sum())
    return got / tot


def realized(s):
    """How many of the station's rows hold (or await) what the plan says."""
    return int(((s.r.resident | s.r.coming_m) & (s.r.plan.exact(s.me) | s.r.plan.coming[s.me])).sum())


def run(name, own_bank, plan, fail):
    NOW[0] = 0
    Event.lag = 0
    R.PLAN = plan
    R.PLAN_FLIGHT = 12
    st = [Station(u, 7, own_bank, plan, fail) for u in (0, 1)]
    layers = list(range(1, N + 1))
    own = O.Owners(layers, 0.5)
    if plan:
        start = np.stack([s.start for s in st])
        for s in st:
            r = s.r
            r.plan_args = (own, start, s.me, 0)
            r.plan = O.Plan(own, start, r.P, r.cw, P=3, D=3, max_pending=R.PLAN_FLIGHT)
            r.me = s.me
            r.n_plan_wait = r.n_plan_drop = r.n_plan_net = 0
            r.plan_set = s.words.append
    real = {"bank": st[0].r.bank_own}
    talk = [Talk(11), Talk(12)]

    def lock(ticks, seed):
        t = Talk(seed)
        bad = 0
        for _ in range(ticks):
            NOW[0] += 1
            p, tok = t.step()
            for s in st:
                R.PLAN = s.r._k31_mode["plan"] if hasattr(s.r, "_k31_mode") else plan
                resmode.feed(s.r)
                s.tick(p, tok)
            if plan:
                a, b = (s.r.plan.hash() for s in st)
                bad += a != b or st[0].words[-1] != st[1].words[-1]
        return t, bad

    def alone(ticks):
        for _ in range(ticks):
            NOW[0] += 1
            for s, t in zip(st, talk):
                p, tok = t.step()
                R.PLAN = False
                resmode.feed(s.r)
                s.tick(p, tok)

    def epoch():
        for s in st:
            SIM[0] = s
            resmode.set_mode(s.r, True)
            resmode.begin_epoch(s.r)

    def go_alone():
        for s in st:
            SIM[0] = s
            R.PLAN = plan
            resmode.set_mode(s.r, False)
            s.r.bank_own = False                             # (forward()'s invariant of the lockstep only)

    for s in st:                                             # duomode.start(): alone until the first epoch
        R.PLAN = plan
        resmode.set_mode(s.r, False)
    R.PLAN = plan
    epoch()
    for s in st:
        s.r.bank_own = real["bank"]
    waits = [len(s.r.plan_wait) for s in st]
    _, bad = lock(1500, 21)
    other = [~s.mine for s in st]
    before = [held(s, t, o) for s, t, o in zip(st, talk, other)]
    gone = [int((s.mine & ~s.r.resident & ~s.r.coming_m & ~s.r.banded & ~s.r.band_coming & (s.r.bank_slot < 0)
                 & ~s.r.bank_coming).sum()) for s in st]
    same0 = [realized(s) for s in st] if plan else None
    go_alone()
    check(f"{name}: alone, nothing is skipped", all(s.r.skip is None for s in st) and not R.PLAN)
    if own_bank:                                             # the refills' list, at what may be in flight
        n = [len(s.r._k31_mode["queue"]) for s in st]
        k = 0
        while any(s.r._k31_mode["queue"] for s in st) and k < 1000:
            alone(1)
            k += 1
        alone(30)                                            # (the last reads)
        got = [int(((s.r.bank_slot >= 0) & ~s.mine).sum()) for s in st]
        q = [held(s, t, o) for s, t, o in zip(st, talk, other)]
        check(f"{name}: alone, the missing records are read at once", min(n) > 0.6 * N * (NROW + T["NBAND"]) and
              k < 3 * max(n) / R.BANK_FLIGHT and min(got) > 0.6 * min(n) and min(q) > 0.3,
              f"{n} listed, all started within {k} ticks, {got} there; {q[0]:.2f} / {q[1]:.2f} of the picks held")
        check(f"{name}: then the usual refills", all(s.r.PB == 0.2 for s in st), str([s.r.PB for s in st]))
    alone(1500)
    after = [held(s, t, o) for s, t, o in zip(st, talk, other)]
    rows = [int((s.r.resident & ~s.mine).sum()) for s in st]
    epoch()
    back = [len(s.r.plan_wait) for s in st]
    _, bad2 = lock(2500, 22)
    in_ = [s.r.resident | s.r.coming_m for s in st]
    own_rows = [int((x & s.mine).sum()) for s, x in zip(st, in_)]
    foreign = [int((x & ~s.mine).sum()) for s, x in zip(st, in_)]
    nowhere = [int((s.mine & ~x & ~s.r.banded & ~s.r.band_coming & (s.r.bank_slot < 0) & ~s.r.bank_coming).sum())
               for s, x in zip(st, in_)]
    d = (f"(the other half's picks held {before[0]:.2f} / {before[1]:.2f} -> {after[0]:.2f} / {after[1]:.2f} alone, "
         f"{rows} of its experts in rows; {back} swaps to bring the own half back; then {own_rows} own, {foreign} other "
         f"rows, {nowhere} own experts nowhere, {gone} before; {[s.n_merge for s in st]} promotions, "
         f"{[s.r.n_bank for s in st]} refills)")
    print(f"     {name}: {d}")
    for s in st:
        check(f"{name}, station {'AB'[s.me]}: every mapped place holds its expert's weights", not s.bad, str(s.bad[:3] or ""))
    check(f"{name}: alone, the other half comes in", min(after) > 0.6 and min(rows) > 0.25 * N * NROW)
    check(f"{name}: together again, every row is the own half's", min(own_rows) >= 0.98 * N * NROW and max(foreign) == 0)
    check(f"{name}: together again, the own experts have their places", max(nowhere) <= max(6, 2 * max(gone)))
    if plan:
        same = [realized(s) for s in st]
        check(f"{name}: the first epoch finds nothing to do", waits == [0, 0], str(waits))
        check(f"{name}: both stations' plans agree at every tick, before and after", bad == bad2 == 0, f"{bad} {bad2}")
        # (with failing reads one instant's count swings: 1.5's residency, seeds 1-8, moved by -35 to +20 rows and missed
        #  the 5% margin at 7 of 16; 12-14's _band_ack, -33 to +9 and 8 of 16; so 13% there, 5% without failures)
        tol = (0.05 if fail == 0 else 0.13) * N * NROW
        check(f"{name}: the rows follow the plan as closely as before", min(same) >= min(same0) - tol,
              f"{same0} -> {same} of {N * NROW} (margin {tol:.0f})")


for plan in (True, False):
    for own_bank in (False, True):
        run(f"{'plan' if plan else 'no plan'}, {'own bank' if own_bank else 'exclusive bank'}", own_bank, plan, 0.0)
run("plan, own bank, failing reads", True, True, 0.03)
run("plan, exclusive bank, failing reads", False, True, 0.03)
print("RESMODE: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
