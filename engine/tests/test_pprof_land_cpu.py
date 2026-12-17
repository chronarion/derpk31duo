"""K31_PROMPT_PROF's rounds detail, residency sub-ticks and layer classes (pprof.xmark, cmark, stamp, sub; the summary of
K31_PROMPT_PROF_SUM), CPU only: timed events are replaced by marks on a clock the test sets, and one prompt step of
four MoE layers is marked as the engine marks it (the five phase points and the exchange of every layer, the rounds'
expand marks and calls, two residency sub-ticks with their stream's marks). The step's line must give, per round
position, the mean wait for copies, expand, gap to the call and call; the sub-ticks' landings (in all, the most at one,
those with any), the landings the cap put off, the reads started, and the merges' and map writes' ms; the exchanges
of sub-tick layers and of the others; and the summary (K31_PROMPT_PROF_SUM=1) one line per class (sub-tick or not, DSA
or KDA layer) with its means, its exchange and its first round's wait for copies.
Run in the engine image (from the repository root):
    docker run --rm --network none --cpuset-cpus 60 --user $(id -u):$(id -g) -e HOME=/tmp \\
        -v "$PWD/engine":/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 /engine/tests/test_pprof_land_cpu.py
Exit 0 and "PPROF LAND CPU: PASS"."""
import os
import re
import sys

import torch

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
from k31_engine import flags, pprof  # noqa: E402

fails = []
CLOCK = [0.0]
LINES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class Ev:
    """A timed event on the test's clock (ms)."""

    def __init__(self, **kw):
        self.t = None

    def record(self, stream=None):
        self.t = CLOCK[0]

    def elapsed_time(self, other):
        return other.t - self.t

    def synchronize(self):
        pass


torch.cuda.Event = Ev
torch.cuda.current_stream = lambda device=None: object()
torch.cuda.reset_peak_memory_stats = lambda: None
pprof._LOG = LINES.append


def at(t):
    CLOCK[0] = t


def main():
    flags._over["K31_PROMPT_PROF"] = "1"
    flags._over["K31_PROMPT_PROF_SUM"] = "1"
    at(0.0)
    pprof.step_begin(8192)
    # four MoE layers (3 is a DSA layer: L % 4 == 3); sub-ticks at layers 2 and 4. Per layer, on the clock (ms from the
    # layer's start s): 0 at s + 5, 1 at s + 5 + tick, 2 at + 0.5, the rounds, 3, 4 at + 0.4, exchange 5 -> 6 after it
    s = 0.0
    tick = {1: 0.0, 2: 0.8, 3: 0.0, 4: 1.2}
    xch = {1: 0.3, 2: 0.9, 3: 0.5, 4: 1.1}
    rounds = {1: [(0.2, 0.6, 0.05, 1.0), (0.1, 0.5, 0.02, 0.6)],      # per round: wait for copies, expand, gap, call
              2: [(0.4, 0.6, 0.05, 1.2)],
              3: [(0.0, 0.7, 0.03, 0.9), (0.3, 0.5, 0.01, 0.5), (0.2, 0.4, 0.01, 0.3)],
              4: [(0.6, 0.6, 0.04, 1.1), (0.1, 0.5, 0.02, 0.7)]}
    want_phase = {}
    for L in (1, 2, 3, 4):
        at(s + 5.0)
        pprof.mark(L, 0)
        t = s + 5.0 + tick[L]
        at(t)
        pprof.mark(L, 1)
        t += 0.5
        at(t)
        pprof.mark(L, 2)
        r0 = t
        for r, (w, x, g, c) in enumerate(rounds[L]):
            at(t)
            pprof.xmark(L, r, 0)
            t += w
            at(t)
            pprof.xmark(L, r, 1)
            t += x
            at(t)
            pprof.xmark(L, r, 2)
            t += g
            at(t)
            pprof.cmark(L, r)
            t += c
            at(t)
            pprof.round_mark(L, r)
        at(t)
        pprof.mark(L, 3)
        rl = t - r0
        t += 0.4
        at(t)
        pprof.mark(L, 4)
        if L in (2, 4):                                  # the layer's sub-tick (at its end), its stream's marks
            g0 = pprof.stamp(None)
            at(t + {2: 0.3, 4: 0.5}[L])
            g1 = pprof.stamp(None)
            at(t + {2: 0.5, 4: 0.9}[L])
            g2 = pprof.stamp(None)
            pprof.sub(L, {2: 12, 4: 30}[L], {2: 0, 4: 6}[L], g0, g1, g2, {2: 9, 4: 14}[L])
        at(t + 0.1)
        pprof.mark(L, 5)
        at(t + 0.1 + xch[L])
        pprof.mark(L, 6)
        want_phase[L] = (5.0 if L == 1 else 5.0 + 0.0, tick[L], 0.5, rl, 0.4)
        s = t
    pprof.step_end()
    line = next((x for x in LINES if x.startswith("prompt prof: 8192 rows")), "")
    m = re.search(r"rounds' ms \(wait for copies / expand / to the call / the call\): first ([\d.]+) / ([\d.]+) / "
                  r"([\d.]+) / ([\d.]+), second ([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+), later ([\d.]+) / ([\d.]+) / "
                  r"([\d.]+) / ([\d.]+)", line)
    pos = [[], [], []]
    for L in rounds:
        for r, v in enumerate(rounds[L]):
            pos[min(r, 2)].append(v)
    want = [round(sum(v[i] for v in p) / len(p), 3) for p in pos for i in range(4)]
    got = [float(x) for x in m.groups()] if m else []
    check("the rounds' detail: mean wait for copies, expand, gap and call per round position",
          got and all(abs(a - b) < 1e-3 for a, b in zip(got, want)), f"got {got} want {want}")
    m = re.search(r"residency sub-ticks (\d+): landed (\d+) promotions \(most (\d+) at one, (\d+) sub-ticks with any\), "
                  r"put off by the cap (\d+), reads started (\d+); on the residency's stream: merges ([\d.]+) ms, then the "
                  r"map writes ([\d.]+) ms", line)
    got = [float(x) for x in m.groups()] if m else []
    check("the sub-ticks: count, landed, most at one, with any, put off by the cap, reads started, merges and writes ms",
          got == [2, 42, 30, 2, 6, 23, 0.8, 0.6], f"got {got}")
    m = re.search(r"sub-tick layers ([\d.]+) \(p50 ([\d.]+), p90 ([\d.]+)\), the others ([\d.]+) \(p50 ([\d.]+), "
                  r"p90 ([\d.]+)\)", line)
    got = [float(x) for x in m.groups()] if m else []
    check("the exchanges of sub-tick layers and of the others", got == [2.0, 1.1, 1.1, 0.8, 0.5, 0.5], f"got {got}")
    cls = {}
    for x in LINES:
        m = re.match(r"prompt prof, ([a-z-]+) layers over 1 steps \((\d+) layer steps\), ms each: dense ([\d.]+), tick "
                     r"([\d.]+), plan ([\d.]+), rounds ([\d.]+), tail ([\d.]+); exchange ([\d.]+) \(of dense\), first "
                     r"round's wait for copies ([\d.]+)", x)
        if m:
            cls[m.group(1)] = [float(v) for v in m.groups()[1:]]
    ok = set(cls) == {"off-kda", "off-dsa", "sub-kda"}
    for name, Ls in (("off-kda", (1,)), ("off-dsa", (3,)), ("sub-kda", (2, 4))):
        if name not in cls:
            continue
        n = len(Ls)
        exp = [n, None, sum(tick[L] for L in Ls) / n, 0.5,
               sum(want_phase[L][3] for L in Ls) / n, 0.4, sum(xch[L] for L in Ls) / n,
               sum(rounds[L][0][0] for L in Ls) / n]
        g = cls[name]
        ok &= g[0] == exp[0] and all(abs(a - b) < 6e-3 for a, b in zip(g[2:], exp[2:]))
    check("the summary by class (sub-tick or not, DSA or KDA): tick, plan, rounds, tail, exchange, first round's wait",
          ok, f"{cls}")
    print("PPROF LAND CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)})"), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
