"""K31_VERIFY1=3 over the real wire (docs/between-many.md B): two stations' sampler kernels at once on one GB300, each over its half of the
vocabulary, their messages through the NIC's loopback (vsplit.py's CudaWire, two queue pairs, two proxies).
  1. 200 random verify steps of 1 - 8 requests and up to 20 rows: both stations' outputs the same, and vLLM's;
  2. the time from the half heads to the outputs, against K31_VERIFY1=2 (the logits cross, the kernel reads both halves in place).
Steps of more than 20 rows are test_verify1.py's: two stations' 128 blocks each are not on one GPU together.
  python3 tests/test_verify3_wire.py     (as gap/m-31-vsi8d.sh runs test_vsplit_gpu.py; "VERIFY3 WIRE: ALL PASS"; about 1 min)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(K31_VERIFY1="3", K31_LS_VSPLIT="1", K31_LS_VSPLIT_RING="1")
sys.path[:0] = [os.path.join(HERE, ".."), "/duo-src"]
sys.argv = sys.argv[:1]
import statistics  # noqa: E402
import types  # noqa: E402

T1 = types.ModuleType("test_verify1")                  # (test_verify1.py up to its first check: the random steps, vLLM's kernels)
T1.__file__ = os.path.join(HERE, "test_verify1.py")
exec(compile(open(T1.__file__).read().split('\nbad = {"greedy"')[0], T1.__file__, "exec"), T1.__dict__)  # noqa: S102
torch, np, X, dev, rng, step, vllm, check, fails, cache, V, K = (
    getattr(T1, n) for n in ("torch", "np", "X", "dev", "rng", "step", "vllm", "check", "fails", "cache", "V", "K"))

from k31_engine import vsplit  # noqa: E402

H2 = V // 2
CORES = tuple(int(x) for x in os.environ.get("CORES", "12,13").split(","))
seqs = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(2)]
wires = vsplit.CudaWire.loopback_pair(64, H2, dev, seqs[0].data_ptr(), seqs[1].data_ptr(), cores=CORES)
streams = [torch.cuda.Stream(), torch.cuda.Stream()]
states = (X.State(dev), X.State(dev))
LO = ((0, H2), (H2, 0))


def both(s, mode):
    """One step on both stations, from their half heads' rows in the wire's slots. -> ([outputs], us of the slower one)"""
    N, outs, spans = s["logits"].shape[0], [None, None], []
    for me in (0, 1):
        wires[me].g_slot(N, H2, dev).copy_(s["logits"][:, LO[me][0]:LO[me][0] + H2])
        seqs[me].add_(1)
    torch.cuda.synchronize()
    go = torch.cuda.Event()
    torch.cuda._sleep(2_000_000)                                    # (~1 ms: the host launches meanwhile)
    go.record()
    for me in (0, 1):
        with torch.cuda.stream(streams[me]):
            streams[me].wait_event(go)
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            e0.record()
            h = dict((wires[me].v_slots if mode == 3 else wires[me].g_post)(N, *LO[me]), wide=False)   # (64 blocks a station)
            outs[me] = X.sample(states[me], s["logits"], cache.values, s["ids"], s["pos"], s["seq"], s["starts"],
                                s["firsts"], s["slots"], s["seeds"], s["temps"], s["prefill"][s["slots"]], K + 1, h)
            e1.record()
            spans.append((e0, e1))
    torch.cuda.synchronize()
    return outs, max(a.elapsed_time(b) for a, b in spans) * 1e3


apart = other = total = 0
for i in range(200):
    while True:
        R = int(rng.integers(1, 9))
        s = step(R, rng.random(R) < 0.3, "candidates" if i % 2 else "whole")
        if s["logits"].shape[0] <= 20:
            break
    (a, b), _us = both(s, 3)
    apart += not all(torch.equal(p, q) for p, q in zip(a, b))
    (o1, n1, r1), (o2, n2, r2) = (tuple(t.cpu().numpy() for t in q) for q in (vllm(s), a))
    for r in range(R):
        total += 1
        other += not (n1[r] == n2[r] and r1[r] == r2[r] and (o1[r, :n1[r]] == o2[r, :n1[r]]).all())
check("both stations' outputs are the same", apart == 0, f"{apart} of 200 steps differ")
check("they are vLLM's", other <= 1, f"{other} of {total} requests differ")
lines = [w.line() for w in wires]
check("every message arrived", all(int(w.status[0]) == 0 and int(w.status[2]) == 0 for w in wires) and
      all(int(x.err) == 0 for x in states), "; ".join(lines))

for what, R, n in (("1 conversation, 5 rows", 1, 5), ("4 conversations, 8 rows", 4, 2), ("8 conversations, 16 rows", 8, 2),
                   ("4 conversations, 20 rows", 4, 5)):
    s = step(R, np.array([False] * R), "candidates", n)
    t = {m: statistics.median(sorted(both(s, m)[1] for _ in range(40))[:30]) for m in (2, 3, 2, 3)}
    print(f"{what}, from the half heads to the outputs, us: the logits cross (K31_VERIFY1=2) {t[2]:.1f}, the sums cross (3) {t[3]:.1f}",
          flush=True)
(a, b), _us = both(s, 2)
(c, d), _us = both(s, 3)
check("K31_VERIFY1=2 over the same wire gives the same outputs", all(torch.equal(p, q) for p, q in zip(a, c)) and
      all(torch.equal(p, q) for p, q in zip(a, b)))
print("VERIFY3 WIRE: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
os._exit(1 if fails else 0)                                         # (the proxies' threads)
