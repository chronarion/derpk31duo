"""B's engine mode (duo/bsvc.py --engine) against the engine's own requester (k31_engine/duo.py, K31_DUO_SHARED) on
one station: both processes on the same GB300 (they time-slice it, so the times mean nothing; this checks function).
For PASSES passes over every MoE layer at row counts 5 / 10 / 15 / 20 in turn, eagerly and then from a CUDA graph
replayed several times (the engine's decode path), the rows B returns are compared bit for bit with the shared chain
run here with the same conversion (bsvc.Shared) on the same h. Then the engine's join order: the requests of a joint
batch's chunks on a side stream, all before any wait (the guard waits for the earlier ones there), and the waits on
the main stream at the joins, each by its call's own seq; eagerly and from a replayed graph. With /out mounted, the
stamps and the clock pings go to /out/a-dump.json (B writes its snapshot beside it; clockmap.py --same-station).
   python3 -I test_engine_mode.py     (env: K31_DUO_PEER, K31_DUO_CORE; mounts as svc.sh's: /engine, /src, /duo,
                                       /model)                                 ("ENGINE MODE: ALL PASS")"""
import os
import sys
import time

os.environ["K31_DUO_SHARED"] = "1"
sys.path.insert(0, "/src")
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

PASSES = int(os.environ.get("PASSES", "2"))
dev = torch.device("cuda")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


from vllm.config import CompilationConfig, CompilationMode, VllmConfig, set_current_vllm_config  # noqa: E402

_CTX = set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE,
                                                                               custom_ops=["all"])))
_CTX.__enter__()                       # kept: a dropped context manager would reset the config when collected
import json  # noqa: E402

import bsvc  # noqa: E402
from k31_engine import duo, w8a16  # noqa: E402
from vllm.model_executor.layers.activation import SituAndMul  # noqa: E402

cfg = json.load(open("/model/config.json"))
tc = cfg.get("text_config", cfg)
act = SituAndMul(beta=float(tc["activation_situ_beta"]), linear_beta=float(tc["activation_situ_linear_beta"]))
layers = list(range(int(tc.get("first_k_dense_replace", 1)), int(tc["num_hidden_layers"])))
t = time.time()
ref = {k: bsvc.Shared("/model", k, act, w8a16) for k in layers}
print(f"reference shared chains of {len(ref)} layers in {time.time() - t:.1f} s", flush=True)
duo.setup(dev)
D = duo.get()
P0 = D.ping(32)                                      # the first burst of armed clock pings (the dump ends with one)


class Moe:
    def __init__(self, idx):
        self.experts = type("E", (), {})()
        self.experts._k31 = type("S", (), {"idx": idx})()


g = torch.Generator(device=dev).manual_seed(5)
Ts = [5, 10, 15, 20]
n = bad = 0
t = time.time()
for p in range(PASSES):
    for i, k in enumerate(layers):
        T = Ts[(i + p) % 4]
        h = torch.randn((T, 7168), dtype=torch.bfloat16, device=dev, generator=g)
        out = D.request(Moe(k), h)
        torch.cuda.synchronize()
        n += 1
        bad += int(not torch.equal(out, ref[k](h)))
check(f"eager: {n} requests over {len(layers)} layers at 5 / 10 / 15 / 20 rows, B's rows equal the local chain's "
      f"({bad} unequal; {1e3 * (time.time() - t) / n:.1f} ms per request, time-sliced)", bad == 0 and n > 0)
# the engine's decode path: requests captured in a CUDA graph, replayed
side = torch.cuda.Stream()
hs = {k: torch.randn((5, 7168), dtype=torch.bfloat16, device=dev, generator=g) for k in layers[:6]}
outs = {}
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr, stream=side):
    for k in layers[:6]:
        outs[k] = D.request(Moe(k), hs[k]).clone()
bad = 0
for r in range(4):
    for k in hs:
        hs[k].copy_(torch.randn((5, 7168), dtype=torch.bfloat16, device=dev, generator=g))
    gr.replay()
    torch.cuda.synchronize()
    bad += sum(int(not torch.equal(outs[k], ref[k](hs[k]))) for k in hs)
check(f"graph: 4 replays of a graph of 6 requests (new h each time), B's rows equal the local chain's ({bad} unequal)",
      bad == 0)


def chunks(ks, hs_):
    """The joint path's order: every chunk's request on a side stream (forked from the current one), then on the
    current stream the joins: the side's event, the wait for the call's rows, a copy (the add)."""
    cur = torch.cuda.current_stream()
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        cs = [D.begin(Moe(k), h_, False) for k, h_ in zip(ks, hs_)]
        views = [D.answer(c) for c in cs]
        ev = torch.cuda.Event()
        ev.record(side)
    cur.wait_event(ev)
    res = []
    for c, v in zip(cs, views):
        D.stamp_join(c)
        D.wait_shared(c)
        res.append(v.clone())
    return res


bad = n = 0
ks = layers[6:9]
for r in range(3):                                   # eager, 3 chunks of 5 / 10 / 5 rows
    hs3 = [torch.randn((T, 7168), dtype=torch.bfloat16, device=dev, generator=g) for T in (5, 10, 5)]
    res = chunks(ks, hs3)
    torch.cuda.synchronize()
    bad += sum(int(not torch.equal(o, ref[k](h_))) for o, k, h_ in zip(res, ks, hs3))
    n += 3
hs3 = [torch.randn((T, 7168), dtype=torch.bfloat16, device=dev, generator=g) for T in (5, 10, 5)]
main_ = torch.cuda.Stream()
gr2 = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr2, stream=main_):
    res = chunks(ks, hs3)
for r in range(4):
    for h_ in hs3:
        h_.copy_(torch.randn(h_.shape, dtype=torch.bfloat16, device=dev, generator=g))
    gr2.replay()
    torch.cuda.synchronize()
    bad += sum(int(not torch.equal(o, ref[k](h_))) for o, k, h_ in zip(res, ks, hs3))
    n += 3
check(f"joins on the main stream after all chunks' requests: {n} calls (eager, then 4 graph replays), B's rows equal "
      f"the local chain's ({bad} unequal)", bad == 0 and not D.unwaited)
st = [int(v) for v in D.status.cpu()]
check(f"no timeouts ({st[0]}), every request answered ({st[3]} waits ended, {st[4]} requests sent, seq "
      f"{int(D.seq.item())})", st[0] == 0 and st[3] >= st[4] == int(D.seq.item()))
check(f"armed clock pings answered ({len(P0)} of 32 in the first burst)", len(P0) == 32)
if os.path.isdir("/out"):
    D.dump("/out/a-dump.json", P0, P0[0] if P0 else None)
    print(f"stamps and {len(json.load(open('/out/a-dump.json'))['pings'])} clock pings in /out/a-dump.json", flush=True)
print("ENGINE MODE: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
