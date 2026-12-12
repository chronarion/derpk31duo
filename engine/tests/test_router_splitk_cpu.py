"""CPU check of K31_ROUTER_SPLITK (hook._patch_router_splitk; round 7 item 4's other form, a rot32-checked arm only):
with "2,6", ll_bf16's dispatch for the router shape (K 7168, N 896) gives split-K 2 with 6 stages for 5-16 rows, its
dot-product kernel below 5 rows and the default (6, 4) above 16, as before; the table's other shapes are untouched; a
value that is not "S,N" leaves everything as it was. The GB300's tables stand in for the device on CPU.
  python3 tests/test_router_splitk_cpu.py      (in the image)"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = r"""
import sys
sys.path.insert(0, %r)
from k31_engine import hook
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16 as llm
llm._arch_tuned_configs = lambda: (llm._SM100F_TUNED_DOTPROD_BS, llm._SM100F_TUNED_SPLITK_CONFIGS)
before = {k: dict(v) for k, v in llm._SM100F_TUNED_SPLITK_CONFIGS.items() if k != (7168, 896)}
p = hook.PATCHES.get("vllm.model_executor.kernels.linear.cute_dsl.ll_bf16")
if p is not None:
    p(llm)
g = llm.LLBf16Gemm()
d = {M: g.dispatch(M=M, K=7168, N=896) for M in (1, 4, 5, 8, 16, 17, 64)}
after = {k: dict(v) for k, v in llm._SM100F_TUNED_SPLITK_CONFIGS.items() if k != (7168, 896)}
print("RESULT", int(p is not None), ";".join(f"{M}:{k.backend}:{k.split_k}:{k.num_stages}" for M, k in d.items()),
      int(before == after))
""" % os.path.join(HERE, "..")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def probe(val):
    e = dict(os.environ)
    e.pop("K31_ROUTER_SPLITK", None)
    if val is not None:
        e["K31_ROUTER_SPLITK"] = val
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, env=e, timeout=300)
    for ln in r.stdout.splitlines():
        if ln.startswith("RESULT "):
            _, patched, disp, same = ln.split()
            return int(patched), dict((int(x.split(":")[0]), tuple(x.split(":")[1:])) for x in disp.split(";")), int(same)
    return r.stdout[-300:] + r.stderr[-500:]


got = probe("2,6")
want = {1: ("dotprod", "0", "0"), 4: ("dotprod", "0", "0"), 5: ("splitk", "2", "6"), 8: ("splitk", "2", "6"),
        16: ("splitk", "2", "6"), 17: ("splitk", "6", "4"), 64: ("splitk", "6", "4")}
check("K31_ROUTER_SPLITK=2,6: (2, 6) for 5-16 rows, the dot-product kernel below, (6, 4) above; other shapes untouched",
      isinstance(got, tuple) and got[0] == 1 and got[1] == want and got[2] == 1, f"({got})")
got = probe(None)
check("unset: no patch, (6, 4) from 5 rows", isinstance(got, tuple) and got[0] == 0 and got[1][5] == ("splitk", "6", "4"),
      f"({got})")
got = probe("2-6")
check("'2-6' (not S,N): the patch leaves the table as it was", isinstance(got, tuple) and got[1][5] == ("splitk", "6", "4"),
      f"({got})")
print(f"ROUTER SPLITK CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
