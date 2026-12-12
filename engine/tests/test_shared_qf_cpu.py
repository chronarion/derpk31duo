"""CPU check of K31_SHARED_QF's handoff (router16.take_quant; route A, round 7 item 1), no GPU: after router16.route
stashed a call's FP8 copy, take_quant (1) returns it for the same rows tensor once: the codes' first T rows and the
scales as vLLM lays them out (a [56, T] block seen as [T, 56], strides (1, T)); (2) returns None for other rows (another
tensor, another row count, another dtype) and after it was taken; (3) with no form found (mode 0) route stashes nothing.
gemv is a stand-in recording its quantization arguments.
  python3 tests/test_shared_qf_cpu.py      (in the image: torch on CPU)"""
import os
import sys

os.environ["K31_ROUTER_LEAN"] = "1"
os.environ["K31_SHARED_QF"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import router16  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


CALLS = []


def fake_gemv(x, w, out=None, red=None, pdl=None, xq=None, xs=None, qmode=0):
    CALLS.append((x.data_ptr(), qmode, xq is not None and xq is router16._QF["xq"]))
    if qmode:
        T = x.shape[0]
        xq.view(torch.uint8)[:T].fill_(7)
        xs[:56 * T].copy_(torch.arange(56 * T, dtype=torch.float32))
    return torch.zeros(x.shape[0], 896)


router16.gemv = fake_gemv
router16._S["ok"] = True
router16._QF.update(mode=1, xq=torch.zeros((16, 7168), dtype=torch.uint8).view(torch.float8_e4m3fn),
                    xs=torch.zeros(56 * 16, dtype=torch.float32))
w = torch.zeros((896, 7168), dtype=torch.bfloat16)
x = torch.zeros((5, 7168), dtype=torch.bfloat16)
y = router16.route(x, w)
check("route with a form: router16 runs with the copy into the static buffers",
      y is not None and CALLS[-1] == (x.data_ptr(), 1, True), str(CALLS))
got = router16.take_quant(x)
ok = got is not None
if ok:
    xq, xs = got
    want = torch.arange(56 * 5, dtype=torch.float32).view(56, 5).t()
    ok = tuple(xq.shape) == (5, 7168) and bool((xq.view(torch.uint8) == 7).all()) and tuple(xs.shape) == (5, 56) \
        and xs.stride() == (1, 5) and torch.equal(xs, want)
check("take_quant on the same rows: the codes' first T rows and vLLM's column-major scales", ok)
check("taken once: a second take_quant gives None", router16.take_quant(x) is None)
router16.route(x, w)
other = torch.zeros((5, 7168), dtype=torch.bfloat16)
check("another rows tensor: None", router16.take_quant(other) is None)
check("the same storage, another row count: None", router16.take_quant(x[:4]) is None)
check("float32 rows: None", router16.take_quant(x.float()) is None)
check("still there for the right rows", router16.take_quant(x) is not None)
router16._QF.update(mode=0, src=None)
CALLS.clear()
router16.route(x, w)
check("no form found (mode 0): plain router16, nothing stashed",
      CALLS == [(x.data_ptr(), 0, False)] and router16.take_quant(x) is None, str(CALLS))
print(f"SHARED QF CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
