"""The residency line's landing counts and its behind-the-plan warning (Residency._log_landings), no GPU.

On a stand-in holding only what the method reads: promotions landed per forward tick since the last line (from det_log,
which keeps the ticks that landed or decided something), the promotions put off a tick (not read yet / by K31_LAND_MAX),
and the warning's cause: the drive only when its readers are 70% busy or more, else every landing buffer in use, else
rows whose own promotions are still landing; the prompt budget named when prompt sub-ticks ran since the last line.
Also: the landing loop's deferral split adds up (a promotion put off by K31_LAND_MAX is counted as such).
  python3 tests/test_res_logline_cpu.py
"""
import os
import sys
import types

os.environ["K31_RES_DET"] = "3,3"                 # (every setting the module reads at import, set here: a value left in
os.environ["K31_LAND_MAX"] = "16"                 # the environment must not change the text, and K31_RES_PROMPT=1
os.environ["K31_PROMOTE_FLIGHT"] = "96"           # would need K31_RES_PLAN=1 at import; the prompt budget's numbers
os.environ["K31_RES_PLAN_FLIGHT"] = "42"          # are read without either)
os.environ["K31_RES_PLAN"] = "0"
os.environ["K31_RES_PROMPT"] = "0"
os.environ["K31_RES_PROMPT_NOW"] = "0"
os.environ["K31_RES_PROMPT_FLIGHT"] = "768"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import residency as R  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def stand_in(det_log, wait=0, flight=42, busy=0.05, defer=(0, 0)):
    return types.SimpleNamespace(det_log=list(det_log), plan_wait=[(0, 0, 0, 5)] * wait, flight={i: 0 for i in range(flight)},
                                 watch=types.SimpleNamespace(busy=busy), n_defer=list(defer))


f = R.Residency._log_landings
pl = types.SimpleNamespace(t=20)

# 1. steady decode: 16 / 16 / 10 a decision, every third tick decides; ticks without landings are not in det_log
s = stand_in([(t, (16, 16, 10)[t % 3], 0, 0, 42 if t % 3 == 0 else 0) for t in range(30)], defer=(3, 52))
m = f(s, 30, 0, pl)
check("landed a tick: 10 ticks of 10, 20 of 16, none in 0; put off 3 unread and 52 by the cap",
      "promotions landed a tick: none in 0 ticks, 1-15 in 10, 16 in 20, more in 0 (most 16)" in m
      and "put off a tick: 3 not read yet, 52 by K31_LAND_MAX=16" in m and "WARNING" not in m, f"({m})")
# 2. the next line counts only what came since: 6 new ticks, 4 without landings
s.det_log += [(30, 5, 0, 0, 0), (33, 0, 0, 0, 42)]
s.n_defer = [3, 60]
m = f(s, 6, 0, pl)
check("the next line: only the ticks since the last line; ticks that decided without landing count as none",
      "none in 5 ticks, 1-15 in 1, 16 in 0, more in 0 (most 5)" in m and "put off a tick: 0 not read yet, 8 by" in m, f"({m})")
# 3. the warning's cause
w_busy = f(stand_in([], wait=100, flight=96, busy=0.9), 10, 0, pl)
w_buf = f(stand_in([], wait=700, flight=96, busy=0.05), 10, 23, pl)
w_vic = f(stand_in([], wait=60, flight=50, busy=0.1), 10, 0, pl)
check("behind the plan in decode with busy readers: the drive, the decode budget",
      "WARNING: 100 swaps behind the plan (the oldest was to land 15 ticks ago; K31_RES_PLAN_FLIGHT=42 at K31_RES_DET=3,3): "
      "this station's drive cannot keep up (readers 90% busy)" in w_busy, f"({w_busy})")
check("behind the plan during prompts with idle readers and every buffer in use: the buffers, the prompt budget",
      "prompt decisions of up to K31_RES_PROMPT_FLIGHT=768 swaps a piece): all K31_PROMOTE_FLIGHT=96 landing buffers "
      "are in use (readers 5% busy: not the drive)" in w_buf, f"({w_buf})")
check("behind the plan with free buffers and idle readers: rows whose own promotions are still landing",
      "they wait for rows whose own promotions are still landing (readers 10% busy)" in w_vic, f"({w_vic})")
check("no warning at or below K31_RES_PLAN_FLIGHT swaps behind", "WARNING" not in f(stand_in([], wait=42), 10, 0, pl))
# 4. no det_log, no watch (objects built by hand elsewhere): no error
bare = types.SimpleNamespace(plan_wait=[], flight={})
check("a stand-in without det_log, watch or counters", "none in 7 ticks" in f(bare, 7, 0, pl))

print("RES LOGLINE: ALL PASS" if not fails else f"RES LOGLINE: {len(fails)} FAILED")
sys.exit(1 if fails else 0)
