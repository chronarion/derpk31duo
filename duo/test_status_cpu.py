"""duo/status.py (duo.sh status) on made-up /duo/health answers, CPU only, standard library:
  1. in the lockstep: both engines' steps, lost messages and unlike inputs, nothing about leaving
  2. after the other station left: its counts in the lockstep as before, the ones counted alone apart, "(expected)"
  3. an engine without the split (an older one): its raw status words, as before
  4. one station down: "down", and the lead line says which one serves alone
   python3 -I duo/test_status_cpu.py      ("STATUS CPU: ALL PASS")"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def health(state="LOCK", down=(), a=None, b=None):
    eng = {}
    for s, t in (("A", a), ("B", b)):
        e = {"seq": 48210, "status": [7, 0, 93, 0, 2] + [0] * 11}
        if t is not None:
            e["tally"] = t
        eng[s] = e
    return {"state": state, "ready": True, "down": list(down), "in_flight": 2, "engines": eng, "log": [],
            "counters": {"requests": 214, "failed": 0, "same": 212, "differ": 0, "left_lockstep": 1}}


def status(h, role="B"):
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "status.py")], input=json.dumps(h), text=True,
                       capture_output=True, env=dict(os.environ, ROLE=role, URL="http://127.0.0.1:8113"), timeout=30)
    return r.returncode, r.stdout


clean = {"lockstep": [0, 0, 0, 0, 0], "after_leaving": [0, 0, 0, 0, 0]}
rc, out = status(health(a=clean, b=clean))
check("in the lockstep: both engines, 0 lost, 0 unlike, nothing about leaving",
      rc == 0 and out.count("0 messages lost, 0 inputs unlike") == 2 and "left" not in out.split("\n", 3)[-1], f"\n{out}")
left = {"lockstep": [1, 0, 0, 0, 2], "after_leaving": [2, 0, 93, 0, 0]}
rc, out = status(health(state="SOLO-A", down=("B",), a=left, b=clean))
line_a = [x for x in out.splitlines() if x.strip().startswith("the other station")]
check("after the other station left: the lockstep's counts, the rest apart and expected",
      rc == 0 and line_a and "1 messages lost, 0 inputs unlike" in line_a[0] and
      "after the other station left: 95 (expected)" in line_a[0], f"\n{out}")
check("... the station that is down says so, and the lead line who serves", "this station       down" in out and
      "the other station alone" in out.splitlines()[0], f"\n{out}")
rc, out = status(health())
check("an engine without the split: its raw words", rc == 0 and out.count("7 messages lost, 0 inputs unlike") == 2 and
      "expected" not in out, f"\n{out}")
print("STATUS CPU: " + ("ALL PASS" if not fails else f"FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
