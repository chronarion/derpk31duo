"""K31_DRAFT_CTX_FORK=end (ctxearly.py; 1.6, round 19 item 7): test_between_streams_cpu.py in the configurations the fork
point changes, each in a process of its own (the switches are read at import): the drafter's context projection forked at
the forward's end, with the verify head whole and by halves, with K31_DRAFT_CTX_EARLY 2 and 3, and today's fork point as
the control. Each must keep every check: the launches that share a buffer in the serial order, the context rows' K and V
bit for bit the unpatched drafter's, and the fork before (end) or after (head) its step's verify head.
  python3 tests/test_ctxfork_cpu.py      (in the image, no GPU)"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [dict(MODE="2", HALVES="1", FORK="end"), dict(MODE="3", HALVES="1", FORK="end"),
        dict(MODE="2", HALVES="0", FORK="end"), dict(MODE="3", HALVES="0", FORK="end"),
        dict(MODE="2", HALVES="1", FORK="head")]
fails = 0
for r in RUNS:
    p = subprocess.run([sys.executable, os.path.join(HERE, "test_between_streams_cpu.py")], env={**os.environ, **r},
                       capture_output=True, text=True, timeout=1200)
    out = (p.stdout + p.stderr).strip().split("\n")
    last = [x for x in out if x.startswith("BETWEEN STREAMS CPU TEST")]
    ok = p.returncode == 0 and last and "ALL PASS" in last[-1]
    fork = [x for x in out if "K31_DRAFT_CTX_FORK=" in x and x.startswith(("PASS", "FAIL"))]
    print(f"{'PASS' if ok else 'FAIL'} {' '.join(f'{k}={v}' for k, v in r.items())}: "
          f"{(fork or ['no fork-point check'])[0][:110]}; {last[-1] if last else 'no verdict'}")
    if not ok:
        print("\n".join(x for x in out if x.startswith("FAIL"))[:3000])
        fails += 1
print(f"CTX FORK CPU: {'ALL PASS' if not fails else f'{fails} FAILED'} ({len(RUNS)} configurations)")
sys.exit(1 if fails else 0)
