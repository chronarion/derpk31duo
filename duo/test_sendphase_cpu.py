"""duo/sendphase.py on synthetic phase files (lockstep.py's snapshot form: a header (time, rows, cols), then rows x cols
int64): the send's points after h and the steps between them, with and without the routing front's early word
(K31_FRONT_EARLY, column [23]) and the rows' announcement (K31_BAND_ROWS_EARLY, [14]), the finish's wait as ms a step, and the
refusal of a file from a tree without the send's
stamps (24 columns). Standard library only.
   python3 duo/test_sendphase_cpu.py      (in the image: duo/run_cpu_tests.sh)   ("SENDPHASE CPU: ALL PASS")"""
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def snapshot(path, layers, cols=32):
    """one snapshot of 93 layers x 8 calls; layers: {layer: {column: value}} for call 0, the rest 0"""
    rows = 93 * 8
    v = [0] * (rows * cols)
    for L, pts in layers.items():
        for k, x in pts.items():
            v[L * 8 * cols + k] = x
    with open(path, "wb") as fh:
        fh.write(struct.pack("<dqq", 0.0, rows, cols) + struct.pack("<%dq" % len(v), *v))


def run(path):
    r = subprocess.run([sys.executable, os.path.join(HERE, "sendphase.py"), path], capture_output=True, text=True)
    return r.returncode, [" ".join(x.split()) for x in r.stdout.splitlines()]


def has(lines, want):
    return any(want in x for x in lines)


h = 10 ** 9
base = {0: h, 17: h + 18300, 20: h + 19400, 21: h + 23000, 22: h + 29500, 24: h + 23700, 25: h + 29500, 26: h + 18800,
        27: h + 29600, 28: h + 31900, 29: h + 32400, 1: h + 70000, 2: h + 74000, 30: 6300 | (10500 << 32),
        31: 30000 | (40000 << 32)}
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "ls-phase-B.bin")
    snapshot(p, {3: {**base, 15: 5 * 256 + 4}})
    rc, out = run(p)
    check("today's form: the points and steps", rc == 0 and has(out, "send: tag out [29] 32.4") and
          has(out, "word -> seen 0.7") and has(out, "seen -> plan done 5.8") and has(out, "word -> tag out 9.4") and
          not has(out, "early word -> seen"), " / ".join(x for x in out if "[29]" in x or "word -> " in x)[:300])
    check("the finish's wait as ms a step (4 us in one of 35 layers' rows: 4.00 a layer, 0.140 ms over 35 layers)",
          has(out, "the finish's wait ([2] - [1], >= 0) mean 4.00 (0.140 ms a step over 35 layers)"),
          " / ".join(x for x in out if "finish's wait" in x)[:300])
    # (QSENDW) the RTX's own steps from [30] / [31] (released 6.3, first worker 10.5, sum stored 30.0, done 40.0 us
    # after the tag was seen) and the picks [20] (h + 19.4) to the answer [2] (h + 74.0), the finish waiting ([1] 70.0)
    check("the RTX's own steps and picks -> answer known (QSENDW)",
          has(out, "RTX: released -> first worker 4.2") and has(out, "RTX: released -> done 33.7") and
          has(out, "RTX: sum stored -> done 10.0") and has(out, "picks -> answer known 54.6") and
          has(out, "... where the finish waited 54.6 ( 54.6, 54.6) n=1 (1 of 1 calls)"),
          " / ".join(x for x in out if "RTX: " in x or "answer known" in x or "waited" in x)[:400])
    # K31_FRONT_EARLY: the early word at h + 20.4, seen at 21.0, the plan from there, the tag 2.7 us sooner
    early = {**base, 15: 6 * 256 + 4, 23: h + 20400, 24: h + 21000, 25: h + 26800, 27: h + 26900, 28: h + 29200,
             29: h + 29700}
    p = os.path.join(d, "ls-phase-A.bin")
    snapshot(p, {3: early})
    rc, out = run(p)
    check("the early word's form: its point and steps", rc == 0 and has(out, "early word out [23] 20.4") and
          has(out, "picks -> early word 1.0") and has(out, "early word -> seen 0.6") and
          has(out, "early word -> front's word 2.6") and has(out, "send: tag out [29] 29.7"),
          " / ".join(x for x in out if "early" in x or "[29]" in x)[:300])
    # K31_BAND_ROWS_EARLY on top: the rows seen at h + 18.8, stored, fenced and announced at 21.1; the work list's store
    # alone takes [27] -> [28] 0.9, the tag at 28.4
    rows = {**early, 15: 7 * 256 + 4, 14: h + 21100, 28: h + 27800, 29: h + 28400}
    p = os.path.join(d, "ls-phase-D.bin")
    snapshot(p, {3: rows})
    rc, out = run(p)
    check("the rows' announcement: its point and steps", rc == 0 and has(out, "send: rows announced [14] 21.1") and
          has(out, "rows seen -> announced 2.3") and has(out, "announced -> tag out 7.3") and
          has(out, "send: tag out [29] 28.4"), " / ".join(x for x in out if "announced" in x or "[29]" in x)[:300])
    p = os.path.join(d, "ls-phase-C.bin")
    snapshot(p, {}, cols=24)
    rc, out = run(p)
    check("a tree without the send's stamps (24 columns) is refused", rc != 0)

print("SENDPHASE CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)), flush=True)
sys.exit(1 if fails else 0)
