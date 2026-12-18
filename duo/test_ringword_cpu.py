"""The proxy's word mode (K31_LS_WORD, docs/word-ring.md) on the CPU alone: duo/duolink.cc compiled with a fake queue
pair (duo/test_ringword_cpu.cc, round 12's proxy_word_test) whose post_send records what the proxy posts, while a thread
plays the send kernels by the protocol (plain rings, and rings by parts whose flags land in any order, with the fake post
stalling now and then so the sender runs whole rings ahead). Six runs, 13 million rings: K 16, 2, 128 and 1, by parts
from 3% to 100%. Pass: every ring posted exactly once, in order, with its own offset and length.
  python3 duo/test_ringword_cpu.py        (g++ and libibverbs' headers, as the vLLM image has them; ~1-2 min)
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [(3000000, 16, 50, 1), (2000000, 2, 80, 2), (2000000, 16, 100, 3), (2000000, 128, 30, 4), (1000000, 1, 50, 5),
        (3000000, 16, 3, 6)]


def main():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "pwt")
        b = subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-I", HERE, "-o", exe,
                            os.path.join(HERE, "test_ringword_cpu.cc"), "-libverbs", "-ldl", "-lpthread"],
                           capture_output=True, text=True)
        if b.returncode != 0:
            if "ibverbs" in b.stderr and ("cannot find" in b.stderr or "No such file" in b.stderr):
                print("RINGWORD CPU: SKIPPED (no libibverbs here)")
                return 0
            print(b.stderr[-3000:])
            print("RINGWORD CPU: FAILED (the build)")
            return 1
        fails = 0
        for n, k, parts, seed in RUNS:
            r = subprocess.run([exe, str(n), str(k), str(parts), str(seed)], capture_output=True, text=True, timeout=600)
            last = (r.stdout.strip().split("\n") or [""])[-1]
            ok = r.returncode == 0 and "ALL PASS" in last
            print(f"{'PASS' if ok else 'FAIL'} {n} rings, K {k}, {parts}% by parts, seed {seed}: {last}")
            if not ok:
                print(r.stdout[-2000:] + r.stderr[-1000:])
                fails += 1
    print(f"RINGWORD CPU: {'ALL PASS' if not fails else f'{fails} FAILED'} ({sum(x[0] for x in RUNS):,} rings)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
