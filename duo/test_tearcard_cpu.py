"""2.0's additions to duo/duolink.cc on the CPU alone (duo/test_tearcard_cpu.cc, which compiles duolink.cc with a fake
queue pair): the proxy's test-only tear (duo_proxy_tear: the n-th message to an offset leaves without its first bytes,
the others whole) and the DEVX commands behind the card's own answer to the ordering question (duo_qp_card_order: the
commands' inputs and the two bits' places in their outputs, from mlx5_ifc.h's field widths).
  python3 duo/test_tearcard_cpu.py        (g++ and libibverbs' headers, as the vLLM image has them; seconds)
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "ttc")
        b = subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-I", HERE, "-o", exe,
                            os.path.join(HERE, "test_tearcard_cpu.cc"), "-libverbs", "-ldl", "-lpthread"],
                           capture_output=True, text=True)
        if b.returncode != 0:
            if "ibverbs" in b.stderr and ("cannot find" in b.stderr or "No such file" in b.stderr):
                print("TEARCARD CPU: SKIPPED (no libibverbs here)")
                return 0
            print(b.stderr[-3000:])
            print("TEARCARD CPU: FAILED (the build)")
            return 1
        r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        print(r.stdout[-6000:] + r.stderr[-2000:])
        last = (r.stdout.strip().split("\n") or [""])[-1]
        ok = r.returncode == 0 and last == "TEARCARD CPU: ALL PASS"
        if not ok and "TEARCARD CPU:" not in last:
            print(f"TEARCARD CPU: FAILED (exit {r.returncode})")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
