"""1.9.1 (H6, the unchecked tail): the sampling messages' trailer on the CPU, without a GPU.
  - verify1.cu's trailer (TR_BYTES 48: the head input checksum, the payload's digest, len | tag | flags, seq last) and its
    status words (WS_*) match vsplit.py's (WS_*, WS_WORDS 16), and seq is posted and polled at +40;
  - the messages' lengths are padded to 16 (the trailer's 64-bit words aligned) and fit the slots with the trailer at every
    row count up to the kernel's 40;
  - the handshake's magic differs from 1.9's with K31_VERIFY1=3 (a 1.9 station and a 1.9.1 one do not connect);
  - the wire's failure() reports the three new checks once each, and its line names them;
  - K31_TAIL_FAULT's values (tests only).
   python3 -I test_tail_cpu.py      ("TAIL: ALL PASS")"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
fails = 0


def check(name, cond, info=""):
    global fails
    print(f"{'PASS' if cond else 'FAIL'} {name}{' ' + str(info) if info and not cond else ''}", flush=True)
    fails += 0 if cond else 1


cu = open(os.path.join(HERE, "..", "k31_engine", "csrc", "verify1.cu")).read()
vs = open(os.path.join(HERE, "..", "k31_engine", "vsplit.py")).read()
tr = int(re.search(r"constexpr uint32_t TR_BYTES = (\d+);", cu).group(1))
ws_cu = dict((k, int(v)) for k, v in re.findall(r"WS_([A-Z_]+) = (\d+)", re.search(r"enum \{ WS_TIMEOUT[^}]*\}", cu).group(0)))
names = re.search(r"^WS_TIMEOUT, (.*) = (.*)$", vs, re.M)
ws_py = dict(zip(["TIMEOUT"] + [n.strip()[3:] for n in names.group(1).split(",")], [int(x) for x in names.group(2).split(",")]))
check("the trailer is 48 bytes", tr == 48, tr)
check("verify1.cu's status words are vsplit.py's", all(ws_py.get(k) == v for k, v in ws_cu.items()), (ws_cu, ws_py))
check("vsplit.py's status view has 16 words (the 64 bytes it allocates)", re.search(r"^WS_WORDS = 16$", vs, re.M) is not None)
check("seq posted and polled at +40", "st_sys(m.slot + len + 40, r.seq)" in cu and "m.land + len + 40" in cu)
check("the descriptor carries the trailer", "(len + TR_BYTES)" in cu)
two = cu.split("k_verify_n")[0]                             # (the two-station kernel's part of the file)
check("message 0's verdict crosses blocks in ctr[1]: 1 passed, 3 failed (the block that checked it)",
      "atomicExch(&a.ctr[1], s_ok0 ? 1u : 3u)" in two and "atomicExch(&a.ctr[1], 1u)" not in two)
check("message 1's sender reads it: invalid when bit 1 is set or the word is still 0 (its wait gave up: unknown)",
      "const unsigned m0 = *(volatile unsigned *)&a.ctr[1];" in two
      and "tail_flags(a, m0 == 0u || (m0 & 2u) != 0u)" in two and "tail_flags(a, !s_ok0)" not in two)
check("the rows are read from the snapshot, never the landing slot", "a.msg[0].land + t" not in cu.split("k_verify_n")[0]
      and "a.msg[1].land + t" not in cu.split("k_verify_n")[0])

# the lengths: message 0 16 N + (4 N + 15) / 16 * 16, message 1 16 N; the slots: rows x 24 + 64 (vsplit.py, TAG_V)
cap = re.search(r"\*\*\{t: rows \* (\d+) \+ (\d+) for t in TAG_V\}", vs)
per, extra = int(cap.group(1)), int(cap.group(2))
ok_al = ok_fit = True
for n in range(1, 41):
    l0, l1 = 16 * n + (4 * n + 15) // 16 * 16, 16 * n
    ok_al &= l0 % 16 == 0 and l1 % 16 == 0
    ok_fit &= max(l0, l1) + tr <= n * per + extra or max(l0, l1) + tr <= 40 * per + extra
check("both messages' lengths are multiples of 16 at 1-40 rows (the trailer's words aligned)", ok_al)
check("payload + trailer fit the slots at 1-40 rows", ok_fit and 16 * 40 + 160 + tr <= 40 * per + extra)
check("the handshake's magic changes with K31_VERIFY1=3", "0x56535431 if os.environ.get(\"K31_VERIFY1\", \"0\") == \"3\"" in vs)

# the wire's failure(): each new check reported once, then quiet; its line names them
os.environ.setdefault("K31_VERIFY1", "3")
try:
    import torch
    from k31_engine import vsplit
except Exception as ex:                                      # noqa: BLE001
    check("vsplit imports", False, f"{type(ex).__name__}: {ex}")
else:
    w = object.__new__(vsplit.CudaWire)
    w.status = torch.zeros(vsplit.WS_WORDS, dtype=torch.int32)
    w.seen, w.spans_h, w.proxy = (0, 0, 0, 0, 0), 0, 0
    w.lnk = type("L", (), {"lk": type("K", (), {"duo_proxy_failed": staticmethod(lambda p: 0)})()})()
    first = w.failure()
    w.status[vsplit.WS_HEAD] = 1
    w.status[vsplit.WS_FIRST_SEQ] = 12345 * 256 + 251
    w.status[vsplit.WS_FIRST_KIND] = vsplit.WS_HEAD
    got = w.failure()
    again = w.failure()
    w.status[vsplit.WS_PEER] = 1
    peer = w.failure()
    check("failure(): quiet, then a head input mismatch reported once", first is None and got is not None and again is None
          and "head inputs differed 1" in got and "step 12345 tag 251" in got, got)
    check("failure(): a message marked invalid by the other station reported", peer is not None
          and "marked invalid by the other station 1" in peer, peer)
    from k31_engine import verify1
    check("K31_TAIL_FAULT: none, a kind, a kind at a forward",
          verify1.tail_fault("") == (0, -1) and verify1.tail_fault("flip0") == (1, -1) and verify1.tail_fault("cks@77") == (3, 77))
    try:
        verify1.tail_fault("flip9")
        bad = False
    except RuntimeError:
        bad = True
    check("K31_TAIL_FAULT: an unknown kind refused", bad)

print("TAIL: ALL PASS" if not fails else f"TAIL: {fails} FAILED")
sys.exit(1 if fails else 0)
