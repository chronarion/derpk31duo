"""CPU: K31_HQ_PIECES (duo/hq.cu's k_hq<NU, true>; docs/hq.md, "h in pieces"), without a GPU:
  1. the switch: hq.py takes 0 and 1, refuses other values and form 3
  2. the kernel's two copies of h, modelled from duo/hq.cu's constants and index formulas (read from the source, which must
     still hold the lines this model mirrors): for every block of both widths (NU 3072: 152 blocks, 2048: 120) and T 1-8,
     the first copy is the PW words of a row that the block's rounds read before the wait for the rest; the two copies
     cover each row's 3,584 words once; every copy is 16-byte aligned with a size a multiple of 16; the bytes each barrier
     expects are the bytes its copies bring; the rest's barrier sits 8-byte aligned after x; and the 16 bytes it adds
     leave the routing front's block room beside the kernel's at 1-7 rows, as without it
   python3 tests/test_hq_pieces_cpu.py       ("HQ PIECES CPU: ALL PASS")"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SRC = open(os.path.join(REPO, "duo", "hq.cu")).read()
fails = []


def check(name, ok, more=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + more if more else ''}", flush=True)
    if not ok:
        fails.append(name)


# 1. the switch (a fresh interpreter each: hq.py reads the environment at import)
def imp(env):
    e = {k: v for k, v in os.environ.items() if k not in ("K31_HQ_PIECES", "K31_HQ_FORM")}
    e.update(PYTHONPATH=os.path.join(REPO, "engine"), **env)
    r = subprocess.run([sys.executable, "-c", "from k31_engine import hq; print('PIECES', hq.PIECES)"], env=e,
                       capture_output=True, text=True, timeout=300)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]


rc, out = imp({})
check("K31_HQ_PIECES unset: off", rc == 0 and out[0] == "PIECES False", f"rc {rc}, {out[0][:120]}")
rc, out = imp({"K31_HQ_PIECES": "0"})
check("K31_HQ_PIECES=0: off", rc == 0 and out[0] == "PIECES False", f"rc {rc}, {out[0][:120]}")
rc, out = imp({"K31_HQ_PIECES": "1"})
check("K31_HQ_PIECES=1: on", rc == 0 and out[0] == "PIECES True", f"rc {rc}, {out[0][:120]}")
rc, out = imp({"K31_HQ_PIECES": "2"})
check("K31_HQ_PIECES=2: refused", rc != 0 and "0 or 1" in out[0], f"rc {rc}, {out[0][:120]}")
rc, out = imp({"K31_HQ_PIECES": "1", "K31_HQ_FORM": "3"})
check("K31_HQ_PIECES=1 with K31_HQ_FORM=3: refused", rc != 0 and "form 2" in out[0], f"rc {rc}, {out[0][:120]}")


# 2. the copies, from the source's constants
def const(name):
    m = re.search(rf"\b{name} = ([0-9]+)[,;]", SRC)
    assert m, f"duo/hq.cu: no constant {name}"
    return int(m.group(1))


NW, UNIT, H, NR, NL, UPR, PIECES, PW, XPAD, MAXR, MAXT = (const(n) for n in (
    "NW", "UNIT", "H", "NR", "NL", "UPR", "PIECES", "PW", "XPAD", "MAXR", "MAXT"))
XS, NB0, NBL, UPG = H // 2 + XPAD, NR // 64 * PIECES, NL // 64, H // 32 // NW
ROUND = NW * UNIT
mirrored = [                                           # the lines this model mirrors (k_hq's, as written)
    "const int w0 = n0 > 0 ? (b % PIECES) * PW : 0;",
    "bulk_g2s(xs + t * XS + w0, a.x + (size_t)t * H + 2 * w0, PW * 4, &mx);",
    "if (w0 > 0) bulk_g2s(xs + t * XS, a.x + (size_t)t * H, w0 * 4, mx2);",
    "if (w0 + PW < H / 2) bulk_g2s(xs + t * XS + w0 + PW, a.x + (size_t)t * H + 2 * (w0 + PW), (H / 2 - w0 - PW) * 4, mx2);",
    "mbar_expect_tx(&mx, (uint32_t)(T * PW * 4));",
    "mbar_expect_tx(mx2, (uint32_t)(T * (H / 2 - PW) * 4));",
    "if (i == (n0 > 0 ? n0 : 2)) mbar_wait(mx2, 0);",
    "const uint32_t *xr = x0 + (b % PIECES * NW * UPR + i * NW + wid) * 8;",
    "const uint32_t *xr = x0 + ((i - n0) * NW + wid) * 16;",
    "const uint32_t b0 = cv(xr[0]), b1 = cv(xr[4]);",
    "const uint32_t b0 = cv(xr[0]), b1 = cv(xr[4]), b2 = cv(xr[8]), b3 = cv(xr[12]);",
    "uint64_t *mx2 = (uint64_t *)(xs + T * XS);",
    "(size_t)a.R * ROUND + (size_t)a.T * XS * 4 + (pieces ? 16 : 0);",
    "const uint32_t *x0 = xs + (lane / 4 < T ? lane / 4 : 0) * XS + lane % 4;",
]
miss = [ln for ln in mirrored if ln not in SRC]
check("duo/hq.cu still holds the lines this model mirrors", not miss, "; ".join(m[:70] for m in miss))


def reads(b, i, n0):
    """the words of a row that round i of block b reads (every warp and lane)"""
    w = set()
    for wid in range(NW):
        for lane in range(32):
            if i < n0:
                base = (b % PIECES * NW * UPR + i * NW + wid) * 8 + lane % 4
                w.update((base, base + 4))
            else:
                base = ((i - n0) * NW + wid) * 16 + lane % 4
                w.update((base, base + 4, base + 8, base + 12))
    return w


bad = []
for NU in (3072, 2048):
    G = 2 * (NU // 64) + NBL
    for b in range(G):
        n0 = UPR if b < NB0 else 0
        nu = n0 + UPG
        w0 = (b % PIECES) * PW if n0 > 0 else 0
        first = set(range(w0, w0 + PW))
        rest = [(0, w0)] if w0 > 0 else []
        if w0 + PW < H // 2:
            rest.append((w0 + PW, H // 2))
        cover = sorted(first) + [w for lo, hi in rest for w in range(lo, hi)]
        if sorted(cover) != list(range(H // 2)) or len(cover) != H // 2:
            bad.append(f"NU {NU} b {b}: the copies do not cover a row once")
        for lo, hi in [(w0, w0 + PW)] + rest:          # (bytes: words x 4; h's rows 2 x 7,168 B apart, x's 4 x XS)
            if (lo * 4) % 16 or ((hi - lo) * 4) % 16 or (XS * 4) % 16 or (H * 2) % 16:
                bad.append(f"NU {NU} b {b}: a copy [{lo}, {hi}) not 16-byte aligned")
        if PW * 4 + sum((hi - lo) * 4 for lo, hi in rest) != H * 2 or sum((hi - lo) * 4 for lo, hi in rest) != (H // 2 - PW) * 4:
            bad.append(f"NU {NU} b {b}: the barriers' bytes are not their copies'")
        wait = n0 if n0 > 0 else 2
        for i in range(nu):
            r = reads(b, i, n0)
            if i < wait and not r <= first:
                bad.append(f"NU {NU} b {b}: round {i} reads past the first copy before the wait")
            if not r <= set(range(H // 2)):
                bad.append(f"NU {NU} b {b}: round {i} reads outside a row")
        if wait >= nu:
            bad.append(f"NU {NU} b {b}: never waits for the rest")
check("both widths, every block: the first copy holds what the rounds before the wait read; the copies cover each row "
      "once, 16-byte aligned; each barrier expects its copies' bytes", not bad, "; ".join(bad[:4]))
# the rest's barrier after x: 8-byte aligned; the front's block (28 KB with its reserve) beside the kernel's at 1-7 rows
FRONT = 28672                                          # (docs/hq-rows.md: 20.8 + 6.2 KB of static memory, + 1 KB)
SMEM_SM, STATIC, RESERVE, R = 233472, 1336, 1024, 3
al = all((R * ROUND + T * XS * 4) % 8 == 0 for T in range(1, MAXT + 1))
fit = all((R * ROUND + T * XS * 4 + 16) + STATIC + RESERVE + FRONT <= SMEM_SM for T in range(1, 8))
same = all(((R * ROUND + T * XS * 4) + STATIC + RESERVE + FRONT <= SMEM_SM) ==
           ((R * ROUND + T * XS * 4 + 16) + STATIC + RESERVE + FRONT <= SMEM_SM) for T in range(1, MAXT + 1))
check("the rest's barrier 8-byte aligned after x at 1-8 rows; the front's block still fits beside at 1-7 rows, and the 16 "
      "bytes change the fit at no row count", al and fit and same, f"aligned {al}, fits {fit}, same {same}")
print("HQ PIECES CPU: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
sys.exit(1 if fails else 0)
