"""The ring as one word (K31_LS_WORD, docs/word-ring.md), read from the sources alone: no build, no GPU.

A lockstep channel's ring is either a descriptor and a bell (the old way) or one 64-bit word (word mode), and the proxy
reads a channel by the mode its Chan was made with. So every kernel that rings a lockstep channel must take word mode from
ring_k's bits, and every lockstep channel and kernel call must get the same RING_ARG; the channels of the vocabulary split
(vsplit.py, vsx.cu, verify1.cu) and of the prompt rows (rowsx.py, ycx.cu) keep descriptors and never get the bits.
Checked here:
  1. lockstep.py: RING_ARG carries the bits; every duolink.Chan takes RING_ARG; RING_K is used only for sizes.
  2. vsplit.py, rowsx.py, verify1.py: no RING_ARG (their rings stay descriptors).
  3. the CUDA sources that ring lockstep channels: every kernel that rings (a bell's sequence store or a descriptor
     before a ring, or a direct store of the band's bell) reads word mode, or is one of the named kernels that ring
     other channels (1.9: band_finish_joint_rows, K31_LS_JOINT_LEAN's finish, rang the bell's count directly: fixed)
  4. the descriptor-only sources (vsx.cu, ycx.cu, verify1.cu) have no word mode.
  5. K31_LS_RECV_NOFENCE: the receivers' system fences (upst.cu's four, k_x_recv's, i8rows' one) are each behind the
     switch's flag, the flag is set wherever the arguments are made, and nothing removes a fence unconditionally.
  python3 duo/test_ringsites_cpu.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAIL = []


def src(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else ': ' + detail}")
    if not ok:
        FAIL.append(name)


def calls(text, head):
    """The full text of every call that starts with head (up to its matching parenthesis)."""
    out, i = [], text.find(head)
    while i >= 0:
        j, depth = i + len(head), 1
        while depth and j < len(text):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
        out.append(text[i:j])
        i = text.find(head, j)
    return out


def kernels(text):
    """{name: body} of every __global__ function (from its signature to the matching brace)."""
    out = {}
    for m in re.finditer(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+|__maxnreg__\([^)]*\)\s+)*(\w+)", text):
        i = text.find("{", m.end())
        j, depth = i + 1, 1
        while depth and j < len(text):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        out[m.group(1)] = text[m.start():j]
    return out


# 1. lockstep.py
ls = src("engine/k31_engine/lockstep.py")
check("lockstep.py: RING_ARG holds word mode's bits (31: word, 30: asynchronous)",
      re.search(r"RING_ARG = RING_K \| \(0x80000000 if WORD else 0\) \| \(0x40000000 if WORD == 2 else 0\)", ls) is not None)
chans = calls(ls, "duolink.Chan(")
bad = [c.split("\n")[0][:90] for c in chans if "RING_ARG" not in c]
check(f"lockstep.py: every duolink.Chan ({len(chans)}) takes RING_ARG", chans != [] and not bad, "; ".join(bad))
uses = [ln.strip()[:100] for ln in ls.split("\n")
        if re.search(r"\bRING_K\b", ln) and not re.match(r"\s*#", ln)
        and not re.search(r"^RING_K = |^RING_ARG = |DESC_BYTES \* RING_K", ln.strip())]
check("lockstep.py: RING_K only in the sizes (every ring argument is RING_ARG)", not uses, "; ".join(uses))
chans2 = calls(ls, "duolink.make_chan2(")
bad = [c.split("\n")[0][:90] for c in chans2 if "RING_ARG" not in c]
check(f"lockstep.py: every duolink.make_chan2 ({len(chans2)}) takes RING_ARG (N-way: word mode refused, RING_ARG = RING_K)",
      not bad, "; ".join(bad))
check("lockstep.py: word mode refused with more than two stations (a word holds one offset for source and landing)",
      re.search(r"if WORD and n > 2:", ls) is not None and re.search(r"config_guard\(self\.n_ranks\)", ls) is not None)
check("lockstep.py: the RDMA write ordering check runs on two stations as well as on more (K31_LS_REQUIRE_ORDER)",
      re.search(r"self\.qs, self\.rems = \[self\.q\], \[self\.rem\]\n\s+_order_check\(lnk, self\.qs, ", ls) is not None
      and len(re.findall(r"^\s+_order_check\(lnk, self\.qs, ", ls, re.M)) == 2)
vsp = src("engine/k31_engine/vsplit.py")
check("2.0: every queue pair asked too: the second cable's (lockstep.py), the head's on two stations and on more "
      "(vsplit.py)", re.search(r"_order_check\(lnk, \[self\.q2\], ", ls) is not None
      and re.search(r"_order_check\(lnk, \[q\], ", vsp) is not None and re.search(r"_order_check\(lnk, qs, ", vsp) is not None)
check("lockstep.py: the late tier (K31_LATE) refused with word mode (validated without it: its channel's RING_ARG is RING_K)",
      re.search(r"if LATE and WORD:\n\s+raise RuntimeError", ls) is not None)

# 2. the channels that keep descriptors
for rel in ("engine/k31_engine/vsplit.py", "engine/k31_engine/rowsx.py", "engine/k31_engine/verify1.py"):
    check(f"{rel}: no RING_ARG (its rings stay descriptors)", "RING_ARG" not in src(rel))

# 3. the functions that ring lockstep channels (kernels, or the device helpers they call)
RINGS = re.compile(r"->seq, |descriptor before the r|ring_word\(|st_sys\(m\.bell|ls_st64\(ls\.bell, prev \+ 1\)")
WORD = re.compile(r"DUO_RING_WORD|ls_word\(|ring_k & 0x80000000u?\)")   # (a test of bit 31 of ring_k)
HEAD = re.compile(r"^(?:template\s*<[^>]*>\s*)?(?:static\s+|inline\s+)*(?:__global__|__device__|DEV)\b[^;]*?(\w+)\s*\(")
OTHER = {   # functions that ring channels other than the lockstep's (duo.py's bells, the old send API): no word mode
    "duo/duok.cu": {"k_send", "k_req_peer", "k_stream_send", "k_x_send"},
}


def functions(text):
    """[(name, text)] of every function defined at column 0 (a kernel or a device helper), to its closing brace."""
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        m = HEAD.match(lines[i])
        if not m:
            i += 1
            continue
        j = i
        if not (lines[i].count("{") and lines[i].count("{") == lines[i].count("}")):   # (not a one-line function)
            j = i + 1
            while j < len(lines) and lines[j].rstrip() != "}":
                j += 1
        out.append((m.group(1), "\n".join(lines[i:j + 1])))
        i = j + 1
    return out


for rel in ("duo/duok.cu", "duo/hq.cu", "duo/shi8.cu", "engine/k31_engine/csrc/dsar.cu",
            "engine/k31_engine/csrc/kdacore.cu", "sidecar/band/rtxband_fused.cu"):
    fns = functions(src(rel))
    ringing = [n for n, body in fns if RINGS.search(body) and n != "ring_word"]
    bad = [n for n, body in fns if RINGS.search(body) and n != "ring_word" and n not in OTHER.get(rel, set())
           and not WORD.search(body)]
    check(f"{rel}: every function that rings a lockstep channel reads word mode ({', '.join(ringing)})",
          ringing != [] and not bad, ", ".join(bad))
    gone = [k for k in OTHER.get(rel, set()) if k not in {n for n, _ in fns}]
    check(f"{rel}: the named functions of other channels still exist", not gone, ", ".join(gone))

# 4. the descriptor-only sources
for rel in ("duo/vsx.cu", "duo/ycx.cu", "engine/k31_engine/csrc/verify1.cu"):
    check(f"{rel}: no word mode (descriptors only)", WORD.search(src(rel)) is None)

# 5. K31_LS_RECV_NOFENCE
up = src("duo/upst.cu")
check("upst.cu: the four receive fences behind a.nofence",
      up.count("if (!a.nofence) __threadfence_system();") == 4, str(up.count("if (!a.nofence) __threadfence_system();")))
made = len(re.findall(r"UpArgs a\{", up.split('extern "C" {', 1)[1]))
check(f"upst.cu: a.nofence set wherever the arguments are made ({made})",
      made > 0 and up.count("a.nofence = recv_nofence();") == made, str(up.count("a.nofence = recv_nofence();")))
dk = src("duo/duok.cu")
recv = kernels(dk).get("k_x_recv", "")
check("duok.cu: k_x_recv's fence behind its nofence argument", "if (!nofence) __threadfence_system();" in recv)
launches = re.findall(r"k_x_recv<<<.*?\);", dk, re.S)
check(f"duok.cu: every k_x_recv launch ({len(launches)}) passes recv_nofence()",
      launches != [] and all("recv_nofence()" in x for x in launches))
i8 = src("engine/k31_engine/csrc/i8rows.cu")
check("i8rows.cu: the receive fence behind a.nofence, and Args.nofence",
      i8.count("if (!a.nofence) __threadfence_system();") == 1 and re.search(r"\n  int nofence;", i8) is not None)
i8p = src("engine/k31_engine/i8rows.py")
check("i8rows.py: _Args.nofence, set from K31_LS_RECV_NOFENCE",
      '("nofence", ctypes.c_int)' in i8p and "a.nofence = " in i8p.replace("a.xg, a.nofence = ", "a.nofence = ")
      and "K31_LS_RECV_NOFENCE" in i8p)
for rel in ("duo/upst.cu", "duo/duok.cu", "engine/k31_engine/csrc/i8rows.cu"):
    t = src(rel)
    check(f"{rel}: no fence removed unconditionally", "(round 12: no system fence:" not in t
          and "// (round 12: no fence here." not in t)

print(f"RING SITES CPU: {'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
