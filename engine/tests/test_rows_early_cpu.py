"""K31_BAND_ROWS_EARLY (1.10 items M1 + M3; docs/rtx-answer.md 17): the send's rows into their request slot and announced
as soon as they are made, the RTX's copy of them before the tag. CPU checks:
  layout  band_mailbox.h's DOOR_ROWS is the doorbell line's word after the hint's six (112), inside the line, and the
          fused band library's export says the same; band._FrontWait ends with rflags where rtxband_fused.cu's FrontWait
          has it (64 bytes); service.py's _RtxSvc ends with rows_early and is the RtxSvc of the built service library
          (rtxband_svc_args_bytes); rows_key is (forward & 0xFFFF) | 1 << 16 (a work list's pad0, never 0)
  switch  hook.ROWS_EARLY only with K31_BAND_ROWS_EARLY=1 on top of K31_BAND_SEND_AUX=1 and K31_FRONT_HINT=1;
          _send_rows gives the send's FrontWait fields with rflags 1 after any of its three forms (the front's word; with
          K31_HQ's latent rows' word and the stamps row; with K31_FRONT_EARLY's rword) and leaves them alone when off;
          k31.sh hands the sidecar the same variable
The GPU sides are tests/test_front_gpu.py's rows-early section (the GB300's send) and sidecar/tests/test_rows_early.py
(the RTX's poller, from a CPU sender).
   python3 tests/test_rows_early_cpu.py      (in the image: duo/run_cpu_tests.sh)   ("ROWS EARLY CPU: ALL PASS")"""
import ctypes
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
REPO = os.path.join(ENG, "..")
LIBS = os.environ.get("K31_LIB_DIR", os.path.join(ENG, "band"))
SIDE = os.path.join(REPO, "build", "sidecar")
fails, skips = [], []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------------------------------------------------- layout
hdr = open(os.path.join(REPO, "sidecar", "band", "band_mailbox.h")).read()
m = re.search(r"constexpr uint64_t DOOR_ROWS = DOOR_HINT2 \+ 8 \* HINT2_WORDS;", hdr)
h2 = re.search(r"constexpr uint64_t DOOR_HINT2 = (\d+);", hdr)
hw = re.search(r"constexpr int HINT2_WORDS = (\d+);", hdr)
door_rows = int(h2.group(1)) + 8 * int(hw.group(1)) if (m and h2 and hw) else -1
check("DOOR_ROWS: the doorbell line's word after the hint's six words, inside the line",
      door_rows == 112 and "static_assert(DOOR_ROWS + 8 <= 128" in hdr, f"({door_rows})")
check("rows_key: (forward & 0xFFFF) | 1 << 16, and ROWS_TAG_MASK the tag's 48 bits",
      "return int((fwd & 0xFFFF) | 0x10000);" in hdr and "ROWS_TAG_MASK = (1ull << 48) - 1;" in hdr)

sys.path.insert(0, ENG)
from k31_engine import band  # noqa: E402

for name in ("librtxband_fused_j.so", "librtxband_fused_v4.so"):
    fb = os.path.join(LIBS, name)
    if not os.path.exists(fb):
        skips.append(f"{name} not built")
        continue
    lb = ctypes.CDLL(fb)
    ok = all(hasattr(lb, s) for s in ("rtxband_fused_front_wait_bytes", "rtxband_fused_front_rflags_offset",
                                      "rtxband_fused_door_rows"))
    check(f"FrontWait ({name}): 64 bytes, rflags where band._FrontWait has it; DOOR_ROWS the header's",
          ok and lb.rtxband_fused_front_wait_bytes() == ctypes.sizeof(band._FrontWait) == 64 and
          lb.rtxband_fused_front_rflags_offset() == band._FrontWait.rflags.offset == 56 and
          band._FrontWait._fields_[-1][0] == "rflags" and lb.rtxband_fused_door_rows() == door_rows,
          f"(library {lb.rtxband_fused_front_wait_bytes() if ok else '?'} B, rflags at "
          f"{lb.rtxband_fused_front_rflags_offset() if ok else '?'}, DOOR_ROWS {lb.rtxband_fused_door_rows() if ok else '?'})")

sys.path.insert(0, os.path.join(REPO, "sidecar"))
try:
    from band.service import _RtxSvc  # noqa: E402
    svc_ok = True
except Exception as ex:  # noqa: BLE001
    check("sidecar's service.py imports", False, f"({type(ex).__name__}: {ex})")
    svc_ok = False
if svc_ok:
    check("_RtxSvc ends with rows_early", _RtxSvc._fields_[-1][0] == "rows_early", str(_RtxSvc._fields_[-1]))
    found = False
    for name in ("librtxband_svc_k2.so", "librtxband_svc.so"):
        fs = os.path.join(SIDE, name)
        if not os.path.exists(fs):
            continue
        found = True
        ls = ctypes.CDLL(fs)
        ok = hasattr(ls, "rtxband_svc_args_bytes")
        check(f"RtxSvc ({name}): the service library reads service.py's _RtxSvc",
              ok and ls.rtxband_svc_args_bytes() == ctypes.sizeof(_RtxSvc),
              f"(library {ls.rtxband_svc_args_bytes() if ok else '?'} B, module {ctypes.sizeof(_RtxSvc)} B)")
    if not found:
        skips.append("the sidecar's service library not built")

k31 = open(os.path.join(ENG, "k31.sh")).read()
check("k31.sh hands the sidecar K31_BAND_ROWS_EARLY", "-e K31_BAND_ROWS_EARLY=${K31_BAND_ROWS_EARLY:-0}" in k31)

# ---------------------------------------------------------------------------------------------------------- switch
PROBE = r"""
import sys
sys.path.insert(0, %r)
from k31_engine import hook
w = (0x10000, 0x20000, 7)
hq = (0x10000, 0x20000, 7, 0x30000, 0x40000, 31)
ea = (0x10008, 0x20000, 7, 0x30000, 0x40000, 31, 0x10000)
print("RESULT", int(hook.ROWS_EARLY), hook._send_rows(w), hook._send_rows(hq), hook._send_rows(ea), sep="|")
""" % ENG


def probe(**env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("K31_")}
    e.update(env)
    r = subprocess.run([sys.executable, "-c", PROBE], env=e, capture_output=True, text=True, timeout=600)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT|")]
    if r.returncode != 0 or not line:
        return None, (r.stderr or r.stdout)[-600:]
    return line[-1].split("|")[1:], ""


on, err = probe(K31_BAND_SEND_AUX="1", K31_FRONT_HINT="1", K31_BAND_ROWS_EARLY="1")
if on is None:
    check("hook with K31_BAND_ROWS_EARLY=1 imports", False, err)
else:
    check("K31_BAND_ROWS_EARLY=1 with the send behind the front: on", on[0] == "1", on[0])
    check("the send's fields from the front's word: rflags 1, the rest as before",
          on[1] == str((0x10000, 0x20000, 7, None, None, 0, None, 1)), on[1])
    check("... with K31_HQ's latent rows' word and the stamps row", on[2] == str(
        (0x10000, 0x20000, 7, 0x30000, 0x40000, 31, None, 1)), on[2])
    check("... with K31_FRONT_EARLY's early word and rword", on[3] == str(
        (0x10008, 0x20000, 7, 0x30000, 0x40000, 31, 0x10000, 1)), on[3])
off, err = probe(K31_BAND_SEND_AUX="1", K31_FRONT_HINT="1")
check("without K31_BAND_ROWS_EARLY: off, the fields as they were", off is not None and off[0] == "0" and
      off[1] == str((0x10000, 0x20000, 7)), str(off[:2]) if off else err)
noaux, err = probe(K31_BAND_ROWS_EARLY="1")
check("K31_BAND_ROWS_EARLY=1 without the send behind the front (K31_BAND_SEND_AUX): off",
      noaux is not None and noaux[0] == "0", str(noaux[:2]) if noaux else err)
fw = band._FrontWait(*(0x10000, 0x20000, 7, None, None, 0, None, 1))
check("band._FrontWait takes _send_rows' eight fields", fw.rflags == 1 and fw.word == 0x10000 and not fw.rword)

if fails:
    print(f"ROWS EARLY CPU: {len(fails)} FAILED: {'; '.join(fails)}", flush=True)
elif skips:      # (duo/run_cpu_tests.sh counts a last line with SKIPPED as skipped: the layouts need the build)
    print(f"ROWS EARLY CPU: SKIPPED ({'; '.join(skips)}; the other checks passed)", flush=True)
else:
    print("ROWS EARLY CPU: ALL PASS", flush=True)
sys.exit(1 if fails else 0)
