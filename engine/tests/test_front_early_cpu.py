"""K31_FRONT_EARLY (1.10 item M4; docs/rtx-answer.md 16): the routing front's early word for the band's send. CPU checks:
  layout  noprep._Front's last field `early` lies where csrc/k31front.cu's FrontArgs has it, and band._FrontWait's last
          field `rword` where rtxband_fused.cu's FrontWait has it (the built libraries' exports: skipped without them)
  switch  hook.FRONT_EARLY only with K31_FRONT_EARLY=1 on top of K31_BAND_SEND_AUX=1 and K31_FRONT_HINT=1; _early_of gives
          the second word of the call's _FWORD slot (None when off or without a word); _send_wait puts the early word
          first and the front's own word last (as rword), with or without K31_HQ's latent rows' word and the stamps row,
          and gives the send's fields back unchanged when the front made no early word
  guard   noprep.front_kernel refuses an early word at done's own address before anything is launched
The GPU side (the same request, tag, state and cut picks' mean sum with and without the early word, the rows read only
after the front's own word) is tests/test_front_gpu.py's early section.
   python3 tests/test_front_early_cpu.py      (in the image: duo/run_cpu_tests.sh)   ("FRONT EARLY CPU: ALL PASS")"""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
LIBS = os.environ.get("K31_LIB_DIR", os.path.join(ENG, "band"))
fails, skips = [], []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------------------------------------------------- layout
sys.path.insert(0, ENG)
from k31_engine import noprep  # noqa: E402

fl = os.path.join(LIBS, "libk31front.so")
if os.path.exists(fl):
    lib = ctypes.CDLL(fl)
    if hasattr(lib, "k31_front_early_offset"):
        check("FrontArgs: noprep._Front's size and the early word's place are the library's",
              lib.k31_front_args_bytes() == ctypes.sizeof(noprep._Front) and
              lib.k31_front_early_offset() == noprep._Front.early.offset and
              noprep._Front._fields_[-1][0] == "early",
              f"(library {lib.k31_front_args_bytes()} B, early at {lib.k31_front_early_offset()}; module "
              f"{ctypes.sizeof(noprep._Front)} B, early at {noprep._Front.early.offset})")
    else:
        check("FrontArgs: libk31front.so has k31_front_early_offset (built from this tree)", False)
else:
    skips.append("libk31front.so not built")

from k31_engine import band  # noqa: E402

for name in ("librtxband_fused_j.so", "librtxband_fused_v4.so"):
    fb = os.path.join(LIBS, name)
    if not os.path.exists(fb):
        skips.append(f"{name} not built")
        continue
    lb = ctypes.CDLL(fb)
    ok = hasattr(lb, "rtxband_fused_front_wait_bytes") and hasattr(lb, "rtxband_fused_front_rword_offset")
    check(f"FrontWait ({name}): band._FrontWait's size and rword's place are the library's",
          ok and lb.rtxband_fused_front_wait_bytes() == ctypes.sizeof(band._FrontWait) == 64 and
          lb.rtxband_fused_front_rword_offset() == band._FrontWait.rword.offset == 48 and
          band._FrontWait._fields_[-2][0] == "rword",   # (then rflags: K31_BAND_ROWS_EARLY, tests/test_rows_early_cpu.py)
          f"(library {lb.rtxband_fused_front_wait_bytes() if ok else '?'} B, rword at "
          f"{lb.rtxband_fused_front_rword_offset() if ok else '?'}; module {ctypes.sizeof(band._FrontWait)} B, rword at "
          f"{band._FrontWait.rword.offset})")

# the fields as hook passes them: a FrontWait from _send_wait's tuple, None for absent pointers
fw = band._FrontWait(0x1008, 0x2000, 7, None, None, 0, 0x1000)
check("band._FrontWait takes _send_wait's seven fields", fw.word == 0x1008 and fw.rword == 0x1000 and not fw.xword)

# ---------------------------------------------------------------------------------------------------------- switch
PROBE = r"""
import sys
sys.path.insert(0, %r)
from k31_engine import hook
w = (0x10000, 0x20000, 7)
hq = (0x10000, 0x20000, 7, 0x30000, 0x40000, 31)
print("RESULT", int(hook.FRONT_EARLY), hook._early_of(w), hook._early_of(None), hook._send_wait(w, 0x10008),
      hook._send_wait(hq, 0x10008), hook._send_wait(hq, None) == hq, hook._send_wait(w, None) == w, sep="|")
""" % ENG


def probe(**env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("K31_")}
    e.update(env)
    r = subprocess.run([sys.executable, "-c", PROBE], env=e, capture_output=True, text=True, timeout=600)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT|")]
    if r.returncode != 0 or not line:
        return None, (r.stderr or r.stdout)[-600:]
    return line[-1].split("|")[1:], ""


on, err = probe(K31_BAND_SEND_AUX="1", K31_FRONT_HINT="1", K31_FRONT_EARLY="1")
if on is None:
    check("hook with K31_FRONT_EARLY=1 imports", False, err)
else:
    check("K31_FRONT_EARLY=1 with the send behind the front: on", on[0] == "1", str(on[0]))
    check("the early word: the second word of the call's slot; none without a word", on[1] == str(0x10000 + 8) and
          on[2] == "None", f"{on[1]} {on[2]}")
    check("the send's words without K31_HQ's fields: the early word, then the counter and tag, rword the front's",
          on[3] == str((0x10008, 0x20000, 7, None, None, 0, 0x10000)), on[3])
    check("... with K31_HQ's latent rows' word and the stamps row kept in place",
          on[4] == str((0x10008, 0x20000, 7, 0x30000, 0x40000, 31, 0x10000)), on[4])
    check("no early word: the send's fields as they were", on[5] == "True" and on[6] == "True", f"{on[5]} {on[6]}")
off, err = probe(K31_BAND_SEND_AUX="1", K31_FRONT_HINT="1")
check("without K31_FRONT_EARLY: off, no early word", off is not None and off[0] == "0" and off[1] == "None",
      str(off[:2]) if off else err)
noaux, err = probe(K31_FRONT_EARLY="1")
check("K31_FRONT_EARLY=1 without the send behind the front (K31_BAND_SEND_AUX): off",
      noaux is not None and noaux[0] == "0", str(noaux[:2]) if noaux else err)

# ---------------------------------------------------------------------------------------------------------- guard
import torch  # noqa: E402

T, E, K = 2, 896, 16
row = torch.full((E,), -1, dtype=torch.int32)
bank = torch.full((E,), -1, dtype=torch.int32)
mm_idx, mm_w = torch.zeros(16, K, dtype=torch.int64), torch.zeros(16, K, dtype=torch.float32)
lg, bias = torch.zeros(T, E, dtype=torch.float32), torch.zeros(E, dtype=torch.float32)
word, ctr = torch.zeros(2, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)
try:
    noprep.front_kernel(T, row, bank, 3, 428, 16, mm_idx, mm_w, lg, bias, True, 1.0,
                        done=(word.data_ptr(), ctr.data_ptr(), 7), early=word.data_ptr())
    check("an early word at done's own address is refused", False, "(no error)")
except ValueError as ex:
    check("an early word at done's own address is refused, before any launch", True, f"({ex})")
except Exception as ex:  # noqa: BLE001
    check("an early word at done's own address is refused, before any launch", False, f"({type(ex).__name__}: {ex})")

if fails:
    print(f"FRONT EARLY CPU: {len(fails)} FAILED: {'; '.join(fails)}", flush=True)
elif skips:      # (duo/run_cpu_tests.sh counts a last line with SKIPPED as skipped: the layout needs the build)
    print(f"FRONT EARLY CPU: SKIPPED ({'; '.join(skips)}; the other checks passed)", flush=True)
else:
    print("FRONT EARLY CPU: ALL PASS", flush=True)
sys.exit(1 if fails else 0)
