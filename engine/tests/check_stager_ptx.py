"""K31_LATE_STAGER's two Triton kernels compiled for the GB300 without a GPU (the CPU suite's step before the capture
unit), with the dtypes the tier passes (dst, out, y bf16; z and the coefficients float32):
  - late._lstage with SYNC, in both grids: its wait for its predecessor first and its trigger only after the flag's
    acquire loop (a review, late-11: no dependent admitted while the stager waits for another grid); a gpu-scope acquire
    of the flag (Triton lowers the acquiring add of 0 to one lane's ld.global.gpu.acquire.b64, the value then shared
    through shared memory and a
    CTA barrier, as stager2.py's wait does by hand; an atom with .acquire would do as well); before the first acquire,
    at most one global load (the forward's number); a CTA barrier between the acquire and the first other global load
    (the other lanes' loads come after the lane that acquired); z, y, dst and the coefficients are loaded after it
    (a review, late-7: a failed wait reads nothing but dst, so nothing is read before the acquire); the give-up's counter;
    no clock read (%globaltimer) in it: the wait's bound counts polls, so every warp of a program leaves it together;
    the wait's statistics (an atomic max and two adds, besides the give-up's add);
  - late._lstage without SYNC (no griddepcontrol, no atomic: the CPU tests' form);
  - the add's floating-point contraction the same in _lstage (both grids) and late._ladd (both PDL forms): z + cb y as
    one FMA in all of them, or in none (a review, late-7: the bits hold only if the compiled operations match);
  - late._lrel: a releasing exchange.
    python3 -I engine/tests/check_stager_ptx.py      (the image; PYTHONPATH=engine)          ("STAGER PTX: PASS")"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402

from k31_engine import late  # noqa: E402

TGT = GPUTarget("cuda", 103, 32)
bad = []


def ptx(fn, sig, cx):
    return triton.compile(triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=cx), target=TGT).asm["ptx"]


def ops(p):
    """the instructions of a PTX text, in order (opcode with its suffixes)"""
    out = []
    for ln in p.splitlines():
        s = ln.strip()
        if not s or s.startswith(("//", ".", "{", "}", "$")) or s.endswith(":"):
            continue
        s = re.sub(r"^@!?%\w+\s+", "", s)
        out.append(s.split()[0].rstrip(";"))
    return out


F32 = re.compile(r"^(fma|mul)\..*\.f32(x2)?$")     # (Blackwell's packed f32x2 forms too)


def contraction(p):
    """'fma' when the f32 arithmetic has FMAs, 'mul+add' when it has f32 multiplies and no FMA, else '?'"""
    o = [x for x in ops(p) if F32.match(x)]
    fma = sum(1 for x in o if x.startswith("fma."))
    mul = sum(1 for x in o if x.startswith("mul."))
    return "fma" if fma and not mul else "mul+add" if mul and not fma else f"? (fma {fma}, mul {mul})"


SG = {"dst_ptr": "*bf16", "out_ptr": "*bf16", "z_ptr": "*fp32", "y_ptr": "*bf16", "coef_ptr": "*fp32", "flag_ptr": "*i64",
      "seq_ptr": "*i64", "err_ptr": "*i32", "pst_ptr": "*i32", "HC": "i32", "RSD": "i32", "RSO": "i32", "polls": "i32",
      "BH": "constexpr", "SYNC": "constexpr", "CARVE": "constexpr"}
modes = {}
acqf = {}
for bh in (1024, 8192):
    for sync in (True, False):
        try:
            p = ptx(late._lstage, SG, {"BH": bh, "SYNC": sync, "CARVE": False})
        except Exception as ex:  # noqa: BLE001
            bad.append(f"_lstage BH={bh} SYNC={sync} does not compile: {type(ex).__name__}: {str(ex)[:200]}")
            continue
        order = [ln.split()[0] for ln in p.splitlines() if "griddepcontrol" in ln]
        if sync:
            modes[f"_lstage BH={bh}"] = contraction(p)
            if order != ["griddepcontrol.wait;", "griddepcontrol.launch_dependents;"]:
                bad.append(f"_lstage BH={bh}: the griddepcontrol order is {order} (the wait, then the trigger)")
            if "%globaltimer" in p:
                bad.append(f"_lstage BH={bh}: a clock read (%globaltimer) in the wait: each lane reads its own, so the "
                           f"warps of a program could leave the loop at different polls")
            o = ops(p)
            acq = [i for i, x in enumerate(o) if x.startswith(("atom", "ld")) and ".acquire" in x
                   and (".gpu" in x or ".sys" in x)]       # (an acquiring load or atomic at gpu or system scope)
            if not acq:
                bad.append(f"_lstage BH={bh}: no gpu-scope acquire (ld or atom with .acquire): "
                           f"{[x for x in o if x.startswith(('atom', 'ld.global'))][:8]}")
            else:
                acqf[bh] = sorted({o[i] for i in acq})
                pre = [x for x in o[:acq[0]] if x.startswith("ld.global")]
                if len(pre) > 1:
                    bad.append(f"_lstage BH={bh}: {len(pre)} global loads before the first acquire (only the forward's "
                               f"number may be): {pre[:6]}")
                nxt = [i for i, x in enumerate(o) if i > acq[0] and x.startswith("ld.global") and i not in acq]
                if not nxt or not any(x.startswith(("bar.sync", "barrier.sync")) for x in o[acq[0] + 1:nxt[0]]):
                    bad.append(f"_lstage BH={bh}: no CTA barrier between the acquire and the first other global load")
                trig = [i for i, x in enumerate(o) if x.startswith("griddepcontrol.launch_dependents")]
                if not trig or trig[0] < max(acq):
                    bad.append(f"_lstage BH={bh}: the trigger is not after the acquire loop ({trig} against {max(acq)})")
                adds = [x for x in o if x.startswith(("atom", "red")) and ".add" in x and "acq" not in x]   # (an unused
                #                                                    result may lower to red.add)
                mx = [x for x in o if x.startswith(("atom", "red")) and ".max" in x]
                if len(adds) < 3 or not mx:
                    bad.append(f"_lstage BH={bh}: {len(adds)} counting adds and {len(mx)} max (the give-up's add and "
                               f"the wait's statistics need 3 and 1)")
        elif order or "atom" in p:
            bad.append(f"_lstage BH={bh} SYNC=False: griddepcontrol {order} or an atomic in its PTX")
SA = {"dst_ptr": "*bf16", "out_ptr": "*bf16", "z_ptr": "*fp32", "y_ptr": "*bf16", "coef_ptr": "*fp32", "HC": "i32",
      "RSD": "i32", "RSO": "i32", "BH": "constexpr", "USE_PDL": "constexpr"}
for pdl in (False, True):
    try:
        modes[f"_ladd PDL={pdl}"] = contraction(ptx(late._ladd, SA, {"BH": 1024, "USE_PDL": pdl}))
    except Exception as ex:  # noqa: BLE001
        bad.append(f"_ladd PDL={pdl} does not compile: {type(ex).__name__}: {str(ex)[:200]}")
if len(set(modes.values())) != 1 or any(v.startswith("?") for v in modes.values()):
    bad.append(f"the add's contraction differs or is unclear: {modes}")
try:
    p = ptx(late._lrel, {"flag_ptr": "*i64", "seq_ptr": "*i64"}, {})
    if "release" not in p and ".rel" not in p:
        bad.append("_lrel: no releasing atomic")
except Exception as ex:  # noqa: BLE001
    bad.append(f"_lrel does not compile: {type(ex).__name__}: {str(ex)[:200]}")
for b in bad:
    print("FAIL " + b)
print("STAGER PTX: " + (f"PASS (_lstage in two grids with and without its wait: the acquire {acqf}, nothing read before "
                        f"it, a CTA barrier after it, the give-up counted; the add's contraction "
                        f"{sorted(set(modes.values()))} in _lstage and _ladd alike; _lrel)" if not bad else "FAIL"))
sys.exit(1 if bad else 0)
