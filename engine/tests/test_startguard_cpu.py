"""CPU check of the engine's start-up guards (1.9.1, 12-19: windows R191 and R191b refused two-station starts on their
settings alone): each guard function the engine runs first (hook.config_guard, lockstep.config_guard,
latetier.config_guard, kdaheads.config_guard), in a fresh interpreter for each case since the modules read their
settings at import. Each refuses what it should and passes 1.9.1's own settings: the default mode (word mode on), quality
mode (the tier without word mode, the modes on) and the windows' late arms (the modes off under K31_LS_HARNESS=1).
No GPU.

    docker run --rm -v "$PWD":/w -w /w -e PYTHONPATH=/w/engine --entrypoint python3 vllm/vllm-openai:kimi-k31 \\
        engine/tests/test_startguard_cpu.py                                                ("STARTGUARD CPU: ALL PASS")
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, ".."))
CALLS = {
    "lockstep": "from k31_engine import lockstep; lockstep.config_guard()",
    "latetier": "from k31_engine import latetier; latetier.config_guard('staged', False, False)",
    "latetier-hbm": "from k31_engine import latetier; latetier.config_guard('hbm', False, False)",
    "kdaheads": "from k31_engine import kdaheads; kdaheads.config_guard()",
    "hook": "from k31_engine import hook; hook.config_guard()",
}
PROBE = ("try:\n"
         "    {call}\n"
         "    print('GUARD OK')\n"
         "except RuntimeError as ex:\n"
         "    print('GUARD REFUSED: ' + str(ex))\n")
# settings as the profiles and windows give them (only what the guards read)
LS = {"K31_LS": "B", "K31_LS_LEAN": "1", "K31_LS_UPST": "1", "K31_SHARED_SIDE": "3"}
TIER = {"K31_LATE": "1", "K31_LATE_LAG": "2", "K31_LATE_ANY": "1", "K31_LATE_LAND": "attn", "K31_LATE_OPERAND": "block",
        "K31_LATE_POST": "unitk", "K31_LATE_CAP": "4", "K31_LATE_SLOTS": "4"}
MODES = {"K31_DUO_MODES": "1", "K31_LS_ADMIT": "1"}
OFF = {"K31_DUO_MODES": "0", "K31_LS_ADMIT": "0"}
fails = []


def run(name, guard, env, want):
    """want: None (passes) or a piece of the refusal's message"""
    e = {k: v for k, v in os.environ.items() if not k.startswith("K31_")}
    e.update(env)
    e["PYTHONPATH"] = ENGINE + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e.setdefault("HOME", "/tmp")
    try:
        p = subprocess.run([sys.executable, "-c", PROBE.format(call=CALLS[guard])], env=e, capture_output=True,
                           text=True, timeout=900)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        out = "timed out"
    got = [ln for ln in out.splitlines() if ln.startswith("GUARD ")]
    g = got[-1] if got else "no GUARD line: " + " | ".join(out.strip().splitlines()[-3:])[:300]
    ok = (g == "GUARD OK") if want is None else (g.startswith("GUARD REFUSED: ") and want in g)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {g[:200]}")
    if not ok:
        fails.append(name)


# 1. the lockstep (word mode and the late tier, the ranks, the lean path)
run("lockstep: quality mode's transport (the tier, no word mode)", "lockstep", {**LS, **TIER, "K31_LS_WORD": "0"}, None)
run("lockstep: the default's word mode without the tier", "lockstep", {**LS, "K31_LS_WORD": "2"}, None)
run("lockstep: the tier with word mode (R191b, 02:20)", "lockstep", {**LS, **TIER, "K31_LS_WORD": "2"},
    "the late tier is validated without word mode")
run("lockstep: word mode with three stations", "lockstep", {**LS, "K31_LS_WORD": "2", "K31_LS_RANKS": "3"},
    "needs two stations")
run("lockstep: the tier with three stations", "lockstep", {**LS, **TIER, "K31_LS_RANKS": "3"},
    "the late tier's message is the duo's")
run("lockstep: the lean path without the staged up-projection", "lockstep", {**LS, "K31_LS_UPST": "0"},
    "K31_LS_LEAN=1 needs K31_LS_UPST=1")
# 2. the late tier (the modes or the window's harness; the lockstep's form; the staged mode)
run("latetier: quality mode (the modes on)", "latetier", {**LS, **TIER, **MODES}, None)
run("latetier: the modes off without a harness (R191, 01:03)", "latetier", {**LS, **TIER, **OFF},
    "needs K31_DUO_MODES=1 and K31_LS_ADMIT=1")
run("latetier: the modes off under a window's harness", "latetier", {**LS, **TIER, **OFF, "K31_LS_HARNESS": "1"}, None)
run("latetier: the anytime job without the lockstep", "latetier", {**TIER, **MODES, "K31_LATE_OPERAND": "0"},
    "K31_LATE_ANY needs the lockstep")
run("latetier: the operand at lag 1", "latetier", {**LS, **TIER, **MODES, "K31_LATE_LAG": "1", "K31_LATE_ANY": "0"},
    "K31_LATE_OPERAND needs the lockstep")
run("latetier: not in staged mode", "latetier-hbm", {**LS, **TIER, **MODES}, "needs K31_MODE=staged")
run("latetier: K31_LATE=gpu", "latetier", {**LS, **TIER, **MODES, "K31_LATE": "gpu"}, "is not built")
# 3. the KDA heads
run("kdaheads: with the KDA core and the padded MXFP4 projections", "kdaheads",
    {**LS, "K31_LS_KDA_HEADS": "1", "K31_KDA_CORE": "1", "K31_MXFP4_PAD": "1"}, None)
run("kdaheads: without the KDA core", "kdaheads", {**LS, "K31_LS_KDA_HEADS": "1", "K31_KDA_CORE": "0",
                                                    "K31_MXFP4_PAD": "1"}, "needs K31_KDA_CORE=1")
# 4. the hook (the modes, the admission, the lockstep's side path)
run("hook: the duo with the modes and the admission", "hook", {**LS, **MODES}, None)
run("hook: the window's mirror path (the modes off)", "hook", {**LS, **OFF, "K31_LS_HARNESS": "1"}, None)
run("hook: the modes without the admission", "hook", {**LS, "K31_DUO_MODES": "1", "K31_LS_ADMIT": "0"}, "go together")
run("hook: the modes without the lockstep", "hook", {"K31_DUO_MODES": "1", "K31_LS_ADMIT": "1"}, "needs K31_LS")
run("hook: the lockstep without the shared side", "hook", {**LS, **MODES, "K31_SHARED_SIDE": "0"},
    "needs K31_SHARED_SIDE")
print("STARTGUARD CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
