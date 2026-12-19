"""The engine's start-up refusals that its settings alone decide, run without a GPU (1.9.1, after windows R191 and R191b
had refused two-station starts: duo/win/binddry.sh in the CPU gate). It imports the hook as the engine does (every
module's own parse checks run at import) and then calls the guard functions the engine itself calls first when it
connects or binds: hook.config_guard (the lockstep and the modes), lockstep.config_guard, latetier.config_guard (with the
hook's K31_MODE, K31_DEFER and K31_FUSE_UP, as bind gets them) and kdaheads.config_guard. Each is the same code the
engine runs, so a settings refusal shows here before a station starts.

Not covered (they need the engine's objects, a library or the serve command line; docs/late-tier.md lists them): the
pool's and the libraries' presence, the layers' and the maps' checks, the residency plan's checks inside its bind, the
port check of the timing-only switches, vLLM's breakable graphs for the modes.

    python3 -I -c 'import sys; sys.path[:0] = ["/engine/hook", "/engine"]; from k31_engine import startguard;
                   sys.exit(startguard.main())'
with the engine's environment (engine/k31.sh env PROFILE). One line a step; the last: STARTGUARD: PASS or FAIL. If the
hook itself cannot be imported here for a reason that is not a refusal (no GPU where its import wanted one, say), the
other guards still run from their own modules and the last line says PASS without the hook's guard (the CPU suite's
tests import the hook too)."""
from __future__ import annotations

import importlib
import os


def _state(e: Exception) -> str:
    # the engine's refusals are RuntimeErrors that name the setting ("K31_..." or "K31 ..."); any other exception is the
    # check itself failing here
    return "REFUSED" if isinstance(e, RuntimeError) and str(e).startswith("K31") else "COULD NOT RUN"


def run() -> list:
    """[(step, state, message)]: state "ok", "REFUSED" (the engine would refuse to start) or "COULD NOT RUN"."""
    rows, mods = [], {}

    def step(name, fn):
        try:
            fn()
            rows.append((name, "ok", ""))
        except Exception as e:  # noqa: BLE001 (a refusal, or any failure of the check itself)
            rows.append((name, _state(e), f"{type(e).__name__}: {str(e)[:700]}"))

    def imp(m):
        mods[m] = importlib.import_module(f"k31_engine.{m}")

    step("import the hook (each module's parse checks)", lambda: imp("hook"))
    if rows[-1][1] == "REFUSED":
        return rows
    for m in ("lockstep", "latetier", "kdaheads", "lsadmit", "duomode", "hq"):
        step(f"import {m}", lambda m=m: imp(m))
    hook, ls, lt, kh = (mods.get(k) for k in ("hook", "lockstep", "latetier", "kdaheads"))
    if hook is not None:
        step("hook.config_guard (the lockstep, the modes and the admission)", hook.config_guard)
        mode, defer, fuse_up = hook.MODE, hook.DEFER, hook.FUSE_UP
    else:                                    # (hook.py's own parse of the three, line for line)
        mode = os.environ.get("K31_MODE", "hbm")
        defer = os.environ.get("K31_DEFER", "0") == "1"
        fuse_up = os.environ.get("K31_FUSE_UP", "0") == "1"
    if ls is not None and ls.on():
        step("lockstep.config_guard", ls.config_guard)
        if kh is not None and ls.KDA_HEADS:
            step("kdaheads.config_guard", kh.config_guard)
    if lt is not None and lt.MODE not in ("", "0"):
        step("latetier.config_guard", lambda: lt.config_guard(mode, defer, fuse_up))
    return rows


def main() -> int:
    rows = run()
    for name, state, msg in rows:
        print(f"startguard: {name}: {state}" + (f": {msg}" if msg else ""))
    bad = [r for r in rows if r[1] != "ok"]
    hook_only = len(bad) == 1 and bad[0] is rows[0] and bad[0][1] == "COULD NOT RUN"
    if not bad:
        print("STARTGUARD: PASS")
    elif hook_only:
        print(f"STARTGUARD: PASS without the hook's guard (its import here: {bad[0][2][:200]})")
    else:
        print(f"STARTGUARD: FAIL ({len(bad)} of {len(rows)} steps)")
    return 0 if not bad or hook_only else 1
