"""K31_HQ_EARLY_DSA (2.0): the DSA chain's layers mark their routing front before both o_proj launches, as
kdaheads.forward and dsa_fused do. Source-level checks of k31_engine/dsachain.py's run (as test_ringsites_cpu reads
lockstep.py): by heads, the mark comes after the value kernel's launch (nd.value) and right before kdaheads.receive, with
the index the send used; otherwise right before w.o_proj, with kdaheads.index(w); both behind hq.EARLY_DSA. The references
the chain mirrors are checked the same way. Then hq.py's switch (1: on with K31_HQ_EARLY; 0, the default until its window
reads, as 1.9.1; other values refused) and hq.mark / hq.marked on stand-ins for CUDA's event (the mark of a layer is
taken once, by that layer only).
No GPU. Prints "HQ EARLY DSA CPU: ALL PASS" or the failed checks."""
import ast
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
PKG = os.path.join(ENG, "k31_engine")
fails = []


def check(name, cond, note=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name} {note}")
    if not cond:
        fails.append(name)


def func(path, name):
    tree = ast.parse(open(os.path.join(PKG, path)).read(), path)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n
    return None


def src(node):
    return ast.unparse(node)


def calls(node, text):
    """whether a call whose callee reads `text` occurs in node"""
    return any(isinstance(c, ast.Call) and src(c.func) == text for c in ast.walk(node))


def mark_if(stmt, flag="hq.EARLY_DSA"):
    """the statement is `if <flag ...>: hq.mark(...)`; returns the mark's argument's source, else None"""
    if not isinstance(stmt, ast.If) or flag not in src(stmt.test):
        return None
    for c in ast.walk(stmt):
        if isinstance(c, ast.Call) and src(c.func) == "hq.mark" and c.args:
            return src(c.args[0])
    return None


run = func("dsachain.py", "run")
check("dsachain.run exists", run is not None)
# by heads: the block that returns kdaheads.receive
blocks = [n for n in ast.walk(run) if isinstance(n, (ast.If, ast.For, ast.While, ast.With, ast.FunctionDef))]
heads = None
for b in blocks:
    body = getattr(b, "body", [])
    for i, s in enumerate(body):
        if isinstance(s, ast.Return) and s.value is not None and calls(s.value, "kdaheads.receive"):
            heads = (body, i)
check("dsachain.run returns kdaheads.receive in a block (the by-heads path)", heads is not None)
if heads:
    body, i = heads
    prev = body[i - 1] if i >= 1 else None
    arg = mark_if(prev) if prev is not None else None
    sends = [s for s in body[:i - 1] if calls(s, "nd.value")]
    send_idx = None
    for s in sends:
        for c in ast.walk(s):
            if isinstance(c, ast.Call) and src(c.func) == "ls.kda_send" and c.args:
                send_idx = src(c.args[0])
    check("by heads: `if hq.EARLY_DSA: hq.mark(...)` right before the return of kdaheads.receive", arg is not None,
          src(prev)[:120] if prev is not None else "nothing before it")
    check("by heads: after the value kernel's launch (nd.value with ls.kda_send), with the index the send used",
          bool(sends) and arg is not None and arg == send_idx, f"mark({arg}), send idx {send_idx}")
# the other path: the statement before `y = w.o_proj(out)[0]` in run's own body
oi = None
for i, s in enumerate(run.body):
    if isinstance(s, ast.Assign) and calls(s.value, "w.o_proj"):
        oi = i
check("dsachain.run launches w.o_proj in its own body (the other path)", oi is not None)
if oi is not None:
    prev = run.body[oi - 1] if oi >= 1 else None
    arg = mark_if(prev) if prev is not None else None
    check("otherwise: `if hq.EARLY_DSA and ...: hq.mark(kdaheads.index(w))` right before w.o_proj",
          arg == "kdaheads.index(w)", src(prev)[:160] if prev is not None else "nothing before it")
    check("otherwise: the mark only for a module with a prefix (as dsa_fused)", prev is not None and
          "getattr(w, 'prefix', None)" in src(prev.test), src(prev.test) if prev is not None else "")
check("every hq.mark in dsachain.run sits behind hq.EARLY_DSA",
      all(any(c is m for p in ast.walk(run) if isinstance(p, ast.If) and "hq.EARLY_DSA" in src(p.test)
              for c in ast.walk(p)) for m in ast.walk(run) if isinstance(m, ast.Call) and src(m.func) == "hq.mark"))
check("dsachain imports hq", "hq" in [a.name for n in ast.parse(open(os.path.join(PKG, "dsachain.py")).read()).body
                                      if isinstance(n, ast.ImportFrom) and n.module is None for a in n.names])
# the references: kdaheads.forward marks between send and receive; dsa_fused marks before o_proj
fw = func("kdaheads.py", "forward")
order = [src(s)[:40] for s in ast.walk(fw) if isinstance(s, ast.Expr)]
kb = None
for b in [n for n in ast.walk(fw) if isinstance(n, ast.If)]:
    for i, s in enumerate(b.body):
        if isinstance(s, ast.Return) and calls(s, "receive") and i >= 2 and calls(b.body[i - 1], "hq.mark") \
                and calls(b.body[i - 2], "send"):
            kb = True
check("the reference: kdaheads.forward sends, marks, then receives", kb is True)
dsrc = open(os.path.join(PKG, "dsa_fused.py")).read()
check("the reference: dsa_fused marks before its o_proj", "hq.mark(kdaheads.index(self))" in dsrc and
      dsrc.index("hq.mark(kdaheads.index(self))") < dsrc.index("return self.o_proj(attn_out)[0]"))

# hq.py's switch, in a fresh interpreter each (the module reads it at import)
PROBE = r"""
import sys, types
sys.path.insert(0, sys.argv[1])
try:
    from k31_engine import hq
except RuntimeError as e:
    print("REFUSED", e); sys.exit(0)
print("EARLY", hq.EARLY, "EARLY_DSA", hq.EARLY_DSA)
class Ev:
    def __init__(self): self.on = None
    def record(self, s): self.on = s
hq.torch.cuda.Event = Ev
hq.torch.cuda.current_stream = lambda: "main"
hq.mark(5)
e = hq.marked(5)
print("MARK", (e is not None and e.on == "main") if hq.EARLY else e is None, "AGAIN", hq.marked(5) is None)
hq.mark(7)
print("OTHER", hq.marked(6) is None)
"""


def probe(**env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("K31_")}
    e.update(env)
    r = subprocess.run([sys.executable, "-c", PROBE, ENG], capture_output=True, text=True, env=e, timeout=300)
    return (r.stdout + r.stderr).strip()


o = probe(K31_HQ="1", K31_HQ_EARLY="1", K31_HQ_EARLY_DSA="1")
check("K31_HQ_EARLY_DSA=1 with K31_HQ_EARLY=1: on", "EARLY True EARLY_DSA True" in o, o[-200:])
check("hq.mark / hq.marked: the layer's mark on the forward's stream, taken once, by that layer only",
      "MARK True AGAIN True" in o and "OTHER True" in o, o[-200:])
o = probe(K31_HQ="1", K31_HQ_EARLY="1")
check("K31_HQ_EARLY_DSA unset: off (2.0's default until its window reads), K31_HQ_EARLY still on",
      "EARLY True EARLY_DSA False" in o, o[-200:])
o = probe(K31_HQ="1", K31_HQ_EARLY="1", K31_HQ_EARLY_DSA="0")
check("K31_HQ_EARLY_DSA=0: off (as 1.9.1), K31_HQ_EARLY still on", "EARLY True EARLY_DSA False" in o, o[-200:])
o = probe(K31_HQ="1", K31_HQ_EARLY="0")
check("without K31_HQ_EARLY: off whatever K31_HQ_EARLY_DSA says", "EARLY False EARLY_DSA False" in o, o[-200:])
o = probe(K31_HQ="1", K31_HQ_EARLY="1", K31_HQ_EARLY_DSA="2")
check("K31_HQ_EARLY_DSA=2: refused at import", "REFUSED K31_HQ_EARLY_DSA=2" in o, o[-200:])
print("HQ EARLY DSA CPU: " + ("ALL PASS" if not fails else f"FAIL ({len(fails)}: {fails})"))
sys.exit(1 if fails else 0)
