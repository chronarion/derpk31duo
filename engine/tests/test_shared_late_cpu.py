"""CPU checks of round 8's design 2 for one station (the shared experts' down-projection out of the MoE tail), no GPU:
  1. K31_SHARED_LATE's per-layer decision (hook._late_ok): the late join only where the routed output transform adds
     its residual in the int8 up-projection's epilogue (K31_I8_ACC, a w8i up-projection, no bias), whose result is
     bf16(y + bf16(up)), what the late add y.add_(up) computes (tests/test_i8_rows.py checks that equality on the GPU,
     w8i.I8W.addto against y.add_(I8W(x))); not with K31_I8_ACC=0, K31_FUSE_UP=1 (a float32 add inside the fused
     kernel) or K31_LATE; once per layer.
  2. moe_shared_side takes the late order for a one-station call only with K31_SHARED_LATE and _late_ok (the duo's
     JOIN=late branch, unchanged otherwise), and so do joint_forward's two chunk paths: read from the hook's source.
  3. K31_W8_NOMARLIN (fp6.py): a layer whose prefix holds a listed pattern skips w8a16.maybe_marlin (the split-K
     kernel), the other W8A16 layers keep Marlin where it measured faster: read from fp6.py's source and run on a stub.
  python3 tests/test_shared_late_cpu.py      (in the image)"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


PROBE = r"""
import sys
sys.path.insert(0, %r)
from k31_engine import hook
class O: pass
def mk(i8=True, bias=None):
    m = O(); m.routed_output_transform = O(); m.routed_output_transform.up_proj = O()
    if i8:
        m.routed_output_transform.up_proj._k31_i8 = (object(), 7168)
    m.routed_output_transform.up_proj.bias = bias
    return m
m = mk()
a = hook._late_ok(m)
m.routed_output_transform.up_proj._k31_i8 = None          # cached per layer: the first answer stays
b = hook._late_ok(m)
print("RESULT", int(a), int(b), int(hook._late_ok(mk(False))), int(hook._late_ok(mk(True, 1))), int(hook.SHARED_LATE))
""" % ENGINE


def probe(env):
    e = dict(os.environ)
    e.update(env)
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, env=e, timeout=300)
    m = re.search(r"RESULT (\d) (\d) (\d) (\d) (\d)", r.stdout)
    return tuple(int(v) for v in m.groups()) if m else (r.stdout[-300:] + r.stderr[-600:])


got = probe({"K31_SHARED_LATE": "1"})
check("_late_ok: an int8 up-projection with its epilogue add (K31_I8_ACC default) -> late; decided once per layer; "
      "no int8 up-projection or a bias -> early", got == (1, 1, 0, 0, 1), f"({got})")
for env, name in (({"K31_I8_ACC": "0"}, "K31_I8_ACC=0"), ({"K31_FUSE_UP": "1"}, "K31_FUSE_UP=1"),
                  ({"K31_LATE": "1"}, "K31_LATE=1")):
    got = probe(dict(env, K31_SHARED_LATE="1"))
    check(f"_late_ok with {name}: the early join (the transform adds another way)", isinstance(got, tuple) and
          got[0] == 0, f"({got})")

# K31_LATE_MANY (12-17, the C4 item): a decode batch of 9-24 rows (many=True) keeps its late MoE end under K31_LATE (the
# tier sends nothing from such a batch); a one-call layer keeps the early join; K31_LATE_MANY=0: the old answer
MANY = r"""
import sys
sys.path.insert(0, %r)
from k31_engine import hook
class O: pass
def mk(i8=True):
    m = O(); m.routed_output_transform = O(); m.routed_output_transform.up_proj = O()
    m.routed_output_transform.up_proj._k31_i8 = (object(), 7168) if i8 else None
    m.routed_output_transform.up_proj.bias = None
    return m
m = mk()
print("RESULT", int(hook._late_ok(m, many=True)), int(hook._late_ok(m)), int(hook._late_ok(mk(False), many=True)))
""" % ENGINE


def probe_many(env):
    e = dict(os.environ)
    for k in ("K31_LATE", "K31_LATE_MANY", "K31_I8_ACC", "K31_FUSE_UP"):
        e.pop(k, None)
    e.update(env)
    r = subprocess.run([sys.executable, "-c", MANY], capture_output=True, text=True, env=e, timeout=300)
    m = re.search(r"RESULT (\d) (\d) (\d)", r.stdout)
    return tuple(int(v) for v in m.groups()) if m else (r.stdout[-300:] + r.stderr[-600:])


for env, want, name in (({}, (1, 1, 0), "no late tier: both late"),
                        ({"K31_LATE": "1"}, (1, 0, 0), "K31_LATE=1: batches of 9-24 rows late, one call early"),
                        ({"K31_LATE": "1", "K31_LATE_MANY": "0"}, (0, 0, 0), "K31_LATE=1 K31_LATE_MANY=0: both early "
                         "(windows LTG2 and LTB0)"),
                        ({"K31_LATE": "1", "K31_FUSE_UP": "1"}, (0, 0, 0), "K31_LATE=1 K31_FUSE_UP=1: both early")):
    got = probe_many(env)
    check(f"_late_ok(many) with {name}", got == want, f"({got}, want {want})")

src = open(os.path.join(ENGINE, "k31_engine", "hook.py")).read()
i = src.index("    def _many_up(self, ls, st, chunks, fronts, routed, h, main):")
mu = src[i:src.index("\n    def ", i + 10)]
i = src.index("    def joint_forward(self, st, hidden_states, level=None):")
jh = src[i:src.index("\n    def ", i + 10)]
ok = "not _late_ok(self, many=True)" in mu and re.search(r'_JT\["halves"\] = [^\n]*\n?[^\n]*_late_ok\(self, many=True\)',
                                                           jh) is not None
check("K31_LS_MANY_UP's and K31_LS_MANY_HALF's tests ask _late_ok(self, many=True); the three K31_SHARED_LATE sites "
      "ask _late_ok(self)",
      ok and len(re.findall(r"_late_ok\(self\)", src)) == 3)
i = src.index("    def moe_shared_side(self, hidden_states):")
body = src[i:src.index("\n    def ", i + 10)]
late = re.search(r'if box\["ev"\] is not None and \(\(box\.get\("duo"\) is not None and _DUO\.JOIN == "late"\) or\s*'
                 r'\(SHARED_LATE and box\.get\("duo"\) is None and _late_ok\(self\)\)\):\s*\n(.*?)return final', body, re.S)
ok = late is not None and "routed_output_transform(final, residual=None)" in late.group(1) and \
    "_duo_join(box, main)" in late.group(1) and 'box["out"].add_(final)' in late.group(1) and \
    late.group(1).index("residual=None") < late.group(1).index("_duo_join") < late.group(1).index(".add_(final)")
early = body[late.end():] if late else ""
ok &= "_duo_join(box, main)" in early and 'routed_output_transform(final, residual=box["out"])' in early
check("moe_shared_side: one-station calls take the late order (transform without residual, join, add) only with "
      "K31_SHARED_LATE and _late_ok; otherwise the join before the transform", ok)

i = src.index("    def joint_forward(self, st, hidden_states, level=None):")
jb = src[i:src.index("\n    def ", i + 10)]
# (the two late-order conditions; _late_ok also decides K31_LS_MANY_HALF's halves there, a third use)
ok = jb.count("SHARED_LATE and") == 2 and len(re.findall(r"SHARED_LATE and [^\n]*_late_ok\(self\)", jb)) == 2
for m in re.finditer(r"routed_output_transform\((routed\[ca:cb\]|final), residual=None\)", jb):
    rest = jb[m.end():m.end() + 300]
    ok &= rest.index("_duo_join(") < rest.index(".add_(up)")
ok &= len(re.findall(r"routed_output_transform\((routed\[ca:cb\]|final), residual=None\)", jb)) == 2
ok &= 'residual=f[3]["out"]' in jb and 'residual=box["out"]' in jb
check("joint_forward (decode batches of several requests): both chunk paths take the late order under the same "
      "condition, and keep the early join otherwise", ok)

fsrc = open(os.path.join(ENGINE, "k31_engine", "fp6.py")).read()
m = re.search(r'nomarlin = \[p for p in os\.environ\.get\("K31_W8_NOMARLIN", ""\)\.split\(","\) if p\]\n(\s+if not .*?)\n'
              r'\s+q, sc = w8a16\.maybe_marlin\(q, sc\)', fsrc, re.S)
ok = m is not None
if ok:
    cond = m.group(1).strip()[len("if "):].rstrip(":")
    res = {}
    for prefix, nm in (("model.layers.3.mlp.shared_experts.down_proj", "shared_experts.down_proj"),
                       ("model.layers.3.mlp.shared_experts.down_proj", ""),
                       ("model.layers.3.self_attn.g_proj", "shared_experts.down_proj"),
                       ("model.layers.3.mlp.routed_expert_up_proj", "")):
        os.environ["K31_W8_NOMARLIN"] = nm
        nomarlin = [p for p in os.environ.get("K31_W8_NOMARLIN", "").split(",") if p]
        res[(prefix.split(".")[-2] + "." + prefix.split(".")[-1], nm)] = eval(cond, {"os": os, "nomarlin": nomarlin,
                                                                               "prefix": prefix})
    os.environ.pop("K31_W8_NOMARLIN", None)
    want = {("shared_experts.down_proj", "shared_experts.down_proj"): False,
            ("shared_experts.down_proj", ""): True, ("self_attn.g_proj", "shared_experts.down_proj"): True,
            ("mlp.routed_expert_up_proj", ""): True}
    ok = res == want
check("K31_W8_NOMARLIN=shared_experts.down_proj: that layer skips Marlin, the other W8A16 layers do not", ok,
      f"({res if m else 'condition not found'})")
print(f"SHARED LATE CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
