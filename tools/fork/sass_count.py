"""Counts in a MegaMoE kernel's SASS (item 6, docs/mm-decode-trim.md), from nvdisasm's listing: instructions, local
memory traffic (LDL / STL: spills and dynamically indexed arrays), the tensor-memory loads' span (the epilogue's code:
LDTM) and the local memory traffic inside that span, and the MUFU count (the up epilogue's tanh / sigmoid: a body that
the compiler copied, for the warm pass's dry and real runs, would show twice as many). CPU only, no GPU.
  nvdisasm -c kernel.cubin | python3 -I tools/fork/sass_count.py NAME"""
import re
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "kernel"
ops = []
for line in sys.stdin:
    m = re.match(r'\s*/\*([0-9a-f]{4,})\*/\s*(@!?U?P\w+\s+)?([A-Z0-9_.]+)', line)
    if m:
        ops.append((int(m.group(1), 16), m.group(3)))
n = len(ops)
ldl = sum(1 for _, o in ops if o.startswith("LDL"))
stl = sum(1 for _, o in ops if o.startswith("STL"))
ldtm = [a for a, o in ops if o.startswith("LDTM")]
lo, hi = (min(ldtm), max(ldtm)) if ldtm else (0, -1)
epi = [(a, o) for a, o in ops if lo - 0x1000 <= a <= hi + 0x1000]
e_ldl = sum(1 for _, o in epi if o.startswith("LDL"))
e_stl = sum(1 for _, o in epi if o.startswith("STL"))
mufu = sum(1 for _, o in ops if o.startswith("MUFU"))
ldtm_n = len(ldtm)
print(f"SASS {name}: {n} instructions ({16 * n / 1024:.1f} KB); LDL {ldl} STL {stl}; epilogue span {lo:#x}-{hi:#x} "
      f"(+-4 KB: {len(epi)} instructions) LDL {e_ldl} STL {e_stl}; MUFU {mufu}, LDTM {ldtm_n}")
