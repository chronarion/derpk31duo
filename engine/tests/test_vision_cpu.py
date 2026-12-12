"""Images on (VISION=1) without a GPU: vLLM then passes every step's embeddings (inputs_embeds) instead of its token ids
(input_ids=None), and the engine's switches that read a step's rows from the ids must read them from the embeddings:
pgraphs.key, the breakable graphs' key (a prompt-size step keyed "prompt", any other by the mode, with ids or with
embeddings alike); prepside.refused names the embeddings (K31_PREP_SIDE stays serial with images on).
   python3 engine/tests/test_vision_cpu.py         -> "VISION CPU: ALL PASS"
"""
import os
import sys
import types

os.environ["K31_PROMPT_GRAPHS"] = "8192,4096"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from k31_engine import pgraphs as P  # noqa: E402
from k31_engine import prepside  # noqa: E402

BAD = []


def check(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text)
    if not ok:
        BAD.append(text)


for T in (8192, 4096, 40, 7):
    ids = torch.zeros(T, dtype=torch.int32)
    emb = torch.zeros(T, 16, dtype=torch.bfloat16)
    want = "prompt" if T in (8192, 4096) else "LOCK"
    a = P.key({"input_ids": ids, "inputs_embeds": None}, "LOCK")
    b = P.key({"input_ids": None, "inputs_embeds": emb}, "LOCK")
    check(a == b == want, f"{T} rows: the same key from the ids and from the embeddings ({a}, {b})")
check(P.key({"input_ids": None, "inputs_embeds": None}, "HOME") == "HOME", "neither: the mode")
runner = types.SimpleNamespace(speculator=object(), uses_inputs_embeds=True)
check("embeddings" in prepside.refused(runner), f"prepside with embeddings: refused ({prepside.refused(runner)!r})")
runner.uses_inputs_embeds = False
check(prepside.refused(runner) == "", "prepside with token ids: taken")
print("VISION CPU: ALL PASS" if not BAD else f"VISION CPU: FAIL {BAD}")
sys.exit(1 if BAD else 0)
