"""K31_PROMPT_PROF_TIERS=2 (pprof.tiers with a layer, pprof.tiers_dump), CPU only: random picks of a few layers, their tier
masks; the step's per-layer record in DUMP_DIR/pt-tiers-ROLE.bin must hold, per layer, the counts and routing weights of
resident / bank / band / cut picks, and their sum the step's totals. TIERS=1 writes nothing; TIERS=0 is off.
Run in the engine image (from the repository root):
    docker run --rm --network none --cpuset-cpus 60 --user $(id -u):$(id -g) -e HOME=/tmp \\
        -v "$PWD/engine":/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 /engine/tests/test_pprof_tiers_cpu.py
Exit 0 and "PPROF TIERS CPU: PASS"."""
import os
import struct
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
from k31_engine import flags, pprof  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def records(path):
    raw = open(path, "rb").read() if os.path.exists(path) else b""
    out, off = [], 0
    while off + 24 <= len(raw):
        t, rows, n = struct.unpack_from("<dqq", raw, off)
        off += 24
        arr = np.frombuffer(raw[off:off + n * 9 * 8], dtype=np.float64).reshape(n, 9)
        off += n * 9 * 8
        out.append((rows, arr))
    return out


def main():
    d = tempfile.mkdtemp()
    os.environ["K31_LS_DUMP_DIR"] = d
    os.environ.pop("K31_LS", None)
    path = os.path.join(d, "pt-tiers-one.bin")
    g = torch.Generator().manual_seed(3)
    for mode, want in (("2", True), ("1", False), ("0", False)):
        flags._over["K31_PROMPT_PROF_TIERS"] = mode
        pprof._S.update({"on": True, "tier": None, "tier_l": [], "rows": 300})
        check(f"TIERS={mode}: tiers_on", pprof.tiers_on() == (mode != "0"))
        T, K = 300, 16
        exp = {}
        tot = torch.zeros(8, dtype=torch.float64)
        for layer in (1, 2, 5, 9):
            w = torch.rand((T, K), generator=g)
            r = torch.randint(0, 4, (T, K), generator=g)          # 0 resident, 1 bank, 2 band, 3 cut
            nat = torch.where(r == 0, 7, -1)
            place = torch.where(r == 1, 3, -1)
            is_band, cut = r == 2, r == 3
            if mode != "0":
                pprof.tiers(w, nat, place, is_band, cut, layer=layer)
            v = torch.tensor([float((r == i).sum()) for i in range(4)] + [float((w * (r == i)).sum()) for i in range(4)],
                             dtype=torch.float64)
            exp[layer] = v
            tot += v
        n0 = len(records(path))
        pprof.tiers_dump(300)
        recs = records(path)
        if want:
            ok = len(recs) == n0 + 1
            rows, arr = recs[-1] if recs else (0, np.zeros((0, 9)))
            ok = ok and rows == 300 and arr.shape == (4, 9) and [int(x) for x in arr[:, 0]] == [1, 2, 5, 9]
            ok = ok and all(np.allclose(arr[i, 1:], exp[L].numpy(), rtol=1e-5) for i, L in enumerate((1, 2, 5, 9)))
            ok = ok and np.allclose(arr[:, 1:].sum(0), tot.numpy(), rtol=1e-5)
            ok = ok and pprof._S["tier"] is not None and np.allclose(pprof._S["tier"].double().numpy(), tot.numpy(), rtol=1e-5)
            check("TIERS=2: one record a step, per layer counts and weights, their sum the step's totals", ok)
        else:
            check(f"TIERS={mode}: no record written", len(recs) == n0)
    flags._over.pop("K31_PROMPT_PROF_TIERS", None)
    print("PPROF TIERS CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)})"), flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
