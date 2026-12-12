"""k31_engine/duo.py's select_ref on CPU (the torch form of k_req_peer's selection, which test_wing_mode.py compares
with the kernel's pick list on the GPU): B's map's experts within the per-row rank caps (rank by weight in the row,
ties to the lower position, as unitk ranks) that this station does not hold (live row and band maps), against a
plain loop; with and without caps, with and without the maps.
   K31_RES_ROWS=16,16,12,8,8 python3 -I test_duo_sel_cpu.py          ("DUO SEL CPU: ALL PASS")"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import duo  # noqa: E402


class O:
    pass


g = torch.Generator().manual_seed(3)
pm = torch.full((896,), -1, dtype=torch.int32)
pm[torch.randperm(896, generator=g)[:300]] = 1
o = O()
o.pmap = {7: pm}
o.caps = {}
rm = torch.full((896,), -1, dtype=torch.int32)        # some of B's experts resident here now, some in the band
bm = torch.full((896,), -1, dtype=torch.int32)
mine = torch.nonzero(pm >= 0).flatten()
rm[mine[:40]] = 7
bm[mine[40:70]] = 3
ok = True
for caps, maps in ((duo.ROWCAPS, False), ([], False), (duo.ROWCAPS, True), ([], True)):
    for trial in range(100):
        T = 5
        ids = torch.stack([torch.randperm(896, generator=g)[:16] for _ in range(T)]).to(torch.int32)
        w = torch.rand((T, 16), generator=g)
        if trial % 3 == 0:
            w = (w * 4).round() / 4                      # ties
        sel = duo.select_ref(pm, ids, w, caps, rm if maps else None, bm if maps else None)
        for t in range(T):
            for k in range(16):
                rank = sum(1 for j in range(16) if w[t, j] > w[t, k] or (w[t, j] == w[t, k] and j < k))
                cap = caps[min(t, len(caps) - 1)] if caps else 16
                held = maps and (rm[ids[t, k]] >= 0 or bm[ids[t, k]] >= 0)
                want = int(ids[t, k]) if (pm[ids[t, k]] >= 0 and not held and rank < cap) else -1
                ok &= int(sel[t, k]) == want
    print(f"{'PASS' if ok else 'FAIL'}  per-row caps {caps or 'none'}, {'live maps' if maps else 'no maps'}: the "
          f"selection matches a plain loop", flush=True)
print("DUO SEL CPU: " + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
