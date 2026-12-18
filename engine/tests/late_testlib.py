"""Helpers of the late tier's tests: unitk's row ids as torch computes them (both of its modes), random layer maps,
synthetic records (hi2-k1, and the same experts in either record format).

unitk_rows(ids, w, row_map, bank_map, strong, S, allrows, resmax) follows k31_engine/unitk.py: a pick's rank is its
place by weight within its token (ties: lower position); a candidate is a pick with no resident row, a bank record
and a rank < strong; the candidates' distinct experts by their largest weight (ties: lower expert id), the first 16,
hold staging slots 0..15. Row ids: a resident pick of rank < resmax -> its row; a candidate pick of a slotted expert ->
S + slot; with allrows (K31_STAGE_ALL) every non-resident pick of a slotted expert, at any rank and in any
row, -> S + slot; everything else -1."""
import torch

E, K, SLOTS = 896, 16, 16


def ranks(w):
    T, Kc = w.shape
    order = w.float().argsort(dim=1, descending=True, stable=True)
    r = torch.empty_like(order)
    r.scatter_(1, order, torch.arange(Kc, device=w.device).expand(T, Kc))
    return r


def unitk_rows(ids, w, row_map, bank_map, strong: int, S: int, allrows: bool, resmax: int = 16):
    """-> (row ids int32 [T, 16], the slotted experts {expert: slot})."""
    valid = (ids >= 0) & (ids < E)
    e = ids.long().clamp(0, E - 1)
    native, bank = row_map[e], bank_map[e]
    rk = ranks(w)
    cand = valid & (native < 0) & (bank >= 0) & (rk < strong)
    best = {}
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            if bool(cand[t, k]):
                x = int(e[t, k])
                best[x] = max(best.get(x, float("-inf")), float(w[t, k]))
    order = sorted(best, key=lambda x: (-best[x], x))[:SLOTS]
    slot = {x: i for i, x in enumerate(order)}
    out = torch.where(valid & (native >= 0) & (rk < resmax), native, torch.full_like(native, -1))
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            x = int(e[t, k])
            if x in slot and bool(valid[t, k]) and int(native[t, k]) < 0 and (allrows or bool(cand[t, k])):
                out[t, k] = S + slot[x]
    return out.to(torch.int32), slot


def rand_maps(g, nres: int, nbank: int, nband: int = 0, device="cpu"):
    """Disjoint resident rows (from row 128), bank records and band slots over 896 experts."""
    perm = torch.randperm(E, generator=g)
    row = torch.full((E,), -1, dtype=torch.int32)
    bank = torch.full((E,), -1, dtype=torch.int32)
    band = torch.full((E,), -1, dtype=torch.int32)
    row[perm[:nres]] = torch.arange(nres, dtype=torch.int32) + 128
    bank[perm[nres:nres + nbank]] = torch.arange(nbank, dtype=torch.int32)
    band[perm[nres + nbank:nres + nbank + nband]] = torch.arange(nband, dtype=torch.int32)
    return row.to(device), bank.to(device), band.to(device)


def synth_records(n: int, seed: int, rec_bytes: int = 9289728):
    """n hi2-k1 records of random codes with realistic scale bytes (117..121): uint8 [n, rec_bytes] on the CPU."""
    gen = torch.Generator().manual_seed(seed)
    r = torch.randint(0, 256, (n, rec_bytes), generator=gen, dtype=torch.uint8)
    o = 6144 * 896 + 3584 * 768
    r[:, o:] = torch.randint(117, 122, (n, rec_bytes - o), generator=gen, dtype=torch.uint8)
    return r


def synth_records_both(n: int, seed: int):
    """n synthetic experts as records of both formats: random codes; every scale row a level (117..119) and up to
    three values from it, plus a few bytes outside their row's window (exception entries, at most four per 128-row
    tile) in every second record. -> (hi2-k1 uint8 [n, 9,289,728], hi2-k2 uint8 [n, 8,527,872]) on the CPU."""
    from k31_engine import late, recfmt
    r = synth_records(n, seed)
    gen = torch.Generator().manual_seed(seed + 7919)
    o = 6144 * 896 + 3584 * 768
    for rows_, kq in ((6144, 28), (3584, 24)):
        lvl = torch.randint(117, 120, (n, 1, rows_, 1), generator=gen)
        v = (lvl + torch.randint(0, 3, (n, kq, rows_, 4), generator=gen)).to(torch.uint8)
        for e in range(1, n, 2):
            for tile in torch.randperm(rows_ // 128, generator=gen)[:6].tolist():
                for _ in range(int(torch.randint(1, 5, (1,), generator=gen))):
                    row = 128 * tile + int(torch.randint(0, 128, (1,), generator=gen))
                    v[e, int(torch.randint(0, kq, (1,), generator=gen)), row, int(torch.randint(0, 4, (1,), generator=gen))] = \
                        (0, 100, 135)[int(torch.randint(0, 3, (1,), generator=gen))]
        r[:, o:o + kq * rows_ * 4] = v.reshape(n, -1)
        o += kq * rows_ * 4
    k2, ok = recfmt.k1_to_k2(r, late._LAYOUT)
    assert bool(ok.all()), "synthetic records hi2-k2 cannot hold"
    return r, k2.contiguous()


def file_fmt(path: str) -> str:
    """The record format of a store file, from the layout.json beside it (hi2-k1 when there is none)."""
    import json
    import os
    lay = os.path.join(os.path.dirname(path), "layout.json")
    return json.load(open(lay)).get("format", "hi2-k1") if os.path.exists(lay) else "hi2-k1"
