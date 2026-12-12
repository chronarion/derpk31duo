"""Window G2's requests: what A sends B, built once on the CPU and replayed by the driver (duo/g2drv) while B's
service (duo/bsvc.py) answers; B computes its references from the same file.

Each request is one MoE layer's call for one request's verify block (T = 5 rows): a 64-byte header, the picks that
B's map holds (global expert ids, others -1) with their routing weights, h (the shared experts' input) and the latent
rows (MegaMoE's input), then the trailer B's kernel waits on (duok.cu has the layout). Activations are random (the
values do not change any time, and bit-equality is against B's own kernels on the same inputs); the picks are either
synthetic (exactly n distinct experts of B's map in the layer) or the engine's recorded picks (K31_V_ROUTE_REC dumps
of real decode steps) cut to B's map; dumps that also hold the step's h, latent rows and shared output (the rec
switch since 12-09) give those requests the engine's own activations, and engine_shared.bin its shared output.

Kinds (in send order): peer-n for n in 4, 10, 13, 20 (B's MegaMoE alone; G2.1), shared (the shared chain alone;
G2.2), serial-13 (gate_up, MegaMoE, SiTU + down in one row; G2.3), conc-13 (SiTU + down beside MegaMoE; G2.3), one
request per MoE layer each; then rec: N_REC calls of the recorded dumps (serial mode; G2.4's bit-equality and the
real expert counts).

  python3 -I g2req.py --wing WING.json --dumps D1.pt [D2.pt ...] --out DIR [--n-rec 2000] [--seed 7]
Writes DIR/reqs.bin (the requests, req_bytes each, seq fields zero), DIR/seq.bin (int32 pairs: request index, mode per
send) and DIR/plan.json (layout, requests with layer / mode / kind / B's distinct experts, the sequence)."""
import argparse
import json
import os

import numpy as np
import torch

H, X, K = 7168, 3584, 16
MAGIC = 0xd0a5e901
M_PEER, M_SHARED, M_CONC = 1, 2, 4


def layout(T: int) -> dict:
    """Offsets in a request (and in B's request slot) for T rows: duok.cu's layout."""
    ids_off = 64
    w_off = ids_off + T * K * 4
    h_off = -(-(w_off + T * K * 4) // 1024) * 1024
    x_off = h_off + T * H * 2
    tr_off = x_off + T * X * 2
    return {"T": T, "ids_off": ids_off, "w_off": w_off, "h_off": h_off, "x_off": x_off, "tr_off": tr_off,
            "req_bytes": tr_off + 16}


def build(wing: dict, dumps: list, n_rec: int, seed: int, T: int = 5, only=None):
    L = layout(T)
    rng = np.random.default_rng(seed)
    layers = sorted(int(k) for k in wing["layers"] if only is None or int(k) in only)
    bmap = {k: [int(e) for e in wing["layers"][str(k)]["b"]] for k in layers}
    reqs, meta = [], []

    engine = []                    # per request: the engine's own shared output (recorded dumps), else None

    def one(layer, mode, kind, ids, w, act=None):
        b = np.zeros(L["req_bytes"], dtype=np.uint8)
        hdr = np.zeros(16, dtype=np.uint32)
        hdr[0], hdr[1], hdr[2], hdr[3] = MAGIC, layer, T, mode
        hdr[6] = int((ids >= 0).sum())
        b[:64] = hdr.view(np.uint8)
        b[L["ids_off"]:L["ids_off"] + T * K * 4] = ids.astype(np.int32).view(np.uint8).reshape(-1)
        b[L["w_off"]:L["w_off"] + T * K * 4] = w.astype(np.float32).view(np.uint8).reshape(-1)
        if act is not None:        # a recorded step: the engine's own h and latent rows
            h, x = act[0], act[1]
        else:
            h = torch.from_numpy(rng.standard_normal((T, H), dtype=np.float32)).to(torch.bfloat16)
            x = torch.from_numpy(rng.standard_normal((T, X), dtype=np.float32)).to(torch.bfloat16)
        engine.append(None if act is None else act[2])
        b[L["h_off"]:L["x_off"]] = h.view(torch.uint8).numpy().reshape(-1)
        b[L["x_off"]:L["tr_off"]] = x.view(torch.uint8).numpy().reshape(-1)
        reqs.append(b)
        nb = int(np.unique(ids[ids >= 0]).size)
        meta.append({"layer": layer, "mode": mode, "kind": kind, "n_b": nb, "picks_b": int((ids >= 0).sum())})

    def synth(layer, nd):
        pool = rng.permutation(np.array(bmap[layer]))[:nd]
        valid = min(5, nd)
        ids = np.full((T, K), -1, dtype=np.int64)
        for t in range(T):
            for j in range(valid):
                ids[t, j] = pool[(t * valid + j) % nd]
        w = np.where(ids >= 0, rng.dirichlet(np.ones(K), size=T), 0.0)
        return ids, w

    for nd in (4, 10, 13, 20):
        for layer in layers:
            ids, w = synth(layer, nd)
            one(layer, M_PEER, f"peer-{nd}", ids, w)
    for layer in layers:
        one(layer, M_SHARED, "shared", np.full((T, K), -1), np.zeros((T, K)))
    for kind, mode in (("serial-13", M_PEER | M_SHARED), ("conc-13", M_PEER | M_SHARED | M_CONC)):
        for layer in layers:
            ids, w = synth(layer, 13)
            one(layer, mode, kind, ids, w)
    recs = []
    for p in dumps:
        d = torch.load(p, weights_only=False)
        for j, layer in enumerate(d["layers"]):
            ids = d["ids"][j][:T].numpy().astype(np.int64)
            w = d["w"][j][:T].float().numpy()
            if int(layer) not in bmap or (only is not None and int(layer) not in only):
                continue
            inb = np.isin(ids, np.array(bmap[int(layer)])) & (ids >= 0)
            act = (d["h"][j][:T], d["x"][j][:T], d["shared"][j][:T]) if "h" in d else None
            recs.append((int(layer), np.where(inb, ids, -1), np.where(inb, w, 0.0), act))
    recs.sort(key=lambda r: r[0])
    by_layer = {}
    for r in recs:
        by_layer.setdefault(r[0], []).append(r)
    order = []                     # layer order within each pass over the dumps, as a step sends them
    for k in range(max(len(v) for v in by_layer.values())):
        for layer in layers:
            if k < len(by_layer.get(layer, [])):
                order.append(by_layer[layer][k])
    for i in range(n_rec):
        layer, ids, w, act = order[i % len(order)]
        one(layer, M_PEER | M_SHARED, "rec", ids, w, act)
    seq = list(range(len(reqs)))
    return L, reqs, meta, seq, engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wing", required=True)
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-rec", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layers", default="", help="only these MoE layers (comma-separated; a smoke test's plan)")
    a = ap.parse_args()
    wing = json.load(open(a.wing))
    only = {int(v) for v in a.layers.split(",") if v} or None
    L, reqs, meta, seq, engine = build(wing, a.dumps, a.n_rec, a.seed, only=only)
    os.makedirs(a.out, exist_ok=True)
    n_eng = sum(e is not None for e in engine)
    if n_eng:                      # the engine's own shared output per request (zeros where there is none)
        es = np.zeros((len(reqs), L["T"], H), dtype=np.uint16)
        for i, e in enumerate(engine):
            if e is not None:
                es[i] = e.view(torch.int16).numpy().view(np.uint16)
                meta[i]["engine_shared"] = True
        es.tofile(os.path.join(a.out, "engine_shared.bin"))
    with open(os.path.join(a.out, "reqs.bin"), "wb") as f:
        for b in reqs:
            f.write(b.tobytes())
    pairs = np.array([[i, meta[i]["mode"]] for i in seq], dtype=np.int32)
    pairs.tofile(os.path.join(a.out, "seq.bin"))
    plan = {"layout": L, "n_req": len(reqs), "requests": meta, "seq": seq, "wing": os.path.abspath(a.wing),
            "dumps": [os.path.abspath(p) for p in a.dumps], "seed": a.seed,
            "modes": {"peer": M_PEER, "shared": M_SHARED, "conc": M_CONC}}
    json.dump(plan, open(os.path.join(a.out, "plan.json"), "w"))
    with open(os.path.join(a.out, "layout.txt"), "w") as f:          # for g2drv: T, request bytes, trailer offset
        f.write(f"{L['T']} {L['req_bytes']} {L['tr_off']}\n")
    kinds = {}
    for m in meta:
        kinds.setdefault(m["kind"], []).append(m["n_b"])
    print(f"{len(reqs)} requests of {L['req_bytes']:,} B (T = {L['T']}): " +
          ", ".join(f"{k} {len(v)} (B's experts {np.mean(v):.1f})" for k, v in kinds.items()) +
          (f"; {n_eng} with the engine's recorded activations and shared output" if n_eng else ""))


if __name__ == "__main__":
    main()
