"""K31_EXACT_SRC=store on a GPU without the official checkpoint: StoreRows.write_rows (the start-up binding's path:
records read into registered host memory, merged into kernel-layout rows by stager.merge) against the plain-torch
merge of the same records (exactsrc.merged_codes, the lo2 record's exact scale bytes), and exactsrc.check_rows (the
start-up self-check) on the same rows: must agree bit for bit. Together with tests/check_exact_src_cpu.py (the
records' merge = the checkpoint's rows, run where the checkpoint is) this covers the chain on a station that has only
the store. GB300 alone; ~6 GB of reads; a minute.
   python3 -I test_exact_src_gpu.py HI2_DIR [--layers 1,30,46,92] [--per-layer 24]
Prints "EXACT SRC GPU: ALL EQUAL (...)" or "EXACT SRC GPU: DIFFERENT: ..." (exit 1)."""
import argparse
import json
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "store"))
from k31_engine import exactsrc, recfmt  # noqa: E402
from build_store import flat, kernel_rows  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("hi2")
a.add_argument("--layers", default="1,30,46,92")
a.add_argument("--per-layer", type=int, default=24)
a.add_argument("--seed", type=int, default=3)
args = a.parse_args()
dev = torch.device("cuda")
lay = json.load(open(os.path.join(args.hi2, "layout.json")))
nb = lay["native_bytes"]
c, sf = lay["codes_bytes"], nb["w13s"] + nb["w2s"]
R, RL = lay["record_bytes"], recfmt.lo2_bytes(lay)
rng = random.Random(args.seed)


class Mod:
    pass


rows = exactsrc.StoreRows(args.hi2, lay, batch=8)
total, bad = 0, []
for L in [int(x) for x in args.layers.split(",") if x]:
    experts = sorted(rng.sample(range(lay["experts"]), args.per_layer))
    t = kernel_rows(dev)(len(experts))
    m = Mod()
    m.w13_weight, m.w2_weight, m.w13_weight_scale, m.w2_weight_scale = t["w13"], t["w2"], t["w13s"], t["w2s"]
    rows.write_rows(L, experts, m, 0, dev)
    for r, e in enumerate(experts):
        rec = {}
        for ext, size in (("hi2", R), ("lo2", RL)):
            buf = bytearray(size)
            fd = os.open(os.path.join(args.hi2, f"L{L:02d}.{ext}"), os.O_RDONLY)
            try:
                os.preadv(fd, [memoryview(buf)], e * size)
            finally:
                os.close(fd)
            rec[ext] = torch.frombuffer(buf, dtype=torch.uint8)
        codes = exactsrc.merged_codes(rec["hi2"], rec["lo2"], lay)
        got = [flat(t[k][r:r + 1])[0].cpu() for k in ("w13", "w2", "w13s", "w2s")]
        ok = (torch.equal(got[0], codes[:nb["w13"]]) and torch.equal(got[1], codes[nb["w13"]:])
              and torch.equal(got[2], rec["lo2"][c:c + nb["w13s"]]) and torch.equal(got[3], rec["lo2"][c + nb["w13s"]:c + sf]))
        total += 1
        if not ok:
            bad.append((L, e))
    chk = exactsrc.check_rows(m, list(enumerate(experts)), L, args.hi2, lay)
    print(f"layer {L}: {len(experts)} rows merged on the GPU equal to the reference merge: "
          f"{len(experts) - sum(1 for x in bad if x[0] == L)}/{len(experts)}; the self-check finds {len(chk)} differing",
          flush=True)
    bad += [(L, e, w) for _, e, w in chk]
rows.close()
if bad:
    print(f"EXACT SRC GPU: DIFFERENT: {bad[:10]}")
    sys.exit(1)
print(f"EXACT SRC GPU: ALL EQUAL ({total} rows over layers {args.layers}, the start-up self-check agreeing)")
