"""Unit M5 for the lo2 shelf (design review 18C section 3.1, 18D section 4.1 item 2 and section 5 row 5; docs/prefill.md
"The lo2 shelf"), on one GB300: the bulk merge that writes a shelf expert's exact row where the expand writes its 2-bit
one, and the copy lane's pool carrying 17.8 MB an expert (its hi2-k2 record, 8.53 MB, and its lo2 record, 9.29 MB).

Sections:
  bits   stager2.merge_map (hi2-k2 records, their code bytes, + lo2 records -> rows) against stager2.merge record by
         record (K31_MERGE_FAST's kernel, as the duo serves) and against the native rows the records were made from,
         into int32 and 6-bit scale rows: 1, 7 and 128 records with scattered hi2 slots, lo2 slots and rows; 4,864, 152
         and 1 blocks; rows the map does not name untouched. Then a round of 128 rows as the shelf makes it: the expand
         for the records without lo2, the merge for those with it, every row as its own kernel and the reference make it
  merge  ms per 128 records, records in HBM as the lane leaves them, 6-bit rows as the duo runs (medians of interleaved
         repeats): the expand on 4,864 blocks (the lane's kernel today), the bulk merge on 4,864 blocks and at 1,216 /
         2,432 / 9,728, rounds of 128 with 43 and 86 merged and the rest expanded (two launches on one stream; and on two
         streams), 128 single merges of 152 blocks (the promotions' kernel) for reference; plain scale rows too
  pool   the lane's copies (two copy streams, pinned host memory -> HBM): GB/s for 128 records of 8.53 MB and for 128
         experts of 17.8 MB; then layers of a prompt piece's expert step as celane.rounds_pool runs it: units of 128
         records (278 a layer: 128, 128, 22), two or three scratch buffers, a unit's copies once its buffer's last reader
         is done, the next layer's first units copied behind this layer's last one, each unit's expands and merges on the
         lane's side stream, MegaMoE stand-ins on the main stream (1.2 / 0.7 / 0.3 ms), a dense stand-in of 8.0 or 6.0 ms
         (today's layer, and one shortened by the rows split); 0, 86 and 187 of the 278 records with their lo2 (none, the
         default budget of 0.8 GB a layer, every shelf expert): ms a layer, and the same with no copies at all (the floor)
Output: PASS / FAIL lines, "M5 ..." lines with the numbers, "M5 KILL RULE: ..." and "M5: ALL PASS" or "M5: FAILED (...)".
The script ends itself after WATCHDOG_S (900 s).
   python3 tests/test_shelf_m5_gpu.py            (the window wrapper win/m5.sh runs it in the image)"""
import os
import statistics
import sys
import threading
import time

os.environ.setdefault("K31_MERGE_FAST", "1")          # (the duo's promotions' merge: the reference record by record)
os.environ.setdefault("K31_PDL", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

WATCHDOG_S = int(os.environ.get("WATCHDOG_S", "900"))


def _timeout():
    print(f"M5: FAILED (watchdog after {WATCHDOG_S} s)", flush=True)
    os._exit(3)


_wd = threading.Timer(WATCHDOG_S, _timeout)
_wd.daemon = True
_wd.start()
T0 = time.time()

import k2_testlib as tl  # noqa: E402
from k2_testlib import LAYOUT_K1, LAYOUT_K2, recfmt  # noqa: E402
from k31_engine import sf6, stager, stager2  # noqa: E402

dev = torch.device("cuda")
torch.zeros(1, device=dev)
G = recfmt.geom(LAYOUT_K1)
R2 = LAYOUT_K2["record_bytes"]                         # a hi2-k2 record: 8,527,872 B
RL = recfmt.lo2_bytes(LAYOUT_K2)                       # a lo2 record (hi2-k1 layout): 9,289,728 B
XB = int(os.environ.get("XBLOCKS", "4864"))            # K31_PROMPT_CELANE_XBLOCKS
REPS = int(os.environ.get("REPS", "15"))
SECTIONS = (os.environ.get("SECTIONS") or "bits merge pool").split()
fails = []
KILL_MS = 1.3


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def say(msg):
    print(f"M5 {msg}", flush=True)


class Mod:
    """The four kernel tensors of `rows` experts as vLLM registers them, every byte = fill; six: 6-bit scale banks
    (tests/test_stager2.py's)."""

    def __init__(self, rows, six, fill=0):
        f4 = fill * 0x01010101
        f4 = f4 - (1 << 32) if f4 >= (1 << 31) else f4
        f1 = fill - 256 if fill >= 128 else fill
        self.fill = fill
        self.w13_weight = torch.full((rows, 6144, 1792), f1, dtype=torch.int8, device=dev)
        self.w2_weight = torch.full((rows, 3584, 1536), f1, dtype=torch.int8, device=dev)
        self.w13_weight_scale = torch.full((rows, 28, 6144), f4, dtype=torch.int32, device=dev).transpose(1, 2)
        self.w2_weight_scale = torch.full((rows, 24, 3584), f4, dtype=torch.int32, device=dev).transpose(1, 2)
        if six:
            self._k31_sf6 = (torch.full((rows, sf6.row_bytes(6144, 28)), fill, dtype=torch.uint8, device=dev),
                             torch.full((rows, sf6.row_bytes(3584, 24)), fill, dtype=torch.uint8, device=dev))

    def row(self, r):
        out = [stager._row_bytes(self.w13_weight, r), stager._row_bytes(self.w2_weight, r)]
        c = stager2.coded(self)
        out += [stager._row_bytes(self.w13_weight_scale, r), stager._row_bytes(self.w2_weight_scale, r)] if c is None \
            else [c[0][r], c[1][r]]
        return out

    def untouched(self, r):
        return all(int((x != self.fill).sum()) == 0 for x in self.row(r))


def lut_expand(rec):
    """the stager's code expansion: record bytes -> native bytes (nibble = (pair << 2) | 3)"""
    p = [(rec >> (2 * j)) & 3 for j in range(4)]
    n = [(q << 2) | 3 for q in p]
    return torch.stack((n[0] | (n[1] << 4), n[2] | (n[3] << 4)), dim=-1).reshape(-1)


def want_scales(sf_k1, six):
    a, b = sf_k1[:G["s13"]], sf_k1[G["s13"]:]
    if not six:
        return [a, b]
    t13 = a.clone().view(torch.int32).view(1, 28, 6144).permute(0, 2, 1)
    t2 = b.clone().view(torch.int32).view(1, 24, 3584).permute(0, 2, 1)
    return [sf6.encode(t13)[0], sf6.encode(t2)[0]]


def same_row(mod, r, want):
    return all(torch.equal(a, b) for a, b in zip(mod.row(r), want))


def ms_of(fn, reps=REPS):
    """median ms of fn over reps (CUDA events on the current stream)"""
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


# ------------------------------------------------------------------------------------------------------- records
NU = 4                                                 # distinct experts; slots repeat them
g = torch.Generator().manual_seed(1805)
nat, his_k1, los = [], [], []
codes = torch.randint(0, 256, (NU, 2 * G["codes"]), dtype=torch.uint8, generator=g)
scales = tl.synth_scales(NU, g, wide_rows=4)
for i in range(NU):
    row = {"w13": codes[i, :2 * G["c13"]], "w2": codes[i, 2 * G["c13"]:], "w13s": scales[i, :G["s13"]],
           "w2s": scales[i, G["s13"]:]}
    hi, lo = tl.records_k1(row)
    nat.append(row)
    his_k1.append(hi)
    los.append(lo)
hk2, okk2 = recfmt.k1_to_k2(torch.stack(his_k1), LAYOUT_K2)
assert bool(okk2.all()), "a synthetic record does not fit hi2-k2"
hk2 = hk2.to(dev).contiguous()
lo_d = torch.stack(los).to(dev).contiguous()
assert hk2.shape[1] == R2 and lo_d.shape[1] == RL, (hk2.shape, lo_d.shape)
nat_d = [{k: v.to(dev) for k, v in r.items()} for r in nat]
say(f"[{time.time() - T0:.0f} s] {NU} synthetic experts: hi2-k2 records of {R2} B, lo2 records of {RL} B; "
    f"merge blocks {XB}; MERGE_FAST {stager2.MERGE_FAST}")


def want_native(i, six):
    r = nat_d[i]
    return [r["w13"], r["w2"]] + want_scales(torch.cat((r["w13s"], r["w2s"])), six)


def want_expanded(i, six):
    k1 = his_k1[i].to(dev)
    return [lut_expand(k1[:G["c13"]]), lut_expand(k1[G["c13"]:G["codes"]])] + \
        want_scales(k1[G["codes"]:G["codes"] + G["s13"] + G["s2"]], six)


# ---------------------------------------------------------------------------------------------------------- bits
def scratch(n_slots, which):
    """n_slots records in a device scratch, slot s holding expert s % NU (hi2-k2 or lo2)"""
    src = hk2 if which == "hi" else lo_d
    out = torch.empty((n_slots, src.shape[1]), dtype=torch.uint8, device=dev)
    for s in range(n_slots):
        out[s].copy_(src[s % NU])
    return out


def bits():
    hs, ls = scratch(160, "hi"), scratch(150, "lo")
    for six in (False, True):
        tag = f"{'6-bit' if six else 'int32'} scale rows"
        for n, blocks in ((1, XB), (7, 152), (128, XB), (128, 1), (7, 1)):
            rows_n = 136 if n == 128 else 12
            gp = torch.Generator().manual_seed(n * 7 + blocks)
            his_ = torch.randperm(160, generator=gp)[:n].tolist()
            # lo2 slots chosen so that slot % NU names the same expert as the hi2 slot (the scratch repeats NU experts)
            los_ = [((h % NU) + NU * int(torch.randint(0, 150 // NU, (1,), generator=gp))) for h in his_]
            dst = torch.randperm(rows_n, generator=gp)[:n].tolist()
            m = Mod(rows_n, six, fill=0x5A)
            stager2.merge_map(hs.data_ptr(), R2, ls.data_ptr(), RL, his_, los_, dst, m, LAYOUT_K2, blocks)
            ref = Mod(rows_n, six, fill=0x5A)
            for h, l_, r in zip(his_, los_, dst):
                stager2.merge(hs[h].data_ptr(), ls[l_].data_ptr(), ref, r, LAYOUT_K2, blocks=152)
            torch.cuda.synchronize()
            good_ref = all(same_row(m, r, ref.row(r)) for r in range(rows_n))
            good_nat = all(same_row(m, r, want_native(h % NU, six)) for h, r in zip(his_, dst))
            good_un = all(m.untouched(r) for r in range(rows_n) if r not in dst)
            check(f"bits {tag}: {n} record(s), {blocks} blocks: merge_map = merge record by record, = the native rows, "
                  f"other rows untouched", good_ref and good_nat and good_un,
                  f"(merge {good_ref}, native {good_nat}, untouched {good_un})")
            del m, ref
        # a round of 128 rows: records without lo2 expanded (rows 0 .. 84), with lo2 merged (rows 85 .. 127)
        m = Mod(128, six, fill=0x33)
        ne = 85
        stager2.expand(hs.data_ptr(), R2, ne, m, 0, LAYOUT_K2, XB)
        stager2.merge_map(hs.data_ptr(), R2, ls.data_ptr(), RL, list(range(ne, 128)), list(range(ne, 128)),
                          list(range(ne, 128)), m, LAYOUT_K2, XB)
        torch.cuda.synchronize()
        good = all(same_row(m, r, want_expanded(r % NU, six)) for r in range(ne)) and \
            all(same_row(m, r, want_native(r % NU, six)) for r in range(ne, 128))
        check(f"bits {tag}: a round of 128 rows, 85 expanded and 43 merged: every row as its kernel's reference "
              f"makes it", good)
        del m
    del hs, ls
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------- merge
def merge_times():
    hs, ls = scratch(128, "hi"), scratch(128, "lo")
    out = {}
    for six in (True, False):
        m = Mod(128, six)
        ar = list(range(128))
        s2 = torch.cuda.Stream()
        cfg = {
            "expand 128": lambda: stager2.expand(hs.data_ptr(), R2, 128, m, 0, LAYOUT_K2, XB),
            "merge 128": lambda: stager2.merge_map(hs.data_ptr(), R2, ls.data_ptr(), RL, ar, ar, ar, m, LAYOUT_K2, XB),
        }
        if six:
            for b in (1216, 2432, 9728):
                cfg[f"merge 128 on {b} blocks"] = (lambda b=b: stager2.merge_map(hs.data_ptr(), R2, ls.data_ptr(), RL, ar,
                                                                                  ar, ar, m, LAYOUT_K2, b))
            for k in (43, 86):
                def mixed(k=k):
                    stager2.expand(hs.data_ptr(), R2, 128 - k, m, 0, LAYOUT_K2, XB)
                    stager2.merge_map(hs.data_ptr(), R2, ls.data_ptr(), RL, ar[128 - k:], ar[:k], ar[128 - k:], m,
                                      LAYOUT_K2, XB)

                def mixed2(k=k):
                    cur = torch.cuda.current_stream()
                    s2.wait_stream(cur)
                    stager2.expand(hs.data_ptr(), R2, 128 - k, m, 0, LAYOUT_K2, XB)
                    with torch.cuda.stream(s2):
                        stager2.merge_map(hs.data_ptr(), R2, ls.data_ptr(), RL, ar[128 - k:], ar[:k], ar[128 - k:], m,
                                          LAYOUT_K2, XB)
                    cur.wait_stream(s2)
                cfg[f"round: {128 - k} expanded + {k} merged, one stream"] = mixed
                cfg[f"round: {128 - k} expanded + {k} merged, two streams"] = mixed2

            def singles():
                for j in range(128):
                    stager2.merge(hs[j].data_ptr(), ls[j].data_ptr(), m, j, LAYOUT_K2, blocks=152)
            cfg["128 single merges (152 blocks each)"] = singles
        for fn in cfg.values():                       # warm (compiles, first touches)
            fn()
        torch.cuda.synchronize()
        res = {k: [] for k in cfg}
        for _rnd in range(4):                          # interleaved: the GPU's clock and memory are shared alike
            for k, fn in cfg.items():
                res[k].append(ms_of(fn, max(3, REPS // 3)))
        for k, v in res.items():
            out[(six, k)] = statistics.median(v)
        say(f"merge, {'6-bit' if six else 'int32'} scale rows (ms per call, median): " +
            "; ".join(f"{k} {statistics.median(v):.3f}" for k, v in res.items()))
        del m
    del hs, ls
    torch.cuda.empty_cache()
    e, mg = out[(True, "expand 128")], out[(True, "merge 128")]
    sf6_row = sf6.row_bytes(6144, 28) + sf6.row_bytes(3584, 24)          # a row's 6-bit scale bytes
    bytes_e = 128 * (R2 + 2 * G["codes"] + sf6_row)                      # read the record, write the row
    bytes_m = 128 * (G["codes"] + RL + 2 * G["codes"] + sf6_row)         # read hi2's codes and lo2, write the row
    say(f"merge per 128 records on {XB} blocks, 6-bit rows: {mg:.3f} ms against the expand's {e:.3f} (x{mg / e:.2f}); "
        f"HBM {bytes_m / mg / 1e6:.0f} GB/s against {bytes_e / e / 1e6:.0f} (bytes read + written: {bytes_m / 1e9:.2f} / "
        f"{bytes_e / 1e9:.2f} GB)")
    return mg, e


# ---------------------------------------------------------------------------------------------------------- pool
def pool(mg_ms):
    n_hi, units = 278, [128, 128, 22]
    hi_host = torch.empty((n_hi, R2), dtype=torch.uint8, pin_memory=True)
    lo_host = torch.empty((187, RL), dtype=torch.uint8, pin_memory=True)
    for s in range(n_hi):                              # (any bytes do; the experts' make the merges real work)
        hi_host[s].copy_(hk2[s % NU])
    for s in range(187):
        lo_host[s].copy_(lo_d[s % NU])
    say(f"[{time.time() - T0:.0f} s] pinned host banks: {n_hi} hi2-k2 records ({hi_host.numel() / 1e9:.2f} GB), 187 lo2 "
        f"records ({lo_host.numel() / 1e9:.2f} GB)")
    BUFS = 3
    hi_pool = torch.empty((BUFS, 128, R2), dtype=torch.uint8, device=dev)
    lo_pool = torch.empty((BUFS, 128, RL), dtype=torch.uint8, device=dev)
    m = Mod(128, True)
    main = torch.cuda.current_stream()
    xs, cps = torch.cuda.Stream(), [torch.cuda.Stream(), torch.cuda.Stream()]

    # -- the copy engines alone
    def copy_all(n, with_lo):
        for k, cs in enumerate(cps):
            a, b = k * n // 2, (k + 1) * n // 2
            cs.wait_stream(main)
            with torch.cuda.stream(cs):
                hi_pool[0, a:b].copy_(hi_host[a:b], non_blocking=True)
                if with_lo:
                    lo_pool[0, a:b].copy_(lo_host[a:b], non_blocking=True)
            main.wait_stream(cs)
    for with_lo in (False, True):
        copy_all(128, with_lo)
        t = ms_of(lambda: copy_all(128, with_lo), 5)
        nb = 128 * (R2 + (RL if with_lo else 0))
        say(f"pool: copies of 128 {'experts of 17.8 MB (hi2-k2 + lo2)' if with_lo else 'records of 8.53 MB (hi2-k2)'} "
            f"on two copy streams: {t:.2f} ms, {nb / t / 1e6:.0f} GB/s")

    # -- stand-ins: dense GEMMs on main, MegaMoE GEMMs a unit
    A = torch.randn(8192, 7168, device=dev, dtype=torch.bfloat16)
    W = torch.randn(7168, 7168, device=dev, dtype=torch.bfloat16) * 0.01
    X = torch.randn(8192, 3584, device=dev, dtype=torch.bfloat16)
    V = torch.randn(3584, 3584, device=dev, dtype=torch.bfloat16) * 0.01
    t_d = ms_of(lambda: A @ W, 5)
    t_m = ms_of(lambda: X @ V, 5)
    mm = [max(1, round(x / t_m)) for x in (1.2, 0.7, 0.3)]
    say(f"pool: stand-ins: dense GEMM {t_d:.3f} ms, MegaMoE GEMM {t_m:.3f} ms ({mm} a unit)")

    def layers(dense_ms, n_lo, bufs, n_layers, copies=True):
        """n_layers layers; -> median ms a layer (start to start) over the last n_layers - 2"""
        nd = max(1, round(dense_ms / t_d))
        lo_u = [round(n_lo * u / n_hi) for u in units]
        lo_u[0] += n_lo - sum(lo_u)
        reader = [None] * bufs                         # the event after the expand / merge that last read buffer b
        copied = {}                                    # unit -> the copy streams' events
        hi_off = [0, 128, 256]
        lo_off = [0, lo_u[0], lo_u[0] + lo_u[1]]

        def issue(u):                                  # unit u's copies into buffer u % bufs
            b = u % bufs
            evs = []
            for k, cs in enumerate(cps):
                if reader[b] is not None:
                    cs.wait_event(reader[b])
                nh, nl = units[u], lo_u[u]
                a, e = k * nh // 2, (k + 1) * nh // 2
                la, le = k * nl // 2, (k + 1) * nl // 2
                with torch.cuda.stream(cs):
                    if copies and e > a:
                        hi_pool[b, a:e].copy_(hi_host[hi_off[u] + a:hi_off[u] + e], non_blocking=True)
                    if copies and le > la:
                        lo_pool[b, la:le].copy_(lo_host[lo_off[u] + la:lo_off[u] + le], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(cs)
                evs.append(ev)
            copied[u] = evs
        starts = []
        for u in range(min(bufs, len(units))):         # the first layer's first units (as the previous layer's would)
            issue(u)
        for L in range(n_layers):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev0.record(main)
            starts.append(ev0)
            for _ in range(nd):
                A @ W                                  # (attention, norms, the exchange: the dense part)
            for u in range(len(units)):
                b = u % bufs
                xs.wait_stream(main)
                for ev in copied.pop(u):
                    xs.wait_event(ev)
                with torch.cuda.stream(xs):
                    ne = units[u] - lo_u[u]
                    if ne:
                        stager2.expand(hi_pool[b].data_ptr(), R2, ne, m, 0, LAYOUT_K2, XB)
                    if lo_u[u]:
                        ar = list(range(ne, units[u]))
                        stager2.merge_map(hi_pool[b].data_ptr(), R2, lo_pool[b].data_ptr(), RL, ar,
                                          list(range(lo_u[u])), ar, m, LAYOUT_K2, XB)
                    ev = torch.cuda.Event()
                    ev.record(xs)
                reader[b] = ev
                main.wait_event(ev)
                if u + bufs < len(units):
                    issue(u + bufs)                    # into the buffer this unit's expand has just read
                for _ in range(mm[u]):
                    X @ V                              # (MegaMoE)
            for u in range(min(bufs, len(units))):     # the next layer's first units, behind this layer's last one
                issue(u)
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(main)
        starts.append(ev)
        torch.cuda.synchronize()
        copied.clear()
        per = [starts[i].elapsed_time(starts[i + 1]) for i in range(len(starts) - 1)]
        return statistics.median(per[2:])

    res = {}
    cfgs = [("no copies", 0, 2, False), ("hi2 only, 2 buffers (today)", 0, 2, True), ("86 lo2, 2 buffers", 86, 2, True),
            ("86 lo2, 3 buffers", 86, 3, True), ("187 lo2, 3 buffers", 187, 3, True), ("hi2 only, 3 buffers", 0, 3, True),
            ("187 lo2, 2 buffers", 187, 2, True)]
    for dense_ms in (8.0, 6.0):
        for _rnd in range(2):
            for name, nl, bufs, cp in cfgs:
                layers(dense_ms, nl, bufs, 3, cp)      # (warm)
                res.setdefault((dense_ms, name), []).append(layers(dense_ms, nl, bufs, 8, cp))
        base = statistics.median(res[(dense_ms, "hi2 only, 2 buffers (today)")])
        floor = statistics.median(res[(dense_ms, "no copies")])
        say(f"pool: layers over a dense stand-in of {dense_ms} ms (ms a layer, median; then against no copies and "
            f"against today's): " + "; ".join(
                f"{name} {statistics.median(res[(dense_ms, name)]):.2f} ({statistics.median(res[(dense_ms, name)]) - floor:+.2f}"
                f"; {statistics.median(res[(dense_ms, name)]) - base:+.2f})" for name, *_ in cfgs))
    del hi_pool, lo_pool, hi_host, lo_host, m
    torch.cuda.empty_cache()
    return res


def main():
    try:
        if "bits" in SECTIONS:
            bits()
        mg = None
        if "merge" in SECTIONS:
            mg, e = merge_times()
            if mg > KILL_MS:
                say(f"KILL RULE: the bulk merge takes {mg:.3f} ms per 128 records (over {KILL_MS}): rows merged on the "
                    f"host instead (design review 18D, 4.1 item 2)")
            else:
                say(f"KILL RULE: passed: the bulk merge takes {mg:.3f} ms per 128 records (at most {KILL_MS}; prediction "
                    f"0.80-0.90; the expand {e:.3f})")
        if "pool" in SECTIONS:
            pool(mg)
    except Exception as ex:                             # noqa: BLE001
        import traceback
        traceback.print_exc()
        fails.append(f"{type(ex).__name__}: {str(ex)[:300]}")
    say(f"[{time.time() - T0:.0f} s] done")
    print(f"M5: {'ALL PASS' if not fails else 'FAILED (' + '; '.join(fails[:4]) + ')'}", flush=True)
    sys.stdout.flush()
    os._exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
