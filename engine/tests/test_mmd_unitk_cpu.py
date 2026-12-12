"""CPU check of MM-D's P1 table writer (unitk._mmd_write, docs/mmd-design.md 3.2) in Triton's interpreter. unitk's
own program cannot run there (its PDL calls, gdc_wait / gdc_launch_dependents, are GPU-only), so a probe kernel
loads a call's MegaMoE rows and weights as _unitk holds them (padded rows and t >= T as -1 / 0.0) and calls the
writer. For random calls (T 1-16, staged and resident rows, cut picks, padded rows, rows picked by several tokens)
the table equals k31_engine/mmdtab.build's, byte for byte over its defined fields (header, tok_slots, rm / slots / w
of the n entries), also over a table that holds a larger earlier call's bytes; the call counter goes up by one per
call. Staged-last (late_ns 16, docs/mmd-design.md 9): the same calls with the staging rows' entries last, and `late`
equal to the reference's. unitk.plan(mmd=...) on the GPU against the same reference is in tests/test_unitk_det_gpu.py's MM-D case (P4).
  python3 tests/test_mmd_unitk_cpu.py      (in the image, no GPU)"""
import os
import random
import sys

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from k31_engine import mmdtab, unitk  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


@triton.jit
def _probe(rows_ptr, w_ptr, i32, i16, i64, f32, T, num_host, late_ns, TB: tl.constexpr, K: tl.constexpr):
    t = tl.arange(0, TB)
    k = tl.arange(0, K)
    m2 = (t[:, None] < T) & (k[None, :] < K)
    rows = tl.load(rows_ptr + t[:, None] * K + k[None, :], mask=m2, other=-1)
    wv = tl.load(w_ptr + t[:, None] * K + k[None, :], mask=m2, other=0.0)
    unitk._mmd_write(i32, i16, i64, f32, rows, wv, T, num_host, late_ns, TB=TB, K=K, NB=1024)


def write(tbl, rows, w, num_host, late_ns=0):
    T = rows.shape[0]
    _probe[(1,)](rows, w, tbl[:mmdtab.TABLE_BYTES].view(torch.int32),
                 tbl[mmdtab.TOK_SLOTS_OFF:mmdtab.TOK_SLOTS_OFF + 32].view(torch.int16),
                 tbl[mmdtab.SLOTS_OFF:mmdtab.SLOTS_OFF + 8 * mmdtab.MAX_ENTRIES].view(torch.int64),
                 tbl[mmdtab.W_OFF:mmdtab.W_OFF + 4 * mmdtab.MAX_ENTRIES * mmdtab.MAX_TOKENS].view(torch.float32),
                 T, num_host, late_ns, TB=max(1, triton.next_power_of_2(T)), K=16)


def fields(tbl):
    """The table's defined bytes: header, tok_slots, fresh, late, and the n entries' rm, slots and w (go and ready
    are the stager's)."""
    t = tbl.cpu()
    n = int(t[0:4].view(torch.int32))
    return torch.cat([t[0:56], t[mmdtab.RM_OFF:mmdtab.RM_OFF + 4 * n], t[mmdtab.SLOTS_OFF:mmdtab.SLOTS_OFF + 8 * n],
                      t[mmdtab.W_OFF:mmdtab.W_OFF + 64 * n]])


rng = random.Random(11)
g = torch.Generator().manual_seed(11)
NUM_HOST, NROWS = 16, 316                                       # staging rows 0..15, resident rows 16..315
buf = torch.zeros(mmdtab.TABLE_BYTES + 128, dtype=torch.uint8)
tbl = buf[(-buf.data_ptr()) % 128:][:mmdtab.TABLE_BYTES]
bad, seq, bad_late, n_late = [], 0, [], 0
cases = [(16, 0.0, 300)] + [(T, cut, hot) for T in (1, 2, 5, 8, 16, 3, 7, 12) for cut, hot in ((0.2, 40), (0.0, 16))]
for i, (T, cut, hot) in enumerate(cases):
    pool = rng.sample(range(NROWS), hot)
    rows = torch.tensor([[(-1 if rng.random() < cut else r) for r in rng.sample(pool, 16)] for _ in range(T)],
                        dtype=torch.int32)
    w = torch.rand((T, 16), generator=g)
    if i % 5 == 4 and T > 2:                                    # a padded row as _unitk passes it: -1 / 0.0
        rows[T - 1] = -1
        w[T - 1] = 0.0
    if i % 7 == 6:
        rows[0] = -1                                            # a token with every pick cut
    write(tbl, rows, w, NUM_HOST)
    seq += 1
    a, b = fields(tbl), fields(mmdtab.build(rows, w, NUM_HOST, seq=seq))
    if a.numel() != b.numel() or not torch.equal(a, b):
        pa, pb = mmdtab.parse(tbl), mmdtab.parse(mmdtab.build(rows, w, NUM_HOST, seq=seq))
        bad.append((T, [k for k in ("n", "T", "D", "seq", "tok_slots", "rows", "masks", "slots") if pa[k] != pb[k]]))
    write(tbl, rows, w, NUM_HOST, late_ns=NUM_HOST)             # staged-last: the staging rows' entries last
    seq += 1
    ref = mmdtab.build(rows, w, NUM_HOST, seq=seq, late_ns=NUM_HOST)
    n_late += mmdtab.parse(ref)["late"]
    a, b = fields(tbl), fields(ref)
    if a.numel() != b.numel() or not torch.equal(a, b):
        pa, pb = mmdtab.parse(tbl), mmdtab.parse(ref)
        bad_late.append((T, [k for k in ("n", "T", "D", "seq", "late", "tok_slots", "rows", "masks", "slots")
                             if pa[k] != pb[k]]))
check(f"the writer's table = the reference, byte for byte ({len(cases)} calls, T 1-16, staged and resident rows, cut "
      f"picks, padded rows, a token with every pick cut; the first call is a full T 16, so later tables overwrite its "
      f"bytes)", not bad, f"({bad[:3]})")
check(f"staged-last: the writer's table = the reference's, byte for byte, late included ({len(cases)} calls, "
      f"{n_late} late entries in all)", not bad_late and n_late > 0, f"({bad_late[:3]})")
check("the call counter went up once per call", int(tbl[12:16].view(torch.int32)) == seq, f"({seq})")
print(f"MMD UNITK CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
