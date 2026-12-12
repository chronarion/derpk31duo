"""GPU check of the acceptance ledger (K31_ACC_LEDGER, ledger.py; round 7, item 5): vLLM's rejection_sample through
the ledger's wrappers on synthetic decode calls (2-4 requests, 4 drafts, temperatures 0.6 / 1.0 / 0 (greedy, skipped),
a -1 placeholder draft, standard and block verification). Checks: (1) sampled and num_sampled bit-equal to the
unwrapped call on the same inputs and seeds; (2) the ledger's log p / log q equal torch's log-softmax of the target row
and of the draft row / temperature at the drafted token (to 2e-5); (3) acc = (i < num_sampled - 1); (4) greedy requests
and placeholder drafts give no / NaN rows; (5) the flusher makes no CUDA call before the start-up is over
(ledger.serving(): nothing flushed while the cases run); (6) after it, CUDA-graph captures and replays in a loop while
the flusher works every 20 ms: every capture succeeds (FC2's npc died of a flush inside the start-up's capture), and
flushes happen between them; (7) the flusher writes every row to the file.
   python3 tests/test_ledger_gpu.py      (in the image, a GB300)"""
import os
import sys
import tempfile
import time
import types

D = tempfile.mkdtemp()
os.environ["K31_ACC_LEDGER"] = os.path.join(D, "ledger.f32")
os.environ["K31_ACC_LEDGER_S"] = "0.02"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs  # noqa: E402
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu  # noqa: E402

orig = rs.rejection_sample
from k31_engine import ledger  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


assert ledger.install(lambda m: print(m, flush=True))
wrapped = rs.rejection_sample
dev = "cuda"
V, NS = 32768, 4
g = torch.Generator(device=dev).manual_seed(5)


def case(temps, block, placeholder):
    R = len(temps)
    n = NS + 1
    num_logits = R * n
    tl_ = torch.randn(num_logits, V, device=dev, generator=g) * 3
    dv = torch.randn(R, NS, V, device=dev, generator=g) * 3
    cache = types.SimpleNamespace(values=dv, row_mapping=None)
    # draft tokens: mostly near the target's top tokens (so some are accepted), one -1 placeholder
    ds = torch.zeros(num_logits, dtype=torch.int64, device=dev)
    for r in range(R):
        for i in range(NS):
            row = r * n + i
            ds[row + 1] = int(torch.topk(tl_[row], 3).indices[i % 3])
    if placeholder:
        ds[2] = -1
    cu = torch.arange(0, num_logits + 1, n, dtype=torch.int32, device=dev)
    pos = torch.arange(num_logits, dtype=torch.int64, device=dev) + 100
    idx = torch.arange(R, dtype=torch.int32, device=dev)
    eidx = torch.repeat_interleave(idx, n)
    elp = torch.arange(n, dtype=torch.int32, device=dev).repeat(R)
    temp = torch.tensor(temps, dtype=torch.float32, device=dev)
    seed = torch.arange(R, dtype=torch.int64, device=dev) + 11
    args = (tl_, cache, ds, cu, pos, idx, eidx, elp, temp, seed, NS, None)
    kw = dict(use_block_verification=block)
    snap = [t.clone() for t in (tl_, dv, ds, cu, pos, idx, eidx, elp, temp, seed)]
    s0, n0 = orig(*args, **kw)
    torch.cuda.synchronize()
    mutated = [nm for nm, a, b in zip(("target_logits", "draft_logits", "draft_sampled", "cu", "pos", "idx", "eidx",
                                       "elp", "temp", "seed"), snap, (tl_, dv, ds, cu, pos, idx, eidx, elp, temp, seed))
               if not torch.equal(a, b)]
    live = (tl_, dv, ds, cu, pos, idx, eidx, elp, temp, seed)

    def restore():
        for a, b in zip(live, snap):
            a.copy_(b)
    restore()
    s0b, n0b = orig(*args, **kw)                      # control: vLLM's own call twice on the same inputs
    restore()
    h0 = int(ledger._S["head"].item()) if ledger._S["head"] is not None else 0
    s1, n1 = wrapped(*args, **kw)
    torch.cuda.synchronize()
    def valid(sv, nv):
        """the sampled tokens vLLM defines: row r's first num_sampled[r] (the rest of `sampled` is new_empty memory
        the kernels never write: FC1's 2 failing cases were the two with a -1 placeholder, verification stopping early)"""
        keep = torch.arange(sv.shape[1], device=sv.device)[None, :] < nv[:, None].to(torch.int64)
        return torch.where(keep, sv, torch.full_like(sv, -7))

    s0, s0b, s1 = valid(s0, n0), valid(s0b, n0b), valid(s1, n1)
    reproducible = torch.equal(s0, s0b) and torch.equal(n0, n0b)
    if mutated or not reproducible:
        print(f"    temps {temps} block {block}: vLLM's rejection_sample {'mutates ' + str(mutated) if mutated else ''}"
              f"{'; ' if mutated and not reproducible else ''}"
              f"{'is not reproducible on the same inputs (sampled differ in ' + str(int((s0 != s0b).sum())) + ')' if not reproducible else ''}",
              flush=True)
    same = (torch.equal(s1, s0) and torch.equal(n1, n0)) or (torch.equal(s1, s0b) and torch.equal(n1, n0b))
    check(f"temps {temps} block {block}: sampled / num_sampled bit-equal through the wrapper"
          f"{' (against either vLLM call)' if not reproducible else ''}",
          same, f"(vLLM twice: {'equal' if reproducible else 'DIFFERENT'}; inputs mutated: {mutated or 'none'})")
    h1 = int(ledger._S["head"].item())
    ring = ledger._S["ring"].view(-1, ledger.NC)
    rows = ring[h0:h1].cpu()
    want = sum(NS for t in temps if t > 0)
    check(f"temps {temps}: {want} rows (greedy requests skipped)", rows.shape[0] == want, f"(got {rows.shape[0]})")
    err, acc_ok, nan_ok = 0.0, True, True
    for row in rows:
        slot, i = int(row[1]), int(row[3])
        li = slot * n + i
        tok = int(ds[li + 1])
        if tok < 0:
            nan_ok &= bool(torch.isnan(row[4])) and bool(torch.isnan(row[5]))
            continue
        lp = torch.log_softmax(tl_[li].double(), -1)[tok].item()
        lq = torch.log_softmax((dv[slot, i].float() / temps[slot]).double(), -1)[tok].item()
        err = max(err, abs(lp - float(row[4])), abs(lq - float(row[5])))
        acc_ok &= (float(row[6]) > 0.5) == (i < int(n1[slot]) - 1)
    check(f"temps {temps} block {block}: log p / log q against torch (max err {err:.2e}), acc flags, placeholders",
          err < 2e-5 and acc_ok and nan_ok)
    return want


tot = 0
for temps, block, ph in (((1.0, 0.6), True, False), ((1.0, 0.6, 0.0), False, True), ((0.8, 1.0, 1.0, 0.7), True, True)):
    tot += case(list(temps), block, ph)
time.sleep(0.5)
pre = ledger.ledger_read(os.environ["K31_ACC_LEDGER"]).shape[0] if os.path.exists(os.environ["K31_ACC_LEDGER"]) else 0
check("before the start-up is over the flusher makes no CUDA call (nothing flushed, no flush counted)",
      ledger._G["flushes"] == 0 and pre == 0, f"(flushes {ledger._G['flushes']}, rows in the file {pre})")
ledger.serving()
xg = torch.randn(64, 256, device=dev, generator=g)
wg = torch.randn(256, 256, device=dev, generator=g)
s_cap = torch.cuda.Stream()                   # the capture stream, warmed outside any capture: cuBLAS makes its handle
s_cap.wait_stream(torch.cuda.current_stream())  # and workspace for a stream at its first call, which a capture forbids
with torch.cuda.stream(s_cap):                # (K2U's first run of this check captured an un-warmed matmul and failed
    for _ in range(3):                        # on its first capture with no flush involved)
        yg = torch.relu(xg @ wg) @ wg.t()
torch.cuda.current_stream().wait_stream(s_cap)
torch.cuda.synchronize()
n_cap, cap_err = 0, None
t_end = time.time() + 3.0
f0 = ledger._G["flushes"]
while time.time() < t_end:
    try:
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s_cap):
            yg = torch.relu(xg @ wg) @ wg.t()
        gr.replay()
        torch.cuda.synchronize()
        n_cap += 1
    except Exception as ex:                   # noqa: BLE001
        cap_err = ex
        break
check("CUDA-graph captures while the flusher runs every 20 ms: all succeed, flushes between them",
      cap_err is None and n_cap > 50 and ledger._G["flushes"] > f0 and ledger._G["open"] == 0,
      f"({n_cap} captures, error {cap_err!r}; flushes {ledger._G['flushes'] - f0}, periods skipped during a capture "
      f"{ledger._G['skipped']})")
time.sleep(0.5)
n_file = ledger.ledger_read(os.environ["K31_ACC_LEDGER"]).shape[0] if os.path.exists(os.environ["K31_ACC_LEDGER"]) else 0
check("the flusher wrote every row to the file", n_file == tot, f"({n_file} of {tot})")
print(f"LEDGER GPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
