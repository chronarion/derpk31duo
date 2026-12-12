"""CPU checks of K31_LS_VSPLIT (k31_engine/vsplit.py; docs/between-lockstep.md section 2), no GPU, Triton's
interpreter:
  1. messages: vsplit.ref_pack / ref_unpack (the byte layout vsx.cu's pack / unpack kernels write and read): station A's
     block columns land in B's arrays at the same columns, B's columns stay; the draft-token logits cross only where the
     sender owns the column; the sizes as payload_bytes says.
  2. path S on vLLM's own rejection sampler (rejection_sampler_utils.rejection_sample, the image's): two stations in two
     threads (TorchWire), each holding only its half of the target logits (the other half garbage: random values, NaN,
     inf), against one station's rejection_sample on the full logits: the sampled tokens (each request's valid prefix)
     and the counts bit for bit on both stations, over random batches: 1-4 requests of 1-5 rows, greedy / temperature 1
     / temperature 0.7 rows, draft logits or one-hot drafts, block verification on and off, -1 placeholder drafts,
     BF16 and FP32 target logits, FP32 and FP64 Gumbel maxima; vocabulary 32,768 and once 163,840.
  3. path G: both stations assemble [A's half | B's half] of their own half heads, identical on both.
  4. mode_for on stand-in runner / batch / sampler states: S only when nothing reads across a row; one row and more than
     the rows limit keep the full head; G for top-p, top-k, min-p, logprobs, grammar, steps without drafts, ...
  5. a lost message surfaces at the next step.
  6. CudaWire's launches per exchange, on a stand-in for vsx's module: a pack and an unpack, or with
     K31_LS_VSPLIT_FUSED=1 one vsx.exch with the two launches' arguments; the slots alternate; the spans' line.
  python3 tests/test_vsplit_cpu.py      (in the image, no GPU)                ("VSPLIT CPU: ALL PASS")"""
import os
import sys
import threading
import types

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import triton.language.extra.libdevice as tldevice  # noqa: E402

# vLLM turns Triton off without an active GPU driver (vllm/triton_utils/importing.py) and hands out placeholders; the
# kernel modules below take Triton (here its interpreter) from vllm.triton_utils when they are first imported
import vllm.triton_utils as _tu  # noqa: E402
_tu.triton, _tu.tl, _tu.tldevice, _tu.HAS_TRITON = triton, tl, tldevice, True

from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod  # noqa: E402
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu  # noqa: E402

assert not isinstance(rsu._compute_local_logits_stats_kernel, type(lambda: 0)), "vLLM's Triton placeholders"


# The interpreter has no libdevice; the one call (the resampling's log1p of the residual) as tl.log(1 + x) in both the
# one-station reference and the stations (the comparison is of the protocol, not of log1p's last bit)
@triton.jit
def _log1p(x):
    return tl.log(1.0 + x)


class _Libdevice:
    log1p = _log1p

    def __getattr__(self, name):
        return getattr(tldevice, name)


rsu.tldevice = _Libdevice()

from k31_engine import vsplit  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# Triton's interpreter is not thread-safe: every kernel launch of rejection_sample holds one lock (the exchanges, which
# wait for the other thread, run outside it). Installed before vsplit's hooks, so the hooks wrap the locked launches.
_LOCK = threading.Lock()


class _Locked:
    def __init__(self, inner):
        self.inner = inner

    def __getitem__(self, grid):
        launch = self.inner[grid]

        def run(*a, **kw):
            with _LOCK:
                return launch(*a, **kw)
        return run

    def __getattr__(self, name):
        return getattr(self.inner, name)


for _n in ("_compute_local_logits_stats_kernel", "_compute_cumulative_log_p_kernel",
           "_compute_local_residual_mass_kernel", "_rejection_kernel", "_resample_kernel", "_insert_resampled_kernel"):
    setattr(rsu, _n, _Locked(getattr(rsu, _n)))
vsplit.install()
check("install: the three kernels hooked (their leading arguments as the exchanges read them), rejection_sample wrapped",
      all(isinstance(getattr(rsu, n), vsplit._Hooked) for n in vsplit._ARGS) and
      rs_mod.rejection_sample is not vsplit._INSTALLED[0][2])

# 1. messages
g = torch.Generator().manual_seed(7)
ok = True
for es_dtype in (torch.int64, torch.float32, torch.float64):
    for rows in (1, 3, 9):
        A = (torch.randn(rows, 20, generator=g) * 100).to(es_dtype)
        B = (torch.randn(rows, 20, generator=g) * 100).to(es_dtype)
        B0 = B.clone()
        parts_a, parts_b = [(A, 0, 10, 10)], [(B, 10, 0, 10)]       # A owns columns 0-9, B 10-19
        buf = vsplit.ref_pack(parts_a, rows, None, 0, 10)
        ok &= buf.numel() == vsplit.payload_bytes(parts_a, rows, False) and buf.numel() % 16 == 0
        vsplit.ref_unpack(buf, parts_b, rows, None, 10, 20)
        ok &= torch.equal(B[:, :10], A[:, :10]) and torch.equal(B[:, 10:], B0[:, 10:])
check("messages: block columns cross to the same columns, the receiver's own columns stay; sizes", ok)
ok = True
for ldt in (torch.bfloat16, torch.float32):
    for ddt in (torch.int32, torch.int64):
        rows, V = 7, 64
        LA = torch.randn(rows, V, generator=g).to(ldt)
        LB = torch.randn(rows, V, generator=g).to(ldt)
        LB0 = LB.clone()
        draft = torch.tensor([5, 40, 3, -1, 63, 0, 33], dtype=ddt)  # row r reads column draft[r + 1]
        buf = vsplit.ref_pack([], rows, (LA, draft), 0, 32)          # A owns [0, 32)
        vsplit.ref_unpack(buf, [], rows, (LB, draft), 32, 64)        # B owns [32, 64)
        want = LB0.clone()
        for r in range(rows - 1):
            c = int(draft[r + 1])
            if 0 <= c < 32:
                want[r, c] = LA[r, c]
        ok &= torch.equal(LB.view(torch.uint8), want.view(torch.uint8))
check("messages: draft-token logits cross only where the sender owns the column (BF16 / FP32, int32 / int64 ids)", ok)


# 2. path S on the stock rejection sampler
class _LS:
    def __init__(self, me):
        self.me, self.serving, self.seq = me, True, None


def batch(V, R, S, rng, fp32, n_rows=None):
    """A random verify batch: R requests with 1..S+1 rows each (the last row of a request is its bonus row)."""
    n = [int(x) for x in (n_rows or rng.integers(1, S + 2, size=R))]
    N = sum(n)
    cu = torch.tensor(np.concatenate([[0], np.cumsum(n)]), dtype=torch.int32)
    max_reqs = R + 3
    idx_mapping = torch.tensor(rng.permutation(max_reqs)[:R], dtype=torch.int32)
    eim = torch.cat([torch.full((k,), int(idx_mapping[i]), dtype=torch.int32) for i, k in enumerate(n)])
    elp = torch.cat([torch.arange(k, dtype=torch.int32) for k in n])
    logits = torch.randn(N, V, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30)))) * 4
    logits = logits.to(torch.float32 if fp32 else torch.bfloat16)
    draft = torch.tensor(rng.integers(0, V, size=N), dtype=torch.int32)
    # drafts often the target's argmax (acceptances), sometimes -1 placeholders
    am = logits.float().argmax(1)
    for r in range(N - 1):
        if elp[r + 1] > 0 and rng.random() < 0.5:
            draft[r + 1] = int(am[r])
        if elp[r + 1] > 0 and rng.random() < 0.08:
            draft[r + 1] = -1
    pos = torch.tensor(rng.integers(100, 5000, size=N), dtype=torch.int64)
    temp = torch.tensor(rng.choice([0.0, 1.0, 0.7], size=max_reqs), dtype=torch.float32)
    seed = torch.tensor(rng.integers(-(1 << 62), 1 << 62, size=max_reqs), dtype=torch.int64)
    return dict(n=n, N=N, cu=cu, idx_mapping=idx_mapping, eim=eim, elp=elp, logits=logits, draft=draft, pos=pos,
                temp=temp, seed=seed, max_reqs=max_reqs)


def run_rs(b, logits, dl, S, fp64, block):
    return rs_mod.rejection_sample(logits, dl, b["draft"], b["cu"], b["pos"], b["idx_mapping"], b["eim"], b["elp"],
                                   b["temp"], b["seed"], S, None, use_fp64=fp64, use_block_verification=block)


def valid(sampled, num):
    return [sampled[i, :int(num[i])].tolist() for i in range(sampled.shape[0])]


def garbage(t, cols, rng):
    x = torch.randn(t.shape[0], cols.stop - cols.start, generator=torch.Generator().manual_seed(int(rng.integers(99))))
    x = x * 50
    x[0, :3] = float("nan")
    if t.shape[0] > 1:
        x[1, :2] = float("inf")
    t[:, cols] = x.to(t.dtype)


def station(vs, logits, b, dl, S, fp64, block, out):
    vsplit._TL.vs = vs
    vs.step, vs.s_calls = "S", 0
    try:
        out["res"] = run_rs(b, logits, dl, S, fp64, block)
    except Exception as ex:              # (reported by the main thread)
        import traceback
        out["err"] = traceback.format_exc()
        raise ex
    finally:
        vs.step = None
        vsplit._TL.vs = None


def two_stations(V, b, dl, S, fp64, block, rng):
    W = torch.zeros(V, 8, dtype=torch.bfloat16)                     # (only its shape: the head is not used here)
    wa, wb = vsplit.TorchWire.pair()
    va = vsplit.VSplit(_LS(0), weight=W, wire=wa, me=0)
    vb = vsplit.VSplit(_LS(1), weight=W, wire=wb, me=1)
    H2 = V // 2
    la, lb = b["logits"].clone(), b["logits"].clone()
    garbage(la, slice(H2, V), rng)
    garbage(lb, slice(0, H2), rng)
    oa, ob = {}, {}
    ta = threading.Thread(target=station, args=(va, la, b, dl, S, fp64, block, oa))
    tb = threading.Thread(target=station, args=(vb, lb, b, dl, S, fp64, block, ob))
    ta.start()
    tb.start()
    ta.join(900)
    tb.join(900)
    return oa, ob, wa, wb


rng = np.random.default_rng(31)
cases = []
for i in range(20):
    cases.append(dict(V=32768, R=int(rng.integers(1, 5)), S=4, fp32=bool(rng.random() < 0.4),
                      draft_logits=bool(rng.random() < 0.6), block=bool(rng.random() < 0.5),
                      fp64=bool(rng.random() < 0.3)))
cases.append(dict(V=32768, R=3, S=4, fp32=False, draft_logits=True, block=True, fp64=False, n_rows=[5, 5, 5]))
cases.append(dict(V=32768, R=2, S=4, fp32=False, draft_logits=False, block=False, fp64=False, n_rows=[1, 5]))
cases.append(dict(V=163840, R=2, S=4, fp32=False, draft_logits=True, block=True, fp64=False, n_rows=[5, 3]))
cases.append(dict(V=163840, R=1, S=4, fp32=True, draft_logits=False, block=False, fp64=True, n_rows=[5]))
n_ok, msgs = 0, []
for ci, c in enumerate(cases):
    b = batch(c["V"], c["R"], c["S"], rng, c["fp32"], c.get("n_rows"))
    dl = None
    if c["draft_logits"]:
        vals = (torch.randn(b["max_reqs"], c["S"], c["V"], generator=torch.Generator().manual_seed(ci)) * 4)
        dl = types.SimpleNamespace(values=vals.to(torch.bfloat16), row_mapping=None)
    ref_s, ref_n = run_rs(b, b["logits"], dl, c["S"], c["fp64"], c["block"])
    oa, ob, wa, wb = two_stations(c["V"], b, dl, c["S"], c["fp64"], c["block"], rng)
    if "res" not in oa or "res" not in ob:
        msgs.append(f"case {ci} {c}: a station failed: {oa.get('err', '')[-600:]} {ob.get('err', '')[-600:]}")
        continue
    ref = valid(ref_s, ref_n)
    ga, gb = valid(*oa["res"]), valid(*ob["res"])
    same = ga == ref and gb == ref and torch.equal(oa["res"][1], ref_n) and torch.equal(ob["res"][1], ref_n)
    want_msgs = 3 if (c["block"] and c["draft_logits"]) else 2
    sent = wa.sent == want_msgs and wb.sent == want_msgs
    if same and sent:
        n_ok += 1
    else:
        msgs.append(f"case {ci} {c} rows {b['n']} temps {b['temp'][b['idx_mapping'].long()].tolist()}: ref {ref} A {ga} "
                    f"B {gb}; messages {wa.sent}/{wb.sent} (want {want_msgs})")
check(f"path S: both stations' sampled tokens and counts = one station's on the full logits ({len(cases)} batches)",
      n_ok == len(cases), "; ".join(msgs[:4]))

# 3. path G
ok = True
for T in (2, 5, 13):
    V, K = 16384, 64
    W = torch.randn(V, K, generator=g).to(torch.bfloat16)
    h = torch.randn(T, K, generator=g).to(torch.bfloat16)
    wa, wb = vsplit.TorchWire.pair()
    va = vsplit.VSplit(_LS(0), weight=W, wire=wa, me=0)
    vb = vsplit.VSplit(_LS(1), weight=W, wire=wb, me=1)
    out = {}
    ts = [threading.Thread(target=lambda k, v: out.__setitem__(k, v.logits_G(h)), args=(k, v))
          for k, v in (("a", va), ("b", vb))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    want = torch.cat([torch.mm(h, W[:V // 2].t()), torch.mm(h, W[V // 2:].t())], dim=1)
    ok &= torch.equal(out["a"].view(torch.int16), out["b"].view(torch.int16))
    ok &= torch.equal(out["a"].view(torch.int16), want.view(torch.int16))
check("path G: both stations assemble the same [A's half | B's half] of the logits", ok)


# 4. mode_for
def stand_in(V=32768, T=5, R=1, top_p=1.0, top_k=None, min_p=0.0, needs=False, logprobs=-1, grammar=None, drafts=4,
             procs=3, thinking=False, rows=64, serving=True):
    idx = np.arange(R)
    st = types.SimpleNamespace(vocab_size=V, max_num_logprobs=lambda i: logprobs,
                               top_k=types.SimpleNamespace(np=np.full(8, top_k or V)),
                               top_p=types.SimpleNamespace(np=np.full(8, top_p, dtype=np.float32)),
                               min_p=types.SimpleNamespace(np=np.full(8, min_p, dtype=np.float32)))
    smp = types.SimpleNamespace(compute_nans=False, return_sampling_mask=False, trace_replay_state=None,
                                sampling_states=st, needs_logits_processing=np.full(8, needs),
                                logprob_token_ids_state=types.SimpleNamespace(max_num_token_ids=lambda i: 0),
                                logits_processors=[0] * procs,
                                thinking_budget_state=types.SimpleNamespace(enabled=thinking,
                                                                            use_thinking_budget=np.full(8, thinking)))
    rs = types.SimpleNamespace(fly_window_size=0, synthetic_conditional_rates=None, watermark_key=None,
                               enable_adaptive_verification=False, sampler=smp)
    runner = types.SimpleNamespace(batch_sharder=None, rejection_sampler=rs,
                                   speculator=types.SimpleNamespace(draft_logits=types.SimpleNamespace(
                                       values=torch.empty(1, 1, V))))
    ib = types.SimpleNamespace(logits_indices=torch.zeros(T), num_draft_tokens=drafts, idx_mapping_np=idx)
    W = torch.zeros(V, 8, dtype=torch.bfloat16)
    wa, _ = vsplit.TorchWire.pair()
    ls = _LS(0)
    ls.serving = serving
    vs = vsplit.VSplit(ls, weight=W, wire=wa, me=0, rows=rows)
    return vs.mode_for(runner, ib, grammar)


expect = [("plain temperature 1, top-p 1", {}, "S"),
          ("temperature 0.7 (elementwise processing)", dict(needs=True), "S"),
          ("top-p 0.95 (the served default)", dict(needs=True, top_p=0.95), "G"),
          ("top-k 20", dict(needs=True, top_k=20), "G"),
          ("min-p 0.05", dict(needs=True, min_p=0.05), "G"),
          ("logprobs", dict(logprobs=5), "G"),
          ("grammar", dict(grammar=object()), "G"),
          ("no drafts (the plain sampler)", dict(drafts=0), "G"),
          ("a custom logits processor", dict(needs=True, procs=4), "G"),
          ("thinking budget", dict(needs=True, thinking=True), "G"),
          ("one row", dict(T=1), None),
          ("more rows than the limit", dict(T=65), None),
          ("not serving yet", dict(serving=False), None)]
bad = []
for name, kw, want in expect:
    got = stand_in(**kw)
    if got != want:
        bad.append(f"{name}: {got} (want {want})")
vsplit.MODE = "gather"
if stand_in() != "G":
    bad.append("K31_LS_VSPLIT_MODE=gather: not G")
vsplit.MODE = "auto"
check("mode_for: S only when nothing reads across a row; G otherwise; the full head for one row, too many rows, "
      "start-up", not bad, "; ".join(bad))

# 5. a lost message surfaces: the next sample() raises with the wire's report, before it samples anything
class _BadWire(vsplit.TorchWire):
    def failure(self):
        return "1 timeouts (the last expected step 7 tag 240, found step 6 tag 240)"


class _Runner:
    calls = 0

    def sample(self, *a):
        _Runner.calls += 1
        return None


r = _Runner()
vs = vsplit.VSplit(_LS(0), weight=torch.zeros(32768, 8, dtype=torch.bfloat16), wire=_BadWire(), me=0)
vs.bind(r)
try:
    r.sample(None, None, None)
    raised = ""
except RuntimeError as ex:
    raised = str(ex)
check("a lost message: the next step's sample() raises with the wire's report and samples nothing",
      "never arrived" in raised and "found step 6" in raised and _Runner.calls == 0, raised[:160])

# 6. CudaWire's launches per exchange
class _Mod:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def launch(desc, *a):
            self.calls.append((name, desc.tolist(), a))
            return 0
        return launch


def wire(fused):
    vsplit.FUSED = fused
    w = vsplit.CudaWire.__new__(vsplit.CudaWire)
    buf = np.zeros(64, dtype=np.uint64)
    w.keep = buf
    w.lnk = types.SimpleNamespace(host_alloc=lambda n: (buf.ctypes.data, 0x7000),
                                  lk=types.SimpleNamespace(duo_proxy_failed=lambda p: 0))
    off, cap, region = vsplit.CudaWire.layout(8, 16384)
    st = np.zeros(16, dtype=np.int32)
    w.keep2 = st
    vsplit.CudaWire.__init__(w, w.lnk, _Mod(), 0x100000, 0x900000, 0x40, region, off, cap,
                             {t: 0x5000 + 64 * i for i, t in enumerate(vsplit.TAGS)}, (st.ctypes.data, 0x6000), 0x8000,
                             1, "cpu")
    return w, off, buf


vsplit._Dev, _dev0 = (lambda p, n: torch.zeros(1)), vsplit._Dev
A = torch.zeros(5, 4, dtype=torch.int64)
LG = torch.zeros(5, 32768, dtype=torch.bfloat16)
DR = torch.zeros(5, dtype=torch.int32)
parts = [(A, 0, 2, 2)]
wp, off, _ = wire(False)
wf, _, spans = wire(True)
for w in (wp, wf):
    vsplit.FUSED = w is wf
    for _ in range(3):
        w.s_exchange(vsplit.TAG_S1, parts, 5, (LG, DR), 0, 16384)
    w.s_exchange(vsplit.TAG_S2, parts, 5, None, 0, 16384)
n1 = vsplit.payload_bytes(parts, 5, True)
two = [c[0] for c in wp.mod.calls] == ["pack", "unpack"] * 4
one = [c[0] for c in wf.mod.calls] == ["exch"] * 4
same = True
for k in range(4):
    (_, dp, ap), (_, du, au), (_, df, af) = wp.mod.calls[2 * k], wp.mod.calls[2 * k + 1], wf.mod.calls[k]
    # pack: rows, logits.. hi (8) | slot, len, tag, seq, bell, src, dst, timeout, status; unpack: ... | land, len, tag,
    # seq, timeout, status; exch: ... | slot, land, len, tag, seq, bell, src, dst, timeout, status, spans
    same &= dp == du == df and ap[:8] == au[:8] == af[:8]
    same &= af[8:10] == (ap[8], au[8]) and af[10:18] == ap[9:17] and af[18] == 0x7000 + 32 * (1 if k < 3 else 3)
    same &= ap[9:11] == au[9:11] and au[8] - ap[8] == 0x900000 - 0x100000
slots = [c[2][8] - 0x100000 for c in wf.mod.calls[:3]]
alt = slots == [off[vsplit.TAG_S1][0], off[vsplit.TAG_S1][1], off[vsplit.TAG_S1][0]]
check("CudaWire: two launches per exchange, or one (K31_LS_VSPLIT_FUSED=1) with their arguments; the slots alternate",
      two and one and same and alt and wf.mod.calls[0][2][10] == n1, f"{two} {one} {same} {alt}")
spans[4:8] = (9000, 4000, 2000, 2)                           # tag S1: two exchanges
check("the log line gives the fused exchanges' spans", "S1 4.5 + 2.0 + 1.0 us" in wf.line() and "S2" not in wf.line() and
      "us" not in wp.line().split("proxy failures")[1], wf.line())
vsplit._Dev, vsplit.FUSED = _dev0, False

print("VSPLIT CPU: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
