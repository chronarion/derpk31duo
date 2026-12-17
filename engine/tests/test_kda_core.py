"""K31_KDA_CORE's kernel (csrc/kdacore.cu, docs/kda-core.md) on the GB300, at Kimi K3.1's shapes (96 heads x 128 x 128
FP32 states, BF16 activations, 4 drafts), against the four kernels it replaces as the engine runs them (w8a16's
f_b_proj, vLLM's causal_conv1d_update, kda_recoverssm_verify and gated norm). No model, no server.
   engine/tests/run_unit.sh kdacore test_kda_core.py [SECTIONS="same chain graph speed trace"]     (about 5 minutes;
       ~4 GB of HBM; engine/band/libkdacore.so and k31i8.so built). KDA_Q=8 SECTIONS="same chain graph": the 8-row blocks
Sections:
  same   one step on the same inputs: 5 rows; 3 of 5; 1; two requests (5 and 2 rows); a null request; heads 0-47 and
         48-95 (from in_proj's own column order and from a station's own rows): outputs, the rolled convolution state,
         the verify records (prediction 1)
  chain  CHAIN_STEPS closed-loop steps (64), each core on its own states, vLLM's commit after each with accepted counts
         at the measured rates: how far apart the states and outputs get (prediction 2)
  graph  captured in a CUDA graph and replayed with new inputs in the same buffers: bit for bit the eager run's
  speed  graphs of 24 calls of in_proj -> core -> o_proj over 6 layers' own weights: us per call without any core, with
         the four kernels, with vLLM's fused cores (KdaStream, KdaSplit; no RecoverSSM deferral), with this kernel at 96
         and 48 heads, with and without programmatic launch (prediction 3)
  trace  the same chains under the profiler: each kernel's start and end after in_proj's end
  bound  (KDA_Q above 5; K31_KDA_ROWS, kdarows.py, A') records of KDA_Q rows (8: the copy build's DRAFTS=7) and steps of
         5 rows or fewer: the 5-row variant against the KDA_Q-row one that took every step before, both against the four
         kernels, the two variants' bits apart, and their times: the core alone (24 calls over 6 layers) at the counts
         K31_DRAFTS_BY gives 1-8 conversations, 96 and 48 heads, and in_proj -> core -> o_proj at one conversation
         (prediction 4; KDA_Q=8 SECTIONS=bound, about 3 minutes)
Output: PASS / FAIL lines, "KDACORE ..." lines with the numbers, and "KDA CORE: ALL PASS" or "FAILED: ..."."""
import ctypes
import os
import statistics
import sys
import time
import types

for _k in ("K31_PDL", "K31_I8_PDL", "K31_MXFP4_PAD"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("K31_W8A16_CFG", "/engine/profiles/w8a16-bench.json")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops.recoverssm import (KDARecoverSSMCommitContext, KDARecoverSSMRecords,  # noqa: E402
                                                        kda_recoverssm_verify)
from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated  # noqa: E402

from k31_engine import kdacore, w8a16  # noqa: E402

dev = torch.device("cuda")
H, K, LB, EPS = 96, 128, -5.0, 1e-5
# KDA_Q: rows of a verify block, 1 + drafts (default 5; 8 = the copy drafts' 8-row step, the core's q=8 variant, which
# no window had run on a GPU before window CPR; the sections same, chain and graph take it)
Q = int(os.environ.get("KDA_Q", "5"))
DIM, N_IN, HID = H * K, 49376, 7168
PITCH = (N_IN + 127) // 128 * 128
SECTIONS = (os.environ.get("SECTIONS") or "same chain graph speed stamps wide heads trace").split()
STEPS = int(os.environ.get("CHAIN_STEPS", "64"))
ACC_P = [0.335, 0.233, 0.166, 0.086, 0.180]                 # P(accepted count = 1 .. 5) at 4 drafts
if Q > 5:                                                      # (longer blocks: 0.6 of that, the rest spread to 6 .. Q)
    ACC_P = [0.6 * v for v in ACC_P] + [0.4 / (Q - 5)] * (Q - 5)
fails = []
OLD_RULE = []                   # records that differ at all (the rule before 12-15: every key and gate bit-equal)
gen = torch.Generator(device=dev).manual_seed(2612)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def randn(*s):
    return torch.randn(*s, device=dev, generator=gen)


class Layer:
    """One KDA layer's parameters and a pool of state pages (stored as the server stores them, the page padded)."""

    def __init__(self, slots=4, reqs=4):
        L = 3 + Q - 1
        cst, sst = L * 3 * DIM + 4096, H * K * K + 4096
        self.conv = torch.as_strided(randn(slots * cst).to(torch.bfloat16), (slots, L, 3 * DIM), (cst, 3 * DIM, 1))
        self.state = torch.as_strided(0.1 * randn(slots * sst), (slots, H, K, K), (sst, K * K, K, 1))
        self.conv_w = 0.5 * randn(3 * DIM, 4)
        self.A_log = (torch.rand(H, device=dev, generator=gen) * 2 - 1)
        self.dt_bias = randn(DIM)
        self.fb_w = (1.5 / K ** 0.5 * randn(DIM, K)).to(torch.bfloat16)
        self.fb, self.fb_s = w8a16.quantize(self.fb_w)
        self.nw = (1 + 0.1 * randn(K)).to(torch.bfloat16)
        self.rec = KDARecoverSSMRecords.allocate(reqs, H, Q, K, torch.bfloat16, dev)
        self.rec.correction.zero_()
        self.rec.key_gate.zero_()
        self.core = None

    def twin(self):
        o = object.__new__(Layer)
        o.__dict__.update(self.__dict__)
        o.conv, o.state = (torch.as_strided(torch.zeros(t.shape[0] * t.stride(0), dtype=t.dtype, device=dev), t.shape,
                                            t.stride()) for t in (self.conv, self.state))
        o.conv.copy_(self.conv)
        o.state.copy_(self.state)
        o.rec = types.SimpleNamespace(correction=self.rec.correction.clone(), key_gate=self.rec.key_gate.clone())
        o.core = None
        return o

    def kda(self):
        if self.core is None:
            ops = dict(conv_state=self.conv, state=self.state, conv_weight=self.conv_w, A_log=self.A_log,
                       dt_bias=self.dt_bias, fb=self.fb, fb_s=self.fb_s, norm_weight=self.nw, records=self.rec,
                       lower=LB, eps=EPS, heads=H)
            why = kdacore.Core.check(**ops)
            assert why is None, why
            self.core = kdacore.Core(**ops)
        return self.core


def rows(T):
    """in_proj's output for T rows: q | k | v | output gate | f_a | beta, BF16, rows PITCH apart."""
    p = randn(T, PITCH)
    p[:, 4 * DIM + K:] *= 1.5
    return p.to(torch.bfloat16)


ONES = torch.ones(8, dtype=torch.int32, device=dev)


def stock(lay, p, qsl, slots):
    """The four kernels, as vLLM's KDA forward runs them for verify rows: [T, 12288] BF16."""
    T = p.shape[0]
    mixed, g2 = p[:, :3 * DIM], p[:, 3 * DIM:4 * DIM].unflatten(1, (H, K))
    g1 = w8a16.linear(p[:, 4 * DIM:4 * DIM + K], lay.fb, lay.fb_s).view(1, T, H, K)
    beta = p[:, 4 * DIM + K:4 * DIM + K + H].unsqueeze(0)
    n = slots.shape[0]
    out = torch.empty((1, T, H, K), dtype=torch.bfloat16, device=dev)
    mixed = causal_conv1d_update(mixed, lay.conv.transpose(-1, -2), lay.conv_w, None, activation="silu",
                                 conv_state_indices=slots, num_accepted_tokens=ONES[:n], query_start_loc=qsl,
                                 max_query_len=Q, validate_data=False, out=torch.empty_like(mixed))
    q, k, v = (x.reshape(1, T, H, K) if x.is_contiguous() else x.unflatten(1, (H, K)).unsqueeze(0)
               for x in mixed.split(DIM, dim=-1))
    kda_recoverssm_verify(q=q, k=k, v=v, raw_g=g1, raw_beta=beta, A_log=lay.A_log, dt_bias=lay.dt_bias,
                          lower_bound=LB, checkpoint_state=lay.state, records=lay.rec, query_start_loc=qsl,
                          state_indices=slots, spec_query_len=Q, out=out)
    out.copy_(rms_norm_gated(out, g2, lay.nw, None, "sigmoid", eps=EPS))
    return out.view(T, DIM)


def fused(lay, p, qsl, slots, h0=0, nh=H, cols=None, pdl=None):
    out = torch.empty((p.shape[0], nh * K), dtype=torch.bfloat16, device=dev)
    lay.kda().launch(p, qsl, slots, out, h0, nh, cols, pdl)
    return out


def steps16(a, b):
    def o(x):
        i = x.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return (o(a) - o(b)).abs()


def i32(v):
    return torch.tensor(v, dtype=torch.int32, device=dev)


def station_rows(p, h0, nh):
    """A station's own rows of in_proj: q | k | v | gate of its heads, f_a, its heads' beta (the by-heads order)."""
    d = nh * K
    idx = torch.cat([torch.arange(s * DIM + h0 * K, s * DIM + h0 * K + d, device=dev) for s in range(4)]
                    + [torch.arange(4 * DIM, 4 * DIM + K, device=dev),
                       torch.arange(4 * DIM + K + h0, 4 * DIM + K + h0 + nh, device=dev)])
    idx = torch.cat([idx, idx.new_zeros(-idx.numel() % 128)])
    return p[:, idx].contiguous(), (0, d, 2 * d, 3 * d, 4 * d, 4 * d + K)


def section_same():
    cases = [(f"{Q} rows", [Q], [1], Q, 0, H, False), (f"3 of {Q} rows", [3], [2], Q, 0, H, False),
             ("1 row", [1], [1], 1, 0, H, False), (f"two requests ({Q}, 2 rows)", [Q, 2], [3, 1], Q + 2, 0, H, False),
             ("a null request", [2, 3], [0, 1], 5, 0, H, False), ("heads 0-47", [Q], [1], Q, 0, 48, False),
             ("heads 48-95", [Q], [1], Q, 48, 48, False), ("a station's rows, heads 0-47", [Q], [2], Q, 0, 48, True),
             ("a station's rows, heads 48-95", [Q], [2], Q, 48, 48, True)]
    for name, rw, sl, T, h0, nh, st in cases:
        a = Layer()
        b = a.twin()
        p = rows(T)
        qsl = i32([0] + [sum(rw[:i + 1]) for i in range(len(rw))])
        slots = i32(sl)
        conv0 = b.conv.clone()
        ref = stock(a, p, qsl, slots)
        pp, cols = station_rows(p, h0, nh) if st else (p, None)
        out = fused(b, pp, qsl, slots, h0, nh, cols)
        torch.cuda.synchronize()
        live = sum(rw)
        ro, oo = ref[:live, h0 * K:(h0 + nh) * K], out[:live]
        if sl[0] == 0:
            ro = ro.clone()
            ro[:rw[0]] = 0                                    # (the norm of a null request's zeros)
        d = steps16(oo, ro)
        eq = float((d == 0).float().mean())
        rel = float((oo.float() - ro.float()).abs().max() / ro.float().abs().max())
        check(f"{name}: outputs", eq >= 0.99 and rel < 1e-2,
              f"{100 * eq:.3f}% bit-equal, the rest up to {int(d.max())} BF16 steps (max |diff| / max |value| {rel:.1e})")
        ch = torch.cat([torch.arange(s * DIM + h0 * K, s * DIM + (h0 + nh) * K, device=dev) for s in range(3)])
        rest = torch.ones(3 * DIM, dtype=torch.bool, device=dev)
        rest[ch] = False
        check(f"{name}: the rolled convolution state", torch.equal(a.conv[:, :, ch], b.conv[:, :, ch])
              and torch.equal(b.conv[:, :, rest], conv0[:, :, rest]), "bit-equal, the other heads' untouched")
        for i, r in enumerate(rw):
            if sl[i] == 0:
                continue
            ka, kb = a.rec.key_gate[i, h0:h0 + nh, :r], b.rec.key_gate[i, h0:h0 + nh, :r]
            ua, ub = a.rec.correction[i, h0:h0 + nh, :r], b.rec.correction[i, h0:h0 + nh, :r]
            er = float((ua - ub).abs().max() / ua.abs().max())
            # The keys and raw gates: at most 2 BF16 steps on at most 0.01% of the elements, the outputs' kind of rule.
            # The raw gate is f_b_proj's sum of 128 products rounded once to BF16, and the core sums them on the tensor cores
            # in another order than w8a16's GEMM (docs/kda-core.md: at the core's first unit 1-2 of 60,000 gates were one
            # BF16 step apart); a gate whose sum nearly cancels keeps the same absolute FP32 difference at a far smaller
            # value, which can be two steps (window CPR's unit at 8 rows, 12-15: one gate of 49,152 two steps apart, its
            # keys, corrections, convolution state and every other case bit-equal or within FP32 noise). A wrong row or
            # head would move whole rows of 128. The old rule (every key and gate bit-equal) is counted apart, below.
            dkg = steps16(ka, kb)
            nd, mx = int((dkg != 0).sum()), int(dkg.max())
            if nd:
                OLD_RULE.append(f"{name}, request {i}: {nd} of {dkg.numel()} keys and gates, up to {mx} BF16 steps")
            check(f"{name}: request {i}'s records", mx <= 2 and nd <= 1e-4 * dkg.numel() and er < 1e-4,
                  f"keys and gates {100 * float((dkg == 0).float().mean()):.3f}% bit-equal ({nd} differ, up to {mx} BF16 "
                  f"steps), corrections max rel {er:.1e}")
            dk, dg = steps16(ka[..., :K], kb[..., :K]), steps16(ka[..., K:], kb[..., K:])
            if int(dk.max()) or int(dg.max()):
                w = ((dk if int(dk.max()) else dg) != 0).nonzero()[:3].tolist()
                print(f"    keys {int((dk != 0).sum())} differ (max {int(dk.max())} steps), gates {int((dg != 0).sum())} "
                      f"(max {int(dg.max())}) of {dk.numel()}; e.g. {w}", flush=True)


def ctx_of(lay):
    ns = types.SimpleNamespace(kv_cache=(lay.conv, lay.state), recoverssm_records=lay.rec, A_log=lay.A_log,
                               dt_bias=lay.dt_bias, local_num_heads=H, head_dim=K, gate_lower_bound=LB)
    return KDARecoverSSMCommitContext.create([ns], spec_query_len=Q, max_num_reqs=4, backend="triton")


def section_chain():
    a = Layer()
    a.state.zero_()
    a.conv.zero_()
    b = a.twin()
    ca, cb = ctx_of(a), ctx_of(b)
    qsl, slots = i32([0, Q]), i32([1])
    cdf = torch.tensor(ACC_P).cumsum(0)
    cg = torch.Generator().manual_seed(7)
    worst, eqs, big = 0.0, [], 0
    for i in range(STEPS):
        p = rows(Q)
        oa, ob = stock(a, p, qsl, slots), fused(b, p, qsl, slots)
        d = steps16(oa, ob)
        eqs.append(float((d == 0).float().mean()))
        big = max(big, int(d.max()))
        c = 1 + int((torch.rand(1, generator=cg) * cdf[-1] > cdf).sum())
        for x in (ca, cb):
            x.commit(i32([c]), slots, qsl)
        sa, sb = a.state[1].double(), b.state[1].double()
        worst = max(worst, float((sa - sb).norm() / sa.norm().clamp_min(1e-30)))
    rel = float((a.state[1].double() - b.state[1].double()).abs().max() / a.state[1].double().abs().max())
    check(f"{STEPS} closed-loop steps: the states", worst < 1e-5,
          f"apart by at most {worst:.1e} (relative norm; max element {rel:.1e} at the end); outputs "
          f"{100 * statistics.mean(eqs):.3f}% bit-equal on average (least {100 * min(eqs):.3f}%), up to {big} BF16 steps; "
          f"convolution states equal {torch.equal(a.conv[1], b.conv[1])}")


def section_graph():
    a = Layer()
    b = a.twin()
    qsl, slots = i32([0, Q]), i32([1])
    p = rows(Q)
    buf = p.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fused(b, buf, qsl, slots)
    ok = True
    for i in range(5):
        p = rows(Q)
        n = Q if i % 2 == 0 else 3                            # (a graph of Q rows replays 1-Q)
        qsl[1] = n
        b.conv.copy_(a.conv)
        buf.copy_(p)
        g.replay()
        torch.cuda.synchronize()
        e = fused(a, p, qsl, slots)
        torch.cuda.synchronize()
        ok &= torch.equal(out[:n], e[:n]) and torch.equal(a.conv, b.conv) and \
            torch.equal(a.rec.correction[0, :, :n], b.rec.correction[0, :, :n]) and \
            torch.equal(a.rec.key_gate[0, :, :n], b.rec.key_gate[0, :, :n])
    qsl[1] = Q
    check(f"5 graph replays ({Q} and 3 rows) = the eager runs, bit for bit", ok)


def time_graph(body, calls, reps=30):
    body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / calls)
    return statistics.median(ts), g


_BIG = {}


def big_layers(n=6):
    if not _BIG:
        from k31_engine import mxfp4dg, w8i
        ls = []
        for _ in range(n):
            lay = Layer(slots=5, reqs=4)
            lay.q4, lay.sf4 = mxfp4dg.prepare((0.02 * randn(N_IN, HID)).to(torch.bfloat16))
            lay.o = w8i.I8W((0.02 * randn(HID, DIM)).to(torch.bfloat16))
            lay.y = torch.empty((Q, HID), dtype=torch.bfloat16, device=dev)
            torch.cuda.empty_cache()
            ls.append(lay)
        _BIG["l"] = ls
        _BIG["x"] = (0.5 * randn(Q, HID)).to(torch.bfloat16)
        _BIG["fix"] = (0.5 * randn(Q, DIM)).to(torch.bfloat16)
        _BIG["q"], _BIG["s"] = i32([0, Q]), i32([1])
        _BIG["x24"], _BIG["fix24"] = ((0.5 * randn(24, n)).to(torch.bfloat16) for n in (HID, DIM))
    return _BIG["l"]


def vllm_cores(lays):
    """vLLM's fused cores at 96 heads, one request of 5 rows, FP32 states with RecoverSSM records (not deferred)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import prepared as pr
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.kernel import KdaSplit
    res = {}
    stock_core = pr.core
    split = lambda specs, heads, mode, bias, device, tokens, record, fused=False: KdaSplit(   # noqa: E731
        heads, 1, mode, bias, (0, 0, 0), tokens, record)
    for name, pick in (("its own choice", stock_core), ("KdaSplit", split)):
        try:
            got = []

            def pick_and_tell(*a, _p=pick, **k):
                kern = _p(*a, **k)
                got.append(type(kern).__name__)
                return kern
            pr.core = pick_and_tell
            pr.executable.cache_clear()
            pks = []
            for lay in lays:
                att = types.SimpleNamespace(conv1d=types.SimpleNamespace(bias=None, weight=lay.conv_w.view(3 * DIM, 1, 4)),
                                            dt_bias=lay.dt_bias, A_log=lay.A_log,
                                            f_b_proj=types.SimpleNamespace(weight=lay.fb_w),
                                            o_norm=types.SimpleNamespace(weight=lay.nw, eps=EPS), gate_lower_bound=LB,
                                            recoverssm_records=lay.rec, recoverssm_backend="none")
                pk = pr.PreparedKda(att, {(1, Q): (PITCH, 0)}, False)
                pk.prepare_caches((lay.conv, lay.state))
                pks.append(pk)
            slots, acc = _BIG["s"].view(1, 1), ONES[:1]

            def run(i, p, _pks=pks):
                out = torch.empty((Q, DIM), dtype=torch.bfloat16, device=dev)
                full = p._base if p._base is not None and p._base.shape[1] == PITCH else p
                _pks[i].run(full, out, caches=(lays[i].conv, lays[i].state), slots=slots, accepted=acc, q=Q)
                return out
            t = time.time()
            run(0, rows(Q))
            torch.cuda.synchronize()
            res[f"vLLM {got[0] if got else name}"] = run
            print(f"KDACORE vLLM's core ({name}): {got[0] if got else '?'}, first launch {time.time() - t:.1f} s", flush=True)
        except Exception as e:                                # noqa: BLE001
            print(f"KDACORE vLLM's core ({name}): not run ({type(e).__name__}: {str(e)[:300]})", flush=True)
        finally:
            pr.core = stock_core
    return res


def w8i_i8w(n, k):
    from k31_engine import w8i
    return w8i.I8W((0.02 * randn(n, k)).to(torch.bfloat16))


def arms():
    lays = big_layers()
    q, s = _BIG["q"], _BIG["s"]
    a = {"no core": lambda i, p: _BIG["fix"],
         "four kernels": lambda i, p: stock(lays[i], p, q, s),
         "kda core": lambda i, p: fused(lays[i], p, q, s),
         "kda core, no programmatic launch": lambda i, p: fused(lays[i], p, q, s, pdl=False),
         "kda core, 48 heads": lambda i, p: fused(lays[i], p, q, s, 0, 48)}
    a.update(vllm_cores(lays))
    return a


def chain_body(core, calls=24, keep=None):
    from k31_engine import mxfp4dg
    lays = big_layers()

    def body():
        for c in range(calls):
            i = c % len(lays)
            lay = lays[i]
            p = mxfp4dg.linear(_BIG["x"], lay.q4, lay.sf4, N_IN)
            o = core(i, p)
            if o.shape[1] != DIM:
                o = _BIG["fix"]
            lay.o(o, lay.y)
    return body


_GR = {}


def section_speed():
    from k31_engine import mxfp4dg
    lays = big_layers()
    ar = arms()
    calls = 24
    res = {n: [] for n in ar}
    for _ in range(3):
        for n, core in ar.items():
            t, g = time_graph(chain_body(core, calls), calls)
            res[n].append(t)
            _GR[n] = g
    base = statistics.median(res["no core"])
    for n, t in res.items():
        m = statistics.median(t)
        print(f"KDACORE chain in_proj -> {n} -> o_proj: {m:.2f} us per call ({', '.join(f'{x:.2f}' for x in t)}); the core "
              f"{m - base:+.2f} us", flush=True)
    c4 = statistics.median(res["four kernels"]) - base
    c1 = statistics.median(res["kda core"]) - base
    check("the core saves 8 us or more per layer against the four kernels (prediction 3's gate)", c4 - c1 >= 8.0,
          f"four kernels {c4:.2f} us, kda core {c1:.2f} us, saved {c4 - c1:.2f}")
    for trig in (1, 0):                                        # o_proj may launch once the core has read its rows
        for lay in lays:
            lay.kda().a.trig = trig
        t, _ = time_graph(chain_body(ar["kda core"], calls), calls)
        print(f"KDACORE chain, kda core, trig {trig}: {t:.2f} us per call", flush=True)
    for early in (True, False):                                # in_proj may launch before the quantization's own wait
        mxfp4dg.EARLY = early
        for n in ("no core", "kda core"):
            t, _ = time_graph(chain_body(ar[n], calls), calls)
            print(f"KDACORE chain, {n}, quantization early {int(early)}: {t:.2f} us per call", flush=True)
    t, _ = time_graph(lambda: [mxfp4dg.linear(_BIG["x"], lays[i % 6].q4, lays[i % 6].sf4, N_IN) for i in range(24)], 24)
    print(f"KDACORE in_proj alone: {t:.2f} us", flush=True)
    for rowsn in (24832, 19456):                               # a station's half of in_proj (docs/kda-heads.md): 194 tiles
        h = [mxfp4dg.prepare((0.02 * randn(rowsn, HID)).to(torch.bfloat16)) for _ in range(6)]   # of 128; and 152 tiles
        t, _ = time_graph(lambda: [mxfp4dg.linear(_BIG["x"], *h[i % 6], rowsn) for i in range(24)], 24)
        print(f"KDACORE in_proj of {rowsn} rows: {t:.2f} us", flush=True)
        del h
    ho = [w8i_i8w(HID, DIM // 2) for _ in range(6)]            # o_proj on a station's half of its inputs
    xh = (0.5 * randn(Q, DIM // 2)).to(torch.bfloat16)
    t, _ = time_graph(lambda: [ho[i % 6](xh) for i in range(24)], 24)
    print(f"KDACORE o_proj on 6,144 inputs: {t:.2f} us", flush=True)
    t, _ = time_graph(lambda: [lays[i % 6].o(_BIG["fix"]) for i in range(24)], 24)
    print(f"KDACORE o_proj alone: {t:.2f} us", flush=True)
    ps = [rows(Q) for _ in range(6)]
    for n in ("four kernels", "kda core", "kda core, 48 heads"):
        t, _ = time_graph(lambda c=ar[n]: [c(i % 6, ps[i % 6]) for i in range(24)], 24)
        print(f"KDACORE {n} alone, back to back: {t:.2f} us", flush=True)


def section_trace():
    from torch.profiler import ProfilerActivity, profile
    ar = None
    for n in ("four kernels", "kda core", "no core", "by heads"):
        g = _GR.get(n)
        if g is None and n == "by heads":
            continue
        if g is None:
            ar = ar or arms()
            _, g = time_graph(chain_body(ar[n], 24), 24, reps=3)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
        ev = []
        for e in prof.profiler.kineto_results.events():
            if str(e.device_type()).endswith("CUDA") and e.duration_ns() > 0:
                ev.append((e.start_ns() / 1000.0, e.duration_ns() / 1000.0, e.name()))
        ev.sort()
        ins = [i for i, x in enumerate(ev) if "fp8_fp4_gemm" in x[2]]
        agg, order = {}, []
        for a, b in zip(ins[:-1], ins[1:]):
            end = ev[a][0] + ev[a][1]
            for x in ev[a:b]:
                key = x[2].replace("void ", "").replace("(anonymous namespace)::", "")[:52]
                if key not in agg:
                    agg[key] = []
                    order.append(key)
                agg[key].append((x[0] - end, x[0] + x[1] - end))
        print(f"KDACORE trace, {n} (us after in_proj's end, medians over {len(ins) - 1} calls):", flush=True)
        for key in order:
            s = statistics.median(v[0] for v in agg[key])
            f = statistics.median(v[1] for v in agg[key])
            print(f"    {s:8.2f} -> {f:8.2f}  {key} (x{len(agg[key]) / max(1, len(ins) - 1):.1f})", flush=True)


def section_stamps():
    """Where a block's time goes: the core behind in_proj and before o_proj, its own stamps (block 0-95, the middle
    call of a chain), us after the block's start."""
    from k31_engine import mxfp4dg
    lays = big_layers()
    q, s = _BIG["q"], _BIG["s"]
    for nm, behind, nh in (("behind in_proj", True, H), ("behind a station's in_proj", True, 48), ("alone", False, H)):
        if nh != H and not mxfp4dg.HEADS:
            continue
        st = torch.zeros((6, nh, 8), dtype=torch.int64, device=dev)
        for i, lay in enumerate(lays):
            lay.kda().a.stamps = st[i].data_ptr()

        def body():
            for c in range(6):
                p = mxfp4dg.linear(_BIG["x"], lays[c].q4, lays[c].sf4, N_IN, heads=None if nh == H else 0) if behind \
                    else _BIG["p"]
                o = fused(lays[c], p, q, s, 0, nh)
                if behind:
                    lays[c].o(o if nh == H else _BIG["fix"], lays[c].y)
        _BIG.setdefault("p", rows(Q))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        x = (st[1:5] - int(st[st > 0].min())).double()             # (ns since 1970: past a double's 53 bits)
        first = x[:, :, 0].amin(1, keepdim=True)
        names = ("start", "past the launch wait", "rows read", "convolved", "vectors ready", "dots done", "solved", "normed")
        if "fine" in kdacore.LIB:                              # (a KDACORE_FINE build)
            names = ("start", "past the launch wait", "rows read", "q and k convolved", "their states stored",
                     "the norms' sums done", "past the barrier", "(thread 128) f_b_proj, v, gates done")
        print(f"KDACORE stamps, {nm} (us after the first block's start; median / last block):", flush=True)
        for j, n in enumerate(names):
            v = (x[:, :, j] - first) / 1000.0
            print(f"    {n:22s} {float(v.median()):6.2f} / {float(v.amax(1).median()):6.2f}", flush=True)
        for lay in lays:
            lay.kda().a.stamps = None


def section_wide():
    """o_proj (7,168 x 12,288 int8) on one block per SM (csrc/i8rows.cu) against w8i's GEMV: values, time alone and
    behind the core."""
    from k31_engine import i8rows, mxfp4dg
    lays = big_layers()
    wd = [i8rows.Wide(lay.o.q, lay.o.s, HID, DIM) for lay in lays]
    h = DIM // 2
    for T in (5, 1, 6):
        x = (0.5 * randn(T, DIM)).to(torch.bfloat16)
        a = lays[0].o(x)
        b, c = torch.empty_like(a), torch.empty_like(a)
        st = torch.cuda.current_stream().cuda_stream
        rc = wd[0].raw(x[:, :h], x[:, h:], b, first=0, stream=st)
        rc |= wd[0].raw(x[:, :h], x[:, h:], c, first=1, stream=st)
        torch.cuda.synchronize()
        d = float((a.float() - b.float()).abs().max() / a.float().abs().max())
        check(f"wide o_proj, {T} rows", rc == 0 and d < 5e-3 and torch.equal(b, c),
              f"rc {rc}, {100 * float((steps16(a, b) == 0).float().mean()):.2f}% bit-equal to dense_i8, max |diff| / max "
              f"|y| {d:.1e}; either half first gives the same bits: {torch.equal(b, c)}")
    fx = _BIG["fix"]
    for nm, f in (("dense_i8 alone", lambda i: lays[i].o(fx, lays[i].y)), ("wide alone", lambda i: wd[i](fx, lays[i].y))):
        t, _ = time_graph(lambda: [f(i % 6) for i in range(24)], 24)
        print(f"KDACORE o_proj, {nm}, back to back: {t:.2f} us", flush=True)
    q, s = _BIG["q"], _BIG["s"]

    def chain(op):
        def body():
            for c in range(24):
                i = c % 6
                p = mxfp4dg.linear(_BIG["x"], lays[i].q4, lays[i].sf4, N_IN)
                op(i, fused(lays[i], p, q, s))
        return body
    for nm, op in (("dense_i8", lambda i, o: lays[i].o(o, lays[i].y)), ("wide", lambda i, o: wd[i](o, lays[i].y))):
        t, g = time_graph(chain(op), 24)
        print(f"KDACORE chain in_proj -> kda core -> o_proj ({nm}): {t:.2f} us per call", flush=True)


def section_heads():
    """A station's rows of in_proj through the overlay of DeepGEMM's kernel header (run_unit.sh with HEADS=1): its own
    columns bit-equal to the whole in_proj's; the KDA chain's time with a station's 48 heads (the other 48 heads'
    outputs a fixed buffer, as if the peer's message had landed)."""
    from k31_engine import i8rows, mxfp4dg
    if not mxfp4dg.HEADS:
        print("KDACORE heads: skipped (HEADS=1 run_unit.sh ...)", flush=True)
        return
    lays = big_layers()
    half = DIM // 2
    for T in (5, 6, 3, 1, 10, 14):
        x = (0.5 * randn(T, HID)).to(torch.bfloat16)
        whole = mxfp4dg.linear(x, lays[0].q4, lays[0].sf4, N_IN)
        for e in (0, 1):
            mine = mxfp4dg.linear(x, lays[0].q4, lays[0].sf4, N_IN, heads=e)
            cols = torch.cat([torch.arange(s * DIM + e * half, s * DIM + (e + 1) * half) for s in range(4)]
                             + [torch.arange(4 * DIM, N_IN)]).to(dev)
            bad = int((mine[:, cols] != whole[:, cols]).sum())      # (a tile in parts: another order of its sum)
            check(f"in_proj of station {e}'s rows, {T} rows", bad <= 1e-4 * T * cols.numel(),
                  f"{bad} of {T * cols.numel()} values differ")
    t = {}
    q, s = _BIG["q"], _BIG["s"]
    wd = [i8rows.Wide(lay.o.q, lay.o.s, HID, DIM) for lay in lays]
    st = torch.cuda.current_stream().cuda_stream
    g = None
    t["in_proj of a station's rows alone"], _ = time_graph(
        lambda: [mxfp4dg.linear(_BIG["x"], lays[i % 6].q4, lays[i % 6].sf4, N_IN, heads=0) for i in range(24)], 24)

    def chain(op):
        def body():
            for c in range(24):
                i = c % 6
                p = mxfp4dg.linear(_BIG["x"], lays[i].q4, lays[i].sf4, N_IN, heads=c % 2)
                op(i, fused(lays[i], p, q, s, 48 * (c % 2), 48), c % 2)
        return body

    def wide(i, o, e):
        pair = (o, _BIG["fix"][:, half:]) if e == 0 else (_BIG["fix"][:, :half], o)
        wd[i].raw(*pair, lays[i].y, first=e, stream=torch.cuda.current_stream().cuda_stream)

    def dense(i, o, e):
        lays[i].o(_BIG["fix"], lays[i].y)
    del st
    for trig in (2, 0, 1):
        for lay in lays:
            lay.kda().a.trig = trig
        t[f"chain by heads, o_proj wide, own half first, trig {trig}"], g = time_graph(chain(wide), 24)
    t["chain by heads, o_proj dense_i8 (not waiting for the core's rows)"], _ = time_graph(chain(dense), 24)
    for n, v in t.items():
        print(f"KDACORE {n}: {v:.2f} us per call", flush=True)
    _GR["by heads"] = g


def section_layer():
    """The attention of a KDA layer by heads, as served but for the message: the seven-block AttnRes with in_proj's codes
    (K31_AR_MX8), in_proj (K31_MXPROJ=1: mxproj.cu's), the core, o_proj; ROWS (5): us per layer, three times, and one clock
    over it."""
    from k31_engine import armx8, i8rows, mxfp4dg, mxproj
    lays = big_layers()
    half = DIM // 2
    T = int(os.environ.get("ROWS", "5"))
    n = T // 5
    q, s, f = i32(list(range(0, T + 1, 5))), i32(list(range(1, n + 1))), _BIG["fix24"][:T]
    wd = [i8rows.Wide(lay.o.q, lay.o.s, HID, DIM) for lay in lays]
    nw, qw, ow = ((randn(HID) * a + b).to(torch.bfloat16) for a, b in ((0.3, 1.0), (0.02, 0.0), (0.1, 0.3)))
    pre, bl = (2 * randn(T, HID)).to(torch.bfloat16), (2 * randn(T, 8, HID)).to(torch.bfloat16)
    ys = [torch.zeros((T, HID), dtype=torch.bfloat16, device=dev) for _ in lays]
    for lay in lays:
        lay.kda().a.trig = 2

    def layer(c, stamps=None, rst=None):
        i, e = c % 6, c % 2 if stamps is None else 0
        x = armx8.run(pre, ys[i - 1], bl, nw, qw, ow, 5, -1, 1e-5, 1e-5, mxfp4dg.heads_rows(T, e))
        lays[i].kda().a.stamps = stamps
        p = mxproj.linear(x, lays[i].q4, lays[i].sf4, N_IN, e) if mxproj.ON else \
            mxfp4dg.linear(x, lays[i].q4, lays[i].sf4, N_IN, heads=e)
        o = fused(lays[i], p, q, s, 48 * e, 48)
        pair = (o, f[:, half:]) if e == 0 else (f[:, :half], o)
        wd[i].raw(*pair, ys[i], first=e, stream=torch.cuda.current_stream().cuda_stream,
                  peer=None if rst is None else {"rstamp": rst})
    ts = [time_graph(lambda: [layer(c) for c in range(24)], 24)[0] for _ in range(3)]
    print(f"KDACORE the attention of a KDA layer by heads, {T} rows: {statistics.median(ts):.2f} us ({', '.join(f'{t:.2f}' for t in ts)})",
          flush=True)
    lib = "/out/mb/libwash.so"                               # (tests/wash.cu: what runs between two layers of a forward, by
    wash, scr = None, torch.ones(8, device=dev)              # its effect on the SMs' instruction caches)
    if os.path.exists(lib):
        so = ctypes.CDLL(lib)
        so.wash.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        wash = lambda: so.wash(torch.cuda.current_stream().cuda_stream, scr.data_ptr())     # noqa: E731
    for cold in (False, True) if wash is not None else (False,):
        sp = torch.zeros((6, 48 * n, 8), dtype=torch.int64, device=dev)
        rs = torch.zeros((6, 128), dtype=torch.int64, device=dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for c in range(6):
                layer(c, sp[c].data_ptr(), rs[c].data_ptr())
                if cold:
                    wash()
        for _ in range(4):
            g.replay()
        torch.cuda.synchronize()
        t0 = int(sp[sp > 0].min())
        S, O = (sp - t0).double(), (rs - t0).double()
        z = [float(S[c, :48, 1].median()) for c in range(6)]
        med = lambda h: statistics.median((float(h(c)) - z[c]) / 1e3 for c in range(1, 5))     # noqa: E731
        print(f"KDACORE one layer{', its kernels\' code cold' if cold else ''}, us after in_proj's end: the core starts (first/last block) "
              f"{med(lambda c: S[c, :, 0].amin()):.2f} / "
              f"{med(lambda c: S[c, :, 0].amax()):.2f}, rows read {med(lambda c: S[c, :, 2].median()):.2f}, convolved "
              f"{med(lambda c: S[c, :, 3].median()):.2f}, normed (median/last) {med(lambda c: S[c, :, 7].median()):.2f} / "
              f"{med(lambda c: S[c, :, 7].amax()):.2f}; o_proj's blocks 0 / 140: start {med(lambda c: O[c, 0]):.2f} / "
              f"{med(lambda c: O[c, 64]):.2f}, wait over {med(lambda c: O[c, 1]):.2f} / {med(lambda c: O[c, 65]):.2f}, weights there "
              + " ".join(f"{med(lambda c: O[c, 3 + 2 * r]):.1f}/{med(lambda c: O[c, 67 + 2 * r]):.1f}" for r in range(12))
              + f", end {med(lambda c: O[c, 63]):.2f} / {med(lambda c: O[c, 127]):.2f}; the next in_proj's end "
              f"{statistics.median((z[c + 1] - z[c]) / 1e3 for c in range(1, 5)):.2f}", flush=True)
    for lay in lays:
        lay.kda().a.stamps = None


def section_blk():
    """K31_KDA_BLK=1 with HEADS=1 GEMM_HDR=the blocked header: in_proj from its weight K block by K block against the
    same weight by rows (padded to another row count, so the kernel leaves its map alone)."""
    from k31_engine import mxfp4dg
    w = (0.02 * randn(N_IN, HID)).to(torch.bfloat16)
    q, sf = mxfp4dg.prepare(w)
    q2, sf2 = mxfp4dg.prepare(torch.cat([w, w.new_zeros(49536 - N_IN, HID)]))
    half = DIM // 2
    for T in (5, 14, 20, 100, 300, 1000):
        x = (0.5 * randn(T, HID)).to(torch.bfloat16)
        a, b = mxfp4dg.linear(x, q2, sf2, N_IN), mxfp4dg.linear(x, q, sf, N_IN)
        check(f"in_proj, its weight by K blocks, {T} rows", torch.equal(a, b), f"{int((a != b).sum())} of {a.numel()} differ")
        for e in (0, 1) if T <= 30 else ():
            cols = torch.cat([torch.arange(s * DIM + e * half, s * DIM + (e + 1) * half) for s in range(4)]
                             + [torch.arange(4 * DIM, N_IN)]).to(dev)
            c = mxfp4dg.linear(x, q, sf, N_IN, heads=e)
            check(f"... station {e}'s rows", int((a[:, cols] != c[:, cols]).sum()) <= 1e-4 * T * cols.numel(), "")
    x = _BIG.get("x", (0.5 * randn(Q, HID)).to(torch.bfloat16))
    for nm, qq, ss in (("by rows", q2, sf2), ("by K blocks", q, sf)):
        t, _ = time_graph(lambda: [mxfp4dg.linear(x, qq, ss, N_IN) for _ in range(12)], 12)
        print(f"KDACORE in_proj, every head, its weight {nm}: {t:.2f} us", flush=True)


def section_many():
    """2, 3 and 4 conversations (10, 15, 20 rows): o_proj in one launch against launches of 8 rows, in_proj by heads
    against the whole one, the KDA chain by heads as it was before (in_proj whole above 14 rows) and as it is; when the
    core and o_proj end (us after in_proj's end)."""
    from k31_engine import i8rows, mxfp4dg
    lays = big_layers()
    half = DIM // 2
    wd = [i8rows.Wide(lay.o.q, lay.o.s, HID, DIM) for lay in lays]
    st = lambda: torch.cuda.current_stream().cuda_stream           # noqa: E731
    X, F = _BIG["x24"], _BIG["fix24"]

    def o8(i, x0, x1, y, e):                                       # launches of 8 rows
        for r in range(0, x0.shape[0], 8):
            wd[i].raw(x0[r:r + 8], x1[r:r + 8], y[r:r + 8], first=e, stream=st())

    def o24(i, x0, x1, y, e):
        wd[i].raw(x0, x1, y, first=e, stream=st())
    for T in (9, 10, 16, 20, 24):
        a, b, c = (torch.empty((T, HID), dtype=torch.bfloat16, device=dev) for _ in range(3))
        o8(0, F[:T, :half], F[:T, half:], a, 0)
        o24(0, F[:T, :half], F[:T, half:], b, 0)
        o24(0, F[:T, :half], F[:T, half:], c, 1)
        torch.cuda.synchronize()
        d = float((a.float() - b.float()).abs().max() / a.float().abs().max())
        check(f"o_proj, {T} rows in one launch", d < 5e-3 and torch.equal(b, c),
              f"{100 * float((steps16(a, b) == 0).float().mean()):.2f}% bit-equal to launches of 8 rows, max |diff| / max "
              f"|y| {d:.1e}; either half first gives the same bits: {torch.equal(b, c)}")
    cols = [torch.cat([torch.arange(s * DIM + e * half, s * DIM + (e + 1) * half) for s in range(4)]
                      + [torch.arange(4 * DIM, N_IN)]).to(dev) for e in (0, 1)]
    for T in (15, 16, 20, 24):
        whole = mxfp4dg.linear(X[:T], lays[0].q4, lays[0].sf4, N_IN)
        for e in (0, 1):
            mine = mxfp4dg.linear(X[:T], lays[0].q4, lays[0].sf4, N_IN, heads=e)
            bad = int((mine[:, cols[e]] != whole[:, cols[e]]).sum())
            check(f"in_proj of station {e}'s rows, {T} rows", bad <= 1e-4 * T * cols[e].numel(),
                  f"{bad} of {T * cols[e].numel()} values differ")
    ys = [torch.empty((24, HID), dtype=torch.bfloat16, device=dev) for _ in lays]
    for lay in lays:
        lay.kda().a.trig = 2
    for T in (5, 10, 15, 20):
        n = T // 5
        q, s, x, f = i32(list(range(0, T + 1, 5))), i32(list(range(1, n + 1))), X[:T], F[:T]
        ps = [rows(T) for _ in range(2)]
        t = {"in_proj whole": lambda i, e: mxfp4dg.linear(x, lays[i].q4, lays[i].sf4, N_IN),
             "in_proj by heads": lambda i, e: mxfp4dg.linear(x, lays[i].q4, lays[i].sf4, N_IN, heads=e),
             "core, 48 heads": lambda i, e: fused(lays[i], ps[e], q, s, 48 * e, 48),
             "o_proj, 8 rows a launch": lambda i, e: o8(i, f[:, :half], f[:, half:], ys[i][:T], e),
             "o_proj, one launch": lambda i, e: o24(i, f[:, :half], f[:, half:], ys[i][:T], e)}
        out = []
        for nm, g in t.items():
            v, _ = time_graph(lambda: [g(c % 6, c % 2) for c in range(24)], 24, reps=15)
            out.append(f"{nm} {v:.2f}")
        print(f"KDACORE {T} rows, {n} requests, back to back: {', '.join(out)} us", flush=True)

        def chain(heads, op):
            def body():
                for c in range(24):
                    i, e = c % 6, c % 2
                    o = fused(lays[i], mxfp4dg.linear(x, lays[i].q4, lays[i].sf4, N_IN, heads=e if heads else None), q, s,
                              48 * e, 48)
                    pair = (o, f[:, half:]) if e == 0 else (f[:, :half], o)
                    op(i, *pair, ys[i][:T], e)
            return body
        a, _ = time_graph(chain(T < 15, o8), 24)
        b, _ = time_graph(chain(True, o8), 24)
        c, _ = time_graph(chain(True, o24), 24)
        print(f"KDACORE {T} rows, {n} requests, the chain by heads: before {a:.2f}, in_proj by heads {b:.2f}, with o_proj in "
              f"one launch {c:.2f} us per call", flush=True)
        sp = torch.zeros((6, 48 * n, 8), dtype=torch.int64, device=dev)
        ts = torch.zeros((6, 128), dtype=torch.int64, device=dev)

        def body():
            for c in range(6):
                lays[c].kda().a.stamps = sp[c].data_ptr()
                o = fused(lays[c], mxfp4dg.linear(x, lays[c].q4, lays[c].sf4, N_IN, heads=0), q, s, 0, 48)
                wd[c].raw(o, f[:, half:], ys[c][:T], first=0, stream=st(), peer={"rstamp": ts[c].data_ptr()})
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        for _ in range(4):
            g.replay()
        torch.cuda.synchronize()
        t0 = int(sp[sp > 0].min())
        S, O = (sp - t0).double(), (ts - t0).double()
        z = [float(S[c, :48, 1].median()) for c in range(6)]        # in_proj's end: the first requests' launch wait over
        med = lambda h: statistics.median((float(h(c)) - z[c]) / 1e3 for c in range(1, 5))     # noqa: E731
        print(f"KDACORE {T} rows, us after in_proj's end: the core's blocks start (first/last) {med(lambda c: S[c, :, 0].amin()):.2f} "
              f"/ {med(lambda c: S[c, :, 0].amax()):.2f}, normed (median/last) {med(lambda c: S[c, :, 7].median()):.2f} / "
              f"{med(lambda c: S[c, :, 7].amax()):.2f}; o_proj's block 0 / 100: start {med(lambda c: O[c, 0]):.2f} / "
              f"{med(lambda c: O[c, 64]):.2f}, wait over {med(lambda c: O[c, 1]):.2f}, rounds at "
              + " ".join(f"{med(lambda c: O[c, 3 + 2 * r]):.2f}" for r in range(12))
              + f", end {med(lambda c: O[c, 63]):.2f} / {med(lambda c: O[c, 127]):.2f}; the next in_proj's end "
              f"{statistics.median((z[c + 1] - z[c]) / 1e3 for c in range(1, 5)):.2f}", flush=True)
        for lay in lays:
            lay.kda().a.stamps = None


def section_line():
    """One clock over a layer by heads: the core's and o_proj's own time stamps in a chain (medians over the layers 1 to
    4 of 6, us after the core's launch wait is over, which is in_proj's end), by where o_proj may launch, and with
    o_proj kept from launching until the core has ended."""
    from k31_engine import i8rows, mxfp4dg
    lays = big_layers()
    half = DIM // 2
    q, s = _BIG["q"], _BIG["s"]
    wd = [i8rows.Wide(lay.o.q, lay.o.s, HID, DIM) for lay in lays]
    for trig, opdl in ((1, True), (0, True), (2, True), (1, False)):
        st = torch.zeros((6, 48, 8), dtype=torch.int64, device=dev)
        ts = torch.zeros((6, 128), dtype=torch.int64, device=dev)

        def body():
            for c in range(6):
                lays[c].kda().a.stamps, lays[c].kda().a.trig = st[c].data_ptr(), trig
                p = mxfp4dg.linear(_BIG["x"], lays[c].q4, lays[c].sf4, N_IN, heads=0)
                o = fused(lays[c], p, q, s, 0, 48)
                wd[c].raw(o, _BIG["fix"][:, half:], lays[c].y, first=0, stream=torch.cuda.current_stream().cuda_stream,
                          peer={"rstamp": ts[c].data_ptr()}, pdl=opdl)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        for _ in range(4):
            g.replay()
        torch.cuda.synchronize()
        t0 = int(st[st > 0].min())                                 # (ns since 1970: past a double's 53 bits)
        S, T = (st - t0).double(), (ts - t0).double()
        med = lambda f: statistics.median(f(c) for c in range(1, 5))           # noqa: E731
        z = lambda c: float(S[c, :, 1].median())                               # noqa: E731
        cols = [("core starts (first/last block)", lambda c: S[c, :, 0].amin(), lambda c: S[c, :, 0].amax()),
                ("rows read (median/last)", lambda c: S[c, :, 2].median(), lambda c: S[c, :, 2].amax()),
                ("convolved", lambda c: S[c, :, 3].median(), lambda c: S[c, :, 3].amax()),
                ("normed", lambda c: S[c, :, 7].median(), lambda c: S[c, :, 7].amax()),
                ("o_proj starts (block 0/100)", lambda c: T[c, 0], lambda c: T[c, 64]),
                ("its wait over", lambda c: T[c, 1], lambda c: T[c, 65]),
                ("its first round", lambda c: T[c, 2], lambda c: T[c, 66]),
                ("its round 6", lambda c: T[c, 2 + 12], lambda c: T[c, 64 + 2 + 12]),
                ("its last round's end", lambda c: T[c, 62], lambda c: T[c, 126]),
                ("its end", lambda c: T[c, 63], lambda c: T[c, 127]),
                ("the next core starts", lambda c: S[c + 1, :, 0].amin(), lambda c: S[c + 1, :, 0].amax()),
                ("its wait over ", lambda c: S[c + 1, :, 1].median(), lambda c: S[c + 1, :, 1].amax())]
        print(f"KDACORE line, trig {trig}, o_proj's programmatic launch {opdl}: "
              + "; ".join(f"{n} {med(lambda c: (float(f(c)) - z(c)) / 1e3):.2f} / {med(lambda c: (float(h(c)) - z(c)) / 1e3):.2f}"
                          for n, f, h in cols), flush=True)
    for lay in lays:
        lay.kda().a.stamps = None


def section_rounds():
    """o_proj's own times (i8rows.cu's diagnostics): blocks 0 and 100's rounds, behind in_proj and the core, and alone."""
    from k31_engine import i8rows, mxfp4dg
    for so in [i8rows.LIB] + os.environ.get("I8_LIBS", "").split():
        i8rows.LIB, i8rows._S["lib"] = so, None
        print(f"KDACORE o_proj kernel {so}:", flush=True)
        _rounds(i8rows, mxfp4dg)


def _rounds(i8rows, mxfp4dg):
    lays = big_layers()
    q, s = _BIG["q"], _BIG["s"]
    wd = [i8rows.Wide(lay.o.q, lay.o.s, HID, DIM) for lay in lays]
    h = DIM // 2
    t, _ = time_graph(lambda: [wd[i % 6](_BIG["fix"], lays[i % 6].y) for i in range(24)], 24)
    print(f"KDACORE o_proj alone, back to back: {t:.2f} us", flush=True)

    def chain():
        for c in range(24):
            i = c % 6
            wd[i](fused(lays[i], mxfp4dg.linear(_BIG["x"], lays[i].q4, lays[i].sf4, N_IN), q, s), lays[i].y)
    t, _ = time_graph(chain, 24)
    print(f"KDACORE chain in_proj -> core -> o_proj: {t:.2f} us", flush=True)
    if mxfp4dg.HEADS:
        def byheads():
            for c in range(24):
                i, e = c % 6, c % 2
                lays[i].kda().a.trig = 1
                o = fused(lays[i], mxfp4dg.linear(_BIG["x"], lays[i].q4, lays[i].sf4, N_IN, heads=e), q, s, 48 * e, 48)
                pair = (o, _BIG["fix"][:, h:]) if e == 0 else (_BIG["fix"][:, :h], o)
                wd[i].raw(*pair, lays[i].y, first=e, stream=torch.cuda.current_stream().cuda_stream)
        t, _ = time_graph(byheads, 24)
        print(f"KDACORE chain by heads: {t:.2f} us", flush=True)
    for nm, behind in (("behind the core", True), ("alone", False)):
        ts = torch.zeros((6, 128), dtype=torch.int64, device=dev)

        def body():
            for c in range(6):
                o = _BIG["fix"]
                if behind:
                    o = fused(lays[c], mxfp4dg.linear(_BIG["x"], lays[c].q4, lays[c].sf4, N_IN), q, s)
                wd[c].raw(o[:, :h], o[:, h:], lays[c].y, stream=torch.cuda.current_stream().cuda_stream,
                          peer={"rstamp": ts[c].data_ptr()})
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        t = ts[2].tolist()
        for b in (0, 64):
            z = t[b + 1]                                       # (from the launch wait's end)
            rnd = [(t[b + 2 + 2 * r] - z, t[b + 3 + 2 * r] - z) for r in range(28) if t[b + 2 + 2 * r]]
            print(f"KDACORE o_proj's rounds, {nm}, block {b // 64 * 100}: started {(t[b] - z) / 1e3:.2f}; per round (at the "
                  f"weights' wait, after it; us after the launch wait): "
                  + " ".join(f"{x / 1e3:.2f}/{y / 1e3:.2f}" for x, y in rnd)
                  + f"; rounds over {(t[b + 62] - z) / 1e3:.2f}, end {(t[b + 63] - z) / 1e3:.2f}", flush=True)


def section_eight():
    """Up to eight conversations: the core's 48 heads alone, when its blocks start and end, and the KDA chain by heads, for
    CASES ("5x1 5x4 2x4 2x8 3x8": rows of a conversation x conversations)."""
    from k31_engine import i8rows, mxfp4dg
    lays = []
    for _ in range(3):
        lay = Layer(slots=9, reqs=8)
        lay.q4, lay.sf4 = mxfp4dg.prepare((0.02 * randn(N_IN, HID)).to(torch.bfloat16))
        lay.wd = i8rows.Wide(*(lambda w: (w.q, w.s))(__import__("k31_engine.w8i", fromlist=["I8W"]).I8W((0.02 * randn(HID, DIM)).to(torch.bfloat16))),
                             HID, DIM)
        lay.kda().a.trig = 2
        lays.append(lay)
        torch.cuda.empty_cache()
    half = DIM // 2
    for case in os.environ.get("CASES", "5x1 5x4 2x4 2x8 3x8").split():
        r, n = (int(v) for v in case.split("x"))
        T = r * n
        q, s = i32(list(range(0, T + 1, r))), i32(list(range(1, n + 1)))
        x, f, ps = (0.5 * randn(T, HID)).to(torch.bfloat16), (0.5 * randn(T, DIM)).to(torch.bfloat16), rows(T)
        y = torch.empty((T, HID), dtype=torch.bfloat16, device=dev)
        one, each = lays[0].twin(), lays[0].twin()                 # (all conversations in a call against a call for each)
        o1 = fused(one, ps, q, s, 48, 48)
        o2 = torch.cat([fused(each, ps[b * r:(b + 1) * r], i32([0, r]), s[b:b + 1], 48, 48) for b in range(n)])
        torch.cuda.synchronize()
        check(f"{n} conversations of {r} rows in a call", torch.equal(o1, o2) and torch.equal(one.conv, each.conv),
              f"{int((o1 != o2).sum())} values differ from a call for each, {int((one.conv != each.conv).sum())} in the states")
        del one, each

        def chain(c):
            i, e = c % 3, c % 2
            o = fused(lays[i], mxfp4dg.linear(x, lays[i].q4, lays[i].sf4, N_IN, heads=e), q, s, 48 * e, 48)
            pair = (o, f[:, half:]) if e == 0 else (f[:, :half], o)
            lays[i].wd.raw(*pair, y, first=e, stream=torch.cuda.current_stream().cuda_stream)
        a, _ = time_graph(lambda: [fused(lays[c % 3], ps, q, s, 48 * (c % 2), 48) for c in range(24)], 24, reps=15)
        b, _ = time_graph(lambda: [mxfp4dg.linear(x, lays[c % 3].q4, lays[c % 3].sf4, N_IN, heads=c % 2) for c in range(24)], 24, reps=15)
        c_, _ = time_graph(lambda: [chain(c) for c in range(24)], 24, reps=15)
        st = torch.zeros((48 * n, 8), dtype=torch.int64, device=dev)
        lays[0].kda().a.stamps = st.data_ptr()
        fused(lays[0], ps, q, s, 0, 48)
        torch.cuda.synchronize()
        lays[0].kda().a.stamps = None
        z = (st - int(st[st > 0].min())).double() / 1e3
        print(f"KDACORE {n} conversations of {r} rows: the core's 48 heads {a:.2f} us a call, in_proj by heads {b:.2f}, the chain by "
              f"heads {c_:.2f}; one core alone, its blocks start 0 - {float(z[:, 0].max()):.1f}, end {float(z[:, 7].min()):.1f} - "
              f"{float(z[:, 7].max()):.1f} us", flush=True)


def section_bound():
    """K31_KDA_ROWS: in records of Q rows, a step of r <= 5 rows on the 5-row variant (kdarows.q_for) against the Q-row one."""
    from k31_engine import kdarows, mxfp4dg, w8i
    if Q <= 5:
        check("bound: needs KDA_Q above 5 (8: the copy build's records)", False)
        return
    q_of = lambda r: kdarows.q_for(Q, r)                                                         # noqa: E731

    def core_out(lay, p, qsl, slots, h0, nh, cols, rows):
        out = torch.empty((p.shape[0], nh * K), dtype=torch.bfloat16, device=dev)
        lay.kda().launch(p, qsl, slots, out, h0, nh, cols, rows=rows)
        return out
    # 1. against the four kernels, and the two variants' bits
    for r, n, h0, nh, st in ((5, 1, 0, H, False), (5, 1, 48, 48, True), (4, 2, 0, 48, True), (5, 3, 48, 48, True),
                             (4, 4, 0, 48, True), (3, 8, 48, 48, True), (1, 1, 0, H, False)):
        name = f"bound: {n} x {r} rows, heads {h0}-{h0 + nh - 1}" + (", a station's rows" if st else "")
        T = r * n
        qsl, slots = i32(list(range(0, T + 1, r))), i32(list(range(1, n + 1)))
        a = Layer(slots=n + 1, reqs=n)
        b, c = a.twin(), a.twin()
        p = rows(T)
        ref = stock(a, p, qsl, slots)
        pp, cols = station_rows(p, h0, nh) if st else (p, None)
        ob = core_out(b, pp, qsl, slots, h0, nh, cols, r)              # the variant of max(r, 5) rows
        oc = core_out(c, pp, qsl, slots, h0, nh, cols, None)           # the Q-row variant (no bound: as before)
        torch.cuda.synchronize()
        ro = ref[:, h0 * K:(h0 + nh) * K]
        d = steps16(ob, ro)
        eq = float((d == 0).float().mean())
        rel = float((ob.float() - ro.float()).abs().max() / ro.float().abs().max())
        ch = torch.cat([torch.arange(s_ * DIM + h0 * K, s_ * DIM + (h0 + nh) * K, device=dev) for s_ in range(3)])
        conv_ok = torch.equal(a.conv[:, :, ch], b.conv[:, :, ch])
        rec_ok, worst_kg, worst_u = True, 0, 0.0
        for i in range(n):
            ka, kb = a.rec.key_gate[i, h0:h0 + nh, :r], b.rec.key_gate[i, h0:h0 + nh, :r]
            ua, ub = a.rec.correction[i, h0:h0 + nh, :r], b.rec.correction[i, h0:h0 + nh, :r]
            dkg = steps16(ka, kb)
            er = float((ua - ub).abs().max() / ua.abs().max())
            worst_kg, worst_u = max(worst_kg, int(dkg.max())), max(worst_u, er)
            rec_ok &= int(dkg.max()) <= 2 and int((dkg != 0).sum()) <= 1e-4 * dkg.numel() and er < 1e-4
        check(f"{name}: the {q_of(r)}-row variant against the four kernels", eq >= 0.99 and rel < 1e-2 and conv_ok and rec_ok,
              f"outputs {100 * eq:.3f}% bit-equal (max |diff| / max |value| {rel:.1e}); convolution state "
              f"{'bit-equal' if conv_ok else 'DIFFERS'}; records: keys and gates up to {worst_kg} BF16 steps, corrections max "
              f"rel {worst_u:.1e}")
        same = torch.equal(ob, oc) and torch.equal(b.conv, c.conv) and all(
            torch.equal(b.rec.correction[i, h0:h0 + nh, :r], c.rec.correction[i, h0:h0 + nh, :r])
            and torch.equal(b.rec.key_gate[i, h0:h0 + nh, :r], c.rec.key_gate[i, h0:h0 + nh, :r]) for i in range(n))
        print(f"KDACORE bound: {n} x {r} rows, heads {h0}-{h0 + nh - 1}: the {q_of(r)}-row and {Q}-row variants "
              f"{'bit for bit the same' if same else 'apart'} (outputs {100 * float((ob == oc).float().mean()):.3f}% "
              f"equal, up to {int(steps16(ob, oc).max())} BF16 steps)", flush=True)
        del a, b, c
        torch.cuda.empty_cache()
    # 2. times: the core alone, 24 calls over 6 layers, at the step's rows against the room
    lays = []
    for _ in range(6):
        lay = Layer(slots=9, reqs=8)
        lays.append(lay)
    res = {}
    for r, n in ((5, 1), (4, 2), (5, 3), (4, 4), (3, 8)):
        T = r * n
        qsl, slots = i32(list(range(0, T + 1, r))), i32(list(range(1, n + 1)))
        ps = [rows(T) for _ in range(6)]
        outs = [torch.empty((T, DIM), dtype=torch.bfloat16, device=dev) for _ in range(6)]
        for h0, nh in ((48, 48), (0, H)):
            got = {}
            for rr in (r, None):
                ts = []
                for _ in range(3):
                    t, _g = time_graph(lambda rr=rr: [lays[c_ % 6].kda().launch(ps[c_ % 6], qsl, slots, outs[c_ % 6], h0, nh,
                                                                                    rows=rr) for c_ in range(24)], 24, reps=15)
                    ts.append(t)
                got[rr] = statistics.median(ts)
            res[(r, n, nh)] = got
            print(f"KDACORE bound, the core alone: {n} x {r} rows, {nh} heads: the {q_of(r)}-row variant {got[r]:.2f} us a call, "
                  f"the {Q}-row {got[None]:.2f} ({got[None] - got[r]:+.2f}; x 69 layers {69 * (got[None] - got[r]) / 1e3:+.3f} ms a "
                  f"step)", flush=True)
        del ps, outs
    # 3. in_proj -> core -> o_proj at one conversation of 5 rows (96 heads, as speed's chain)
    for lay in lays:
        lay.q4, lay.sf4 = mxfp4dg.prepare((0.02 * randn(N_IN, HID)).to(torch.bfloat16))
        lay.o = w8i.I8W((0.02 * randn(HID, DIM)).to(torch.bfloat16))
        torch.cuda.empty_cache()
    x5, y5 = (0.5 * randn(5, HID)).to(torch.bfloat16), torch.empty((5, HID), dtype=torch.bfloat16, device=dev)
    q5, s5 = i32([0, 5]), i32([1])
    o5 = [torch.empty((5, DIM), dtype=torch.bfloat16, device=dev) for _ in range(6)]

    def chain(rr):
        for c_ in range(24):
            lay = lays[c_ % 6]
            p = mxfp4dg.linear(x5, lay.q4, lay.sf4, N_IN)
            lay.kda().launch(p, q5, s5, o5[c_ % 6], rows=rr)
            lay.o(o5[c_ % 6], y5)
    got = {}
    for rr in (5, None):
        got[rr] = statistics.median([time_graph(lambda rr=rr: chain(rr), 24, reps=15)[0] for _ in range(3)])
    print(f"KDACORE bound, in_proj -> core -> o_proj, 1 x 5 rows, 96 heads: the 5-row variant {got[5]:.2f} us a call, the "
          f"{Q}-row {got[None]:.2f} ({got[None] - got[5]:+.2f}; x 69 layers {69 * (got[None] - got[5]) / 1e3:+.3f} ms a step)",
          flush=True)
    d1 = res[(5, 1, 48)][None] - res[(5, 1, 48)][5]
    print(f"KDACORE bound, prediction 4 (registered 12-16 before the unit; read only): the 5-row variant 1.5-5 us a call "
          f"faster than the {Q}-row one at 1 x 5 rows and 48 heads, 0.1-0.35 ms a step over 69 layers [est; window AB2B's off "
          f"pass lost 0.34 ms a step]: {d1:+.2f} us, {69 * d1 / 1e3:+.3f} ms", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    for sec in SECTIONS:
        globals()[f"section_{sec}"]()
        print(f"-- {sec} done at {time.time() - t0:.0f} s; GPU memory "
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    print("KDA CORE RECORDS: " + ("every key and gate bit-equal (the old rule holds)" if not OLD_RULE else
                                  "the old rule (bit-equal) misses in " + "; ".join(OLD_RULE)), flush=True)
    print("KDA CORE: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    sys.exit(1 if fails else 0)
