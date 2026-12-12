"""CPU check of K31_STAGE_SIDE and K31_MM_COUNT=2 (round 7, items 2 and 1's count), no GPU: hook._forward's one-round
decode path (the band send on its stream, unitk's plan, the cut-mean sum on the finish stream, the stager, prep and
MegaMoE, the band finish) run with stand-ins for CUDA streams and events (every launch, record and wait logged with its
stream) and for the kernels; three layers in a row (the last one is the forward's last MoE layer):
  1. K31_STAGE_SIDE off: prep and MegaMoE through vLLM's forward on main, after the stager (as served).
  2. K31_STAGE_SIDE on: the stager on a stream of its own after a wait for main (after the plan), prep on main without
     waiting for it, main's wait for the stager's event between prep and MegaMoE; every other launch, record and wait
     as in 1 (the same streams, the same order); the outputs equal.
  3. K31_MM_COUNT=2 on top: after each layer's finish event a count on a stream of its own that waits for that event;
     main joins the count stream only in the last MoE layer; the finish event main joins is recorded before the count.
  python3 tests/test_stage_side_cpu.py      (in the image: torch on CPU; /engine on sys.path)
"""
import contextlib
import itertools
import os
import sys
import types

for k in ("K31_STAGE_SIDE", "K31_MM_COUNT"):
    os.environ.pop(k, None)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import hook, unitk  # noqa: E402
from k31_engine import defer as dm  # noqa: E402

fails = []
LOG = []
_ids = itertools.count(1)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class FakeStream:
    device = torch.device("cpu")

    def __init__(self, name=None):
        self.name = name or f"s{next(_ids)}"

    def wait_event(self, ev):
        LOG.append(("wait_event", self.name, ev.name))

    def wait_stream(self, other):
        LOG.append(("wait_stream", self.name, other.name))


class FakeEvent:
    def __init__(self, *a, **k):
        self.name = f"e{next(_ids)}"

    def record(self, stream=None):
        LOG.append(("record", (stream or CUR[-1]).name, self.name))


MAIN = FakeStream("main")
CUR = [MAIN]


@contextlib.contextmanager
def fake_stream_ctx(s):
    CUR.append(s)
    try:
        yield
    finally:
        CUR.pop()


torch.cuda.current_stream = lambda *a, **k: CUR[-1]
torch.cuda.Stream = lambda *a, **k: FakeStream()
torch.cuda.Event = FakeEvent
torch.cuda.stream = fake_stream_ctx
torch.cuda.is_current_stream_capturing = lambda: True


def launch(name):
    LOG.append(("launch", CUR[-1].name, name))


H = 64
SB = types.SimpleNamespace(x=torch.zeros(16, H), x_sf=torch.zeros(16, 2), topk_idx=torch.zeros(16, 16, dtype=torch.int64),
                           topk_weights=torch.zeros(16, 16))


def fake_prep(hidden_states, topk_weights, topk_ids, x, x_sf, idx, w, is_padding=None, shared_x_sf=None,
              shared_block_m=None, hidden_quant=None):
    launch(f"prep {hidden_states.shape[0]} rows")
    x.copy_(hidden_states.float())
    idx.copy_(topk_ids.long())
    w.copy_(topk_weights.float())


def fake_kernel(y, l1, l2, sb, fast_math=False, **kw):
    launch(f"MegaMoE {y.shape[0]} rows")
    T = y.shape[0]
    y.copy_((sb.x[:T] * 2 + sb.topk_idx[:T, :1].float() + sb.topk_weights[:T, :1]).to(y.dtype))


def fake_vllm_forward(mod, x, w, ids, shared):                  # vLLM's forward: prep, then MegaMoE, on one stream
    T = x.shape[0]
    fake_prep(x, w, ids, SB.x[:T], SB.x_sf[:T], SB.topk_idx[:T], SB.topk_weights[:T])
    y = torch.empty_like(x, dtype=torch.bfloat16)
    fake_kernel(y, None, None, SB)
    return y


# the modules _mm_split imports inside the call: stand-ins
fmods = {
    "vllm": types.ModuleType("vllm"),
    "vllm.envs": types.SimpleNamespace(VLLM_MOE_SKIP_PADDING=False),
    "vllm.forward_context": types.SimpleNamespace(get_forward_context=None, is_forward_context_available=lambda: False),
    "vllm.model_executor.layers.fused_moe.prepare_megamoe": types.SimpleNamespace(prepare_megamoe_inputs=fake_prep),
    "vllm.utils.deep_gemm": types.SimpleNamespace(_import_deep_gemm=lambda: types.SimpleNamespace(fp8_fp4_mega_moe=fake_kernel)),
}
fmods["vllm"].envs = fmods["vllm.envs"]
for k, v in fmods.items():
    sys.modules[k] = v


def fake_send(st, x, topk_ids, topk_weights, hinted=False, served=False, front=None, mean=None):
    launch(f"send {x.shape[0]} rows")      # (hook._band_send's signature: the routing front's state, the mean's)


def fake_plan(ids, w, row_map, bank_map, strong, S, **k):
    launch(f"plan {ids.shape[0]} rows")
    return (ids.int() % 7).int().contiguous(), torch.full((16,), S, dtype=torch.int32)


def fake_cut_mean_pre(msum, rows, ids, w, mean, pids=None, band=None, served=None, cnt=None):
    launch(f"cut-mean {rows.shape[0]} rows")
    msum.fill_(0.5)


def fake_finish(st, out, msum=None, rstd=None, eps=0.0, ls=None, ahead=False, mean=None, send_word=False):
    launch(f"finish {out.shape[0]} rows")
    out.add_(1.0 if msum is None else 2.0)


def fake_count(ids, stats):
    launch(f"count {ids.shape[0]} rows")


hook._band_send = fake_send
hook._band_finish = fake_finish
unitk.plan = fake_plan
unitk.count = fake_count
dm.cut_mean_pre = fake_cut_mean_pre
hook._orig["forward"] = fake_vllm_forward
hook._BAND["fused"] = object()
hook._BAND["gb"] = types.SimpleNamespace()
hook.MODE, hook.TAIL1, hook.BAND_SIDE, hook.BAND_FIN_SIDE, hook.BAND_HINT = "staged", True, True, True, False
hook.NOPREP, hook.PRESTAGE, hook.DEFER, hook.WINDOW_TEST = False, False, False, False
LAYERS = (3, 4, 5)
hook._LAST_MOE[0] = LAYERS[-1]


class Mod:
    """A DeepGemmMegaMoEExperts stand-in: the attributes _mm_split_ok and _mm_split read."""
    def __init__(self, st):
        self._k31 = st
        self.weight_format = types.SimpleNamespace(uses_nvfp4_api=False, hidden_quant=object(),
                                                   kernel="fp8_fp4_mega_moe")
        self.has_fused_shared_experts = False
        self.capture_fn = None
        self.eplb_state = types.SimpleNamespace(logical_to_physical_map=None)
        self.max_num_tokens = 64
        self.l1_weights = self.l2_weights = None
        self.fast_math = True
        self._kernel_kwargs = {}

    def _synchronize_first_launch(self):
        pass

    def get_symm_buffer(self):
        return SB


def run(stage_side: bool, count2: bool):
    LOG.clear()
    CUR[:] = [MAIN]
    hook.STAGE_SIDE, hook.MM_COUNT2 = stage_side, count2
    for d in (hook._BSIDE, hook._FIN, hook._SSIDE, hook._CNT):
        d["stream"] = None
    hook._FIN["ev"] = None
    outs = []
    for L in LAYERS:
        st = types.SimpleNamespace(
            idx=L, row_map=torch.zeros(896, dtype=torch.int32), bank_map=torch.zeros(896, dtype=torch.int32),
            band_map=torch.zeros(896, dtype=torch.int32), band_ok=True, msum=torch.zeros(8, H), cut_mean=torch.zeros(4),
            rstd=torch.zeros(8), up_eps=1e-6, stager=lambda ptr, stage: launch("stage"), bank_ptr=0, strong=3,
            slot_base=128, score=None, stats=torch.zeros(6, dtype=torch.int32), resmax=16, stage_cap=None)
        mod = Mod(st)
        g = torch.Generator().manual_seed(L)
        x = torch.randn(5, H, generator=g).to(torch.bfloat16)
        w = torch.rand(5, 16, generator=g)
        ids = torch.randint(0, 896, (5, 16), generator=g)
        hook._LD["ev"] = FakeEvent()                          # the latent down, pending on the aux stream
        out = hook._forward(mod, x, w, ids, None)
        hook._fin_join()                                      # the routed output transform's join
        outs.append(out.clone())
    return list(LOG), outs


def canon(log):
    """stream and event names by order of first appearance (each run makes its own objects)"""
    names = {"main": "main"}
    out = []
    for e in log:
        f = []
        for v in e[1:]:
            if isinstance(v, str) and (v[:1] in ("s", "e")) and v[1:].isdigit():
                v = names.setdefault(v, f"{'S' if v[0] == 's' else 'E'}{len(names)}")
            f.append(v)
        out.append((e[0], *f))
    return out


def layer_slices(log):
    """the log cut at each plan launch (one per layer)"""
    at = [i for i, e in enumerate(log) if e[0] == "launch" and e[2].startswith("plan")] + [len(log)]
    return [log[a:b] for a, b in zip(at, at[1:])], log[:at[0]]


log0, out0 = run(False, False)
log1, out1 = run(True, False)
log2, out2 = run(True, True)
eq = lambda a, b: all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(a, b))   # noqa: E731
check("outputs equal with K31_STAGE_SIDE on and off (and with the count)", eq(out0, out1) and eq(out0, out2))
is_l = lambda e, what: e[0] == "launch" and e[2].startswith(what)   # noqa: E731
# 1. as served: stage on main, then prep, then MegaMoE on main, in every layer
s0, _ = layer_slices(log0)
ok1 = True
for sl in s0:
    k_stage = [i for i, e in enumerate(sl) if is_l(e, "stage")]
    k_prep = [i for i, e in enumerate(sl) if is_l(e, "prep")]
    k_mm = [i for i, e in enumerate(sl) if is_l(e, "MegaMoE")]
    ok1 &= len(k_stage) == len(k_prep) == len(k_mm) == 1 and sl[k_stage[0]][1] == "main" and \
        k_stage[0] < k_prep[0] < k_mm[0] and sl[k_prep[0]][1] == sl[k_mm[0]][1] == "main"
check("off: the stager, prep and MegaMoE on main, in that order, in every layer", ok1)
# 2. on: the stager on its own stream after a wait for main; main waits for its event between prep and MegaMoE;
# every other launch, record and wait as off (names re-canonicalized after the extra entries are taken out)
s1, _ = layer_slices(log1)
ok2, side, drop1 = True, set(), set()
base = sum(len(x) for x in [log1[:log1.index(s1[0][0])]]) if s1 else 0
off = base
for b in s1:
    ks = [i for i, e in enumerate(b) if is_l(e, "stage")][0]
    kp = [i for i, e in enumerate(b) if is_l(e, "prep")][0]
    km = [i for i, e in enumerate(b) if is_l(e, "MegaMoE")][0]
    S = b[ks][1]
    side.add(S)
    rec = [e for e in b[ks + 1:] if e[0] == "record" and e[1] == S]
    ev = rec[0][2] if rec else None
    ok2 &= S != "main" and b[ks - 1] == ("wait_stream", S, "main") and ev is not None and b[ks + 1] == ("record", S, ev)
    ok2 &= b[kp][1] == "main" and b[km][1] == "main" and kp < km and b[km - 1] == ("wait_event", "main", ev)
    drop1 |= {off + ks - 1, off + ks + 1, off + km - 1}
    off += len(b)
rest1 = canon([e for i, e in enumerate(log1) if i not in drop1 and not is_l(e, "stage")])
rest0 = canon([e for e in log0 if not is_l(e, "stage")])
check("on: the stager on a stream of its own after a wait for main, prep on main beside it, main waits for the "
      "stager's event right before MegaMoE; every other launch, record and wait as off",
      ok2 and len(side) == 1 and rest1 == rest0, f"(stager stream(s) {sorted(side)}, {len(rest1)} / {len(rest0)} entries)")
# 3. the count: after each layer's finish event, on its own stream; main joins it in the last MoE layer only
s2, _ = layer_slices(log2)
ok3, cnt_streams = True, set()
for j, b2 in enumerate(s2):
    kf = [i for i, e in enumerate(b2) if is_l(e, "finish")][0]
    fs = b2[kf][1]
    fev = [e for e in b2[kf + 1:] if e[0] == "record" and e[1] == fs][0][2]
    kc = [i for i, e in enumerate(b2) if is_l(e, "count")]
    ok3 &= len(kc) == 1
    C = b2[kc[0]][1]
    cnt_streams.add(C)
    ok3 &= C not in ("main", fs) and ("wait_event", C, fev) in b2[:kc[0]]
    ok3 &= b2.index(("record", fs, fev)) < kc[0]
    joins = [e for e in b2 if e[0] == "wait_stream" and e[1] == "main" and e[2] == C]
    ok3 &= len(joins) == (1 if j == len(LAYERS) - 1 else 0)
C = sorted(cnt_streams)[0] if cnt_streams else None
rest2 = canon([e for e in log2 if not (e[1] == C or (e[0] == "wait_stream" and e[2] == C))])
check("count: after each layer's finish event on a stream of its own (waiting for that event), joined into main in "
      "the last MoE layer only; nothing else changes", ok3 and len(cnt_streams) == 1 and rest2 == canon(log1),
      f"(count stream(s) {sorted(cnt_streams)})")
# 4. a forward whose last MoE layer takes no finish-stream path (12-10 FC1: the capture failed on unjoined counts): the
# per-layer join never runs, the count stays pending, and the model forward's end (_mm_count_join) joins it once
last = hook._LAST_MOE[0]
hook._LAST_MOE[0] = LAYERS[-1] + 1000
log4, out4 = run(False, True)
hook._LAST_MOE[0] = last
C4 = sorted({e[1] for e in log4 if is_l(e, "count")})
joins4 = [e for e in log4 if e[0] == "wait_stream" and e[1] == "main" and e[2] in C4]
pending = hook._CNT["pending"]
LOG.clear()
hook._mm_count_join()
j1 = list(LOG)
LOG.clear()
hook._mm_count_join()
j2 = list(LOG)
check("count: last MoE layer off the finish path -> no join in the layers, the count pending; the forward's end joins "
      "it once", len(C4) == 1 and not joins4 and pending and j1 == [("wait_stream", "main", C4[0])] and not j2
      and not hook._CNT["pending"], f"(joins in layers {joins4}, pending {pending}, end join {j1}, again {j2})")
print(f"STAGE SIDE CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
