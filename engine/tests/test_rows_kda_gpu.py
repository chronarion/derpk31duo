"""Unit U3 (docs/prompt-rows.md; design review 15 section 3.5): a KDA layer of a prompt piece cut in two at m, the second
part started from the first part's state, against the whole call: bits and times, one GB300. No model, no server: the
prompt path's own kernels as vLLM's KimiK3DeltaAttention.forward / _forward run them for one prompt request (the engine's
in_proj through mxfp4dg (DeepGEMM FP8 x FP4), f_b_proj through w8a16 as fp6.py chooses it, vLLM's packed causal
convolution, FlashKDA with its checkpoint, the gated norm, o_proj through w8i / bigm.py), Kimi K3.1's shapes, random
weights, inputs and states.
  the whole call   rows [0, T) from the slot's states (convolution window and recurrent state)
  A's part         rows [0, m) from the same states: its outputs, the state after row m - 1 (S_m), and the convolution
                   window it leaves (rows m - 3 .. m - 1)
  B's part         in_proj of rows [m - 3, T) (its own 3 extra rows are the window: no message for it), the convolution
                   from that window, FlashKDA from S_m (in a window: message M1's bytes), its outputs and the piece's final
                   states (M2's bytes back to A)
Checks (bit for bit): A's and B's output rows (after o_proj) = the whole call's; the final recurrent state and the
final convolution window = the whole call's; the window B makes from its 3 extra rows = the one A's convolution leaves;
a checkpoint inside A's rows (FlashKDA's checkpoint in A's call) and inside B's (in B's call, offset - m) = the whole
call's checkpoint. DIAG lines: each kernel on the parts' rows against its rows of the whole call (in_proj, f_b_proj, the
convolution, FlashKDA, the norm, o_proj), and cuts that are not multiples of 64 (16, 1 row past one).
Where B's output rows part from the whole call's (UR3 12-13: every state, window and checkpoint equal, B's FlashKDA
output rows not): which rows of B differ, and B's recurrence started 16 / 64 / 256 rows before the cut from A's FlashKDA
checkpoint at m - g (B computes in_proj for those rows and their window too): B's rows from m on against the whole's.
Times (CUDA events, medians of REPS): the whole call; A's part split at its recurrence's end (A1: in_proj .. FlashKDA,
A2: norm, o_proj); B's part (B1: in_proj .. convolution, B2: FlashKDA, B3: norm, o_proj).
Env: TS (default "8192 16384"), REPS (5), CKPT (1: the checkpoint cases), SEED. Output: PASS / FAIL, "ROWSKDA ..."
lines, "DIAG ...", "KILL RULE", "ROWS KDA: ALL PASS" or "ROWS KDA: FAILED ...". Ends itself after WATCHDOG_S (1,500 s).
   engine/tests/run_unit.sh rowskda test_rows_kda_gpu.py HEADS=1      (or the window wrapper ur3.sh)"""
import os
import statistics
import sys
import threading
import time
import traceback

# the engine's flags for these kernels, as engine/profiles/fast.env and duo.env set them
for _k, _v in (("K31_FLAGS_FILE", "/nonexistent/k31-flags.json"), ("K31_I8_BIG_M_KERNEL", "1"),
               ("K31_BIGM_CFG", "/engine/profiles/bigm-duo.json"), ("K31_W8A16_BIG_M", "1"), ("K31_PDL", "1"),
               ("K31_I8_PDL", "1"), ("K31_MXFP4_PAD", "1"), ("K31_W8_MARLIN", "1"),
               ("K31_W8A16_CFG", "/engine/profiles/w8a16-bench.json"),
               ("K31_MARLIN_TABLE", "/engine/profiles/marlin-bench.json"),
               ("K31_W8A16_OVERRIDE", "3584x7168=32,1792,4,4,3;7168x6144=32,3072,2,4,4;12288x7168=64,2432,3,4,3")):
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

WATCHDOG_S = int(os.environ.get("WATCHDOG_S", "1500"))


def _timeout():
    print(f"ROWS KDA: FAILED (watchdog after {WATCHDOG_S} s)", flush=True)
    os._exit(3)


_wd = threading.Timer(WATCHDOG_S, _timeout)
_wd.daemon = True
_wd.start()
t_start = time.time()
dev = torch.device("cuda")
bf16 = torch.bfloat16
H, D, HID, LB, EPS = 96, 128, 7168, -5.0, 1e-5
DIM = H * D                                    # 12,288
N_IN = 4 * DIM + D + H                         # 49,376: q, k, v, g, f_a, beta
TS = [int(v) for v in (os.environ.get("TS") or "8192 16384").split()]
REPS = int(os.environ.get("REPS", "5"))
CKPT = os.environ.get("CKPT", "1") == "1"
T_MAX = max(TS)
fails = []
gen = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "1613")))


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def say(msg):
    print(f"ROWSKDA {msg}", flush=True)


def diag(name, ok, detail=""):
    print(f"DIAG {'equal' if ok else 'DIFFERS'}: {name} {detail}", flush=True)


def randn(*s, scale=1.0):
    return torch.randn(*s, device=dev, generator=gen) * scale


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}; pieces {TS}", flush=True)
import vllm._flashkda_C  # noqa: E402,F401
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states  # noqa: E402
from vllm.models.kimi_k3.nvidia.kda import _flashkda_prefill  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops.kda_conv import (packed_causal_conv1d_fn,  # noqa: E402
                                                     packed_causal_conv1d_supported)
from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated  # noqa: E402

from k31_engine import mxfp4dg, prows, w8a16, w8i  # noqa: E402

# ------------------------------------------------------------------------------------------------------- the layer
w_in = (randn(N_IN, HID) * HID ** -0.5).to(bf16)
IN_Q, IN_S = mxfp4dg.prepare(w_in)                       # (fp6.py, K31_DENSE_FMT in_proj_qkvgfab:mxfp4dg)
del w_in
w_fb = (randn(DIM, D) * 1.5 * D ** -0.5).to(bf16)
if w8a16.preferred(DIM, D):                              # (fp6.py: *:w8a16 for f_b_proj where the bench prefers it)
    FB_Q, FB_S = w8a16.maybe_marlin(*w8a16.quantize(w_fb))
    FB_HOW = "w8a16 (Marlin's layout)" if FB_S is None else "w8a16 (split-K format)"

    def f_b_proj(x):
        return w8a16.linear(x, FB_Q, FB_S)
else:                                                    # (fp6.py keeps vLLM's online FP8 block linear there)
    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (GroupShape, create_fp8_quant_key,
                                                                            kFp8Dynamic128Sym)
    from vllm.utils.deep_gemm import per_block_cast_to_fp8
    _fk = init_fp8_linear_kernel(activation_quant_key=kFp8Dynamic128Sym,
                                 weight_quant_key=create_fp8_quant_key(static=True, group_shape=GroupShape(128, 128)),
                                 input_dtype=bf16, out_dtype=bf16, weight_shape=(DIM, D), module_name="U3 f_b_proj")
    _fl = torch.nn.Module()
    _qw, _sinv = per_block_cast_to_fp8(w_fb, block_size=[128, 128], use_ue8m0=False)
    _fl.register_parameter("weight", torch.nn.Parameter(_qw, requires_grad=False))
    _fl.register_parameter("weight_scale_inv", torch.nn.Parameter(_sinv, requires_grad=False))
    _fl.weight_block_size, _fl.input_scale = [128, 128], None
    _fk.process_weights_after_loading(_fl)
    FB_HOW = f"vLLM's FP8 block linear ({type(_fk).__name__}; w8a16 not preferred for 12,288 x 128)"

    def f_b_proj(x):
        return _fk.apply_weights(_fl, x if x.is_contiguous() else x.contiguous(), None)
O_W = w8i.I8W((randn(HID, DIM) * DIM ** -0.5).to(bf16))
CONV_W = randn(3 * DIM, 4, scale=0.5)                    # FP32 taps [channels, 4]
A_LOG = torch.rand(H, device=dev, generator=gen) * 2 - 1
DT_BIAS = randn(DIM)
NORM_W = (1 + 0.1 * randn(D)).to(bf16)
DIM_FIRST = is_conv_state_dim_first()
LINES = 4
_cs = torch.zeros((LINES, 3 * DIM, 3) if DIM_FIRST else (LINES, 3, 3 * DIM), dtype=torch.float32, device=dev)
CONV_STATE = _cs if DIM_FIRST else _cs.transpose(-1, -2)             # [lines, channels, 3], as the layer views it
REC_STATE = torch.zeros((LINES, H, D, D), dtype=torch.float32, device=dev)
WS_N = torch.ops._flashkda_C.get_workspace_size(T_MAX, H, 1)
FK_WS = torch.empty(WS_N, dtype=torch.uint8, device=dev)
FK_FINAL = torch.empty((1, H, D, D), dtype=torch.float32, device=dev)
FK_CKPT = torch.empty((1, H, D, D), dtype=torch.float32, device=dev)
SLOT = torch.tensor([1], dtype=torch.int32, device=dev)
say(f"f_b_proj on {FB_HOW}; conv state layout {'dim-first' if DIM_FIRST else 'state-first'}; FlashKDA workspace "
    f"{WS_N / 2 ** 20:.0f} MiB ({time.time() - t_start:.0f} s)")


def set_states(conv0, rec0):
    CONV_STATE[1].copy_(conv0)
    REC_STATE[1].copy_(rec0)


def in_proj(x):
    return mxfp4dg.linear(x, IN_Q, IN_S, N_IN)           # [rows, 49,376] (a view of 49,408 columns)


def core(p, has_init: bool, init_state, ckpt_off: int = 0):
    """vLLM's prefill path of one request after in_proj: f_b_proj, the packed convolution (slot SLOT's window, updated
    in place), FlashKDA from init_state (the final state into FK_FINAL; a checkpoint at ckpt_off into FK_CKPT), the
    gated norm -> (o_proj's input [rows, 12,288], the final state, the checkpoint or None)."""
    T = p.shape[0]
    mixed, g_st = p[:, :3 * DIM], p[:, 3 * DIM:4 * DIM]
    f_a, beta = p[:, 4 * DIM:4 * DIM + D], p[:, 4 * DIM + D:4 * DIM + D + H]
    g1 = f_b_proj(f_a).view(1, T, H, D)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
    hs = torch.tensor([has_init], dtype=torch.bool, device=dev)
    assert packed_causal_conv1d_supported(mixed, CONV_W, CONV_STATE, DIM)
    q, k, v = packed_causal_conv1d_fn(mixed, CONV_W, None, CONV_STATE, qsl, SLOT, hs, DIM).unbind(0)
    q, k, v = (t.reshape(1, T, H, D) for t in (q, k, v))
    out = torch.empty((1, T, H, D), dtype=bf16, device=dev)
    if ckpt_off > 0:
        _flashkda_prefill(q, k, v, g1, beta.unsqueeze(0), A_LOG, DT_BIAS, LB, init_state, qsl, out, FK_FINAL[:1], FK_WS,
                          checkpoint_state=FK_CKPT[:1], checkpoint_offsets=torch.tensor([ckpt_off], dtype=torch.int32,
                                                                                         device=dev))
    else:
        _flashkda_prefill(q, k, v, g1, beta.unsqueeze(0), A_LOG, DT_BIAS, LB, init_state, qsl, out, FK_FINAL[:1], FK_WS)
    REC_STATE[SLOT] = FK_FINAL[:1].to(REC_STATE.dtype)
    RAW[0] = out.view(T, DIM).clone()                    # (FlashKDA's own output rows, before the gated norm)
    out.copy_(rms_norm_gated(out, g_st.view(T, H, D), NORM_W, None, "sigmoid", eps=EPS))
    return out.view(T, DIM), FK_FINAL[0].clone(), (FK_CKPT[0].clone() if ckpt_off > 0 else None)


RAW = [None]


def o_proj(o):
    return O_W(o)


def init_of(has_init):
    return gather_initial_states(REC_STATE, SLOT, torch.tensor([has_init], dtype=torch.bool, device=dev))


def whole(x, conv0, rec0, has_init, ckpt=0):
    set_states(conv0, rec0)
    o, fin, ck = core(in_proj(x), has_init, init_of(has_init), ckpt)
    return o_proj(o), fin, CONV_STATE[1].clone(), ck, o


def part_a(x, m, conv0, rec0, has_init, ckpt=0):
    """A: rows [0, m). A checkpoint inside its rows is FlashKDA's (offset < m); one at the cut is A's final state S_m
    itself (vLLM exports checkpoints strictly inside a call's rows)."""
    set_states(conv0, rec0)
    o, s_m, ck = core(in_proj(x[:m]), has_init, init_of(has_init), ckpt if 0 < ckpt < m else 0)
    if ckpt == m:
        ck = s_m.clone()
    return o_proj(o), s_m, CONV_STATE[1].clone(), ck, o


def part_b(x, m, s_m, ckpt=0):
    """B: in_proj of rows [m - 3, T); its first 3 rows are the window (written as the slot's state, FP32), the rest run
    from it and from S_m."""
    p = in_proj(x[m - prows.CONV_ROWS:])
    win = p[:prows.CONV_ROWS, :3 * DIM].float()           # [3, channels]: rows m - 3, m - 2, m - 1
    CONV_STATE[1].copy_(win.t())
    REC_STATE[1].copy_(s_m)
    init = s_m.unsqueeze(0).contiguous()
    o, fin, ck = core(p[prows.CONV_ROWS:], True, init, ckpt - m if ckpt > m else 0)
    return o_proj(o), fin, CONV_STATE[1].clone(), ck, o, win


def timed(fn, reps=REPS):
    for _ in range(2):
        fn()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


summary = []
state_fails = []
for T in TS:
    try:
        m = prows.kda_cut(T)
        x = randn(T, HID).to(bf16)
        conv0 = randn(3 * DIM, 3)                       # a piece after earlier ones: a window and a state
        rec0 = randn(H, D, D, scale=0.05)
        say(f"{T} rows, cut at {m}")
        # ---------------------------------------------------------------------------------------- the bits
        cases = [(0, "no checkpoint")]
        if CKPT:
            cases += [(m // 2 // 16 * 16, "a checkpoint in A's rows"), (m, "a checkpoint at the cut"),
                      (m + (T - m) // 2 // 16 * 16, "a checkpoint in B's rows")]
        for has_init in (True, False):
            for ck, what in cases:
                yw, fw, cw, kw, ow = whole(x, conv0, rec0, has_init, ck)
                ya, sa, ca, ka, oa = part_a(x, m, conv0, rec0, has_init, ck)
                yb, fb, cb, kb, ob, win = part_b(x, m, sa, ck)
                lab = f"{T} rows, cut {m}, {'a state before' if has_init else 'a new request'}, {what}"
                ok_y = torch.equal(ya, yw[:m]) and torch.equal(yb, yw[m:])
                check(f"{lab}: A's and B's output rows = the whole call's", ok_y,
                      "" if ok_y else f"(A max abs {maxdiff(ya, yw[:m]):.3e}, B {maxdiff(yb, yw[m:]):.3e}; o_proj's "
                                      f"inputs A {maxdiff(oa, ow[:m]):.3e}, B {maxdiff(ob, ow[m:]):.3e})")
                ok_s = torch.equal(fb, fw)
                check(f"{lab}: the final recurrent state (M2) = the whole call's", ok_s,
                      "" if ok_s else f"(max abs {maxdiff(fb, fw):.3e})")
                ok_c, ok_w = torch.equal(cb, cw), torch.equal(win.t(), ca)
                check(f"{lab}: the final convolution window = the whole call's", ok_c)
                check(f"{lab}: B's window from its 3 extra rows = the one A's convolution leaves", ok_w)
                ok_k = True
                if ck:
                    got = ka if ck <= m else kb
                    ok_k = got is not None and kw is not None and torch.equal(got, kw)
                    check(f"{lab}: the checkpoint ({'A' if ck <= m else 'B'}'s call) = the whole call's", ok_k,
                          "" if ok_k or got is None or kw is None else f"(max abs {maxdiff(got, kw):.3e})")
                if not (ok_s and ok_c and ok_w and ok_k):
                    state_fails.append(lab)
                summary.append((T, has_init, ck, ok_y and ok_s))
        # ---------------------------------- where B's outputs part from the whole call's (UR3 12-13: every state equal,
        # B's output rows not), and B's recurrence started g rows before the cut from A's checkpoint at m - g (its window
        # from rows m - g - 3 .. m - g - 1, which B computes itself): does that give the whole call's rows from m on?
        yw_, fw_, _, _, ow_ = whole(x, conv0, rec0, True)
        rw = RAW[0]
        _, sa_, _, _, _ = part_a(x, m, conv0, rec0, True)
        part_b(x, m, sa_)
        rb = RAW[0]
        dif = (rb != rw[m:]).any(1)
        idx = dif.nonzero().flatten().tolist()
        mods = {}
        for i in idx:
            mods[i % 64] = mods.get(i % 64, 0) + 1
        say(f"{T} rows, cut {m}: B's FlashKDA output rows that differ from the whole call's: {len(idx)} of {T - m} "
            f"(max abs {maxdiff(rb, rw[m:]):.3e}); the first {idx[:6]}, the last {idx[-3:]}; within B's first "
            f"16 / 64 / 256 / 1024 rows: " + " / ".join(str(sum(1 for i in idx if i < w_)) for w_ in (16, 64, 256, 1024))
            + f"; by row % 64, the most: {sorted(mods.items(), key=lambda kv: -kv[1])[:6]}")
        for g in (16, 64, 256):
            mg = m - g
            set_states(conv0, rec0)
            _, _, ckg = core(in_proj(x[:m]), True, init_of(True), mg)          # A's state after row mg - 1
            p = in_proj(x[mg - prows.CONV_ROWS:])
            CONV_STATE[1].copy_(p[:prows.CONV_ROWS, :3 * DIM].float().t())
            o_g, f_g, _ = core(p[prows.CONV_ROWS:], True, ckg.unsqueeze(0).contiguous(), 0)
            r_g = RAW[0]
            eq_r, eq_o, eq_f = torch.equal(r_g[g:], rw[m:]), torch.equal(o_g[g:], ow_[m:]), torch.equal(f_g, fw_)
            say(f"{T} rows, cut {m}: B's recurrence from {g} rows before the cut (A's checkpoint at {mg}): B's rows "
                f"[{m}, {T}) {'EQUAL' if eq_r and eq_o else 'differ'} (FlashKDA max abs {maxdiff(r_g[g:], rw[m:]):.3e}, "
                f"{int((r_g[g:] != rw[m:]).any(1).sum())} rows; normed {maxdiff(o_g[g:], ow_[m:]):.3e}); the final state "
                f"{'equal' if eq_f else 'DIFFERS'}")
        # ------------------------------------------------------------------------------------- the kernels
        set_states(conv0, rec0)
        pw = in_proj(x)
        for a, b in ((0, m), (m - prows.CONV_ROWS, T)):
            pp = in_proj(x[a:b])
            diag(f"{T} rows [{a}, {b}): in_proj (DeepGEMM FP8 x FP4)", torch.equal(pp, pw[a:b]),
                 f"(max abs {maxdiff(pp, pw[a:b]):.3e})")
            fa = pw[:, 4 * DIM:4 * DIM + D]
            g_all, g_p = f_b_proj(fa), f_b_proj(fa[a:b])
            diag(f"{T} rows [{a}, {b}): f_b_proj ({FB_HOW})", torch.equal(g_p, g_all[a:b]),
                 f"(max abs {maxdiff(g_p, g_all[a:b]):.3e})")
        xo = randn(T, DIM).to(bf16)
        f = o_proj(xo)
        for a, b in ((0, m), (m, T)):
            p = o_proj(xo[a:b])
            diag(f"{T} rows [{a}, {b}): o_proj (int8, bigm)", torch.equal(p, f[a:b]), f"(max abs {maxdiff(p, f[a:b]):.3e})")
        for mm in (m + 16, m + 1, m + 64):               # cuts off FlashKDA's 64-row chunks, and one more on them
            yw, fw, cw, _, _ = whole(x, conv0, rec0, True)
            ya, sa, _, _, _ = part_a(x, mm, conv0, rec0, True)
            yb, fb, cb, _, _, _ = part_b(x, mm, sa)
            diag(f"{T} rows, a cut at {mm} ({'a multiple of 64' if mm % 64 == 0 else 'not a multiple of 64'}): "
                 f"outputs and final state", torch.equal(ya, yw[:mm]) and torch.equal(yb, yw[mm:]) and
                 torch.equal(fb, fw), f"(outputs max abs {max(maxdiff(ya, yw[:mm]), maxdiff(yb, yw[mm:])):.3e}, "
                                      f"state {maxdiff(fb, fw):.3e})")
        # ---------------------------------------------------------------------------------------- the times
        tw = timed(lambda: whole(x, conv0, rec0, True))
        ev = {}

        def a_split():
            set_states(conv0, rec0)
            e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            e[0].record()
            p = in_proj(x[:m])
            T_ = p.shape[0]
            g1 = f_b_proj(p[:, 4 * DIM:4 * DIM + D]).view(1, T_, H, D)
            qsl = torch.tensor([0, T_], dtype=torch.int32, device=dev)
            hs = torch.tensor([True], dtype=torch.bool, device=dev)
            q, k, v = packed_causal_conv1d_fn(p[:, :3 * DIM], CONV_W, None, CONV_STATE, qsl, SLOT, hs, DIM).unbind(0)
            q, k, v = (t.reshape(1, T_, H, D) for t in (q, k, v))
            out = torch.empty((1, T_, H, D), dtype=bf16, device=dev)
            _flashkda_prefill(q, k, v, g1, p[:, 4 * DIM + D:N_IN].unsqueeze(0), A_LOG, DT_BIAS, LB, init_of(True), qsl,
                              out, FK_FINAL[:1], FK_WS)
            e[1].record()
            out.copy_(rms_norm_gated(out, p[:, 3 * DIM:4 * DIM].view(T_, H, D), NORM_W, None, "sigmoid", eps=EPS))
            o_proj(out.view(T_, DIM))
            e[2].record()
            ev["a"] = e

        def b_split():
            e = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            e[0].record()
            p = in_proj(x[m - 3:])
            CONV_STATE[1].copy_(p[:3, :3 * DIM].float().t())
            pr = p[3:]
            T_ = pr.shape[0]
            g1 = f_b_proj(pr[:, 4 * DIM:4 * DIM + D]).view(1, T_, H, D)
            qsl = torch.tensor([0, T_], dtype=torch.int32, device=dev)
            hs = torch.tensor([True], dtype=torch.bool, device=dev)
            q, k, v = packed_causal_conv1d_fn(pr[:, :3 * DIM], CONV_W, None, CONV_STATE, qsl, SLOT, hs, DIM).unbind(0)
            q, k, v = (t.reshape(1, T_, H, D) for t in (q, k, v))
            out = torch.empty((1, T_, H, D), dtype=bf16, device=dev)
            e[1].record()
            _flashkda_prefill(q, k, v, g1, pr[:, 4 * DIM + D:N_IN].unsqueeze(0), A_LOG, DT_BIAS, LB, rec0.unsqueeze(0),
                              qsl, out, FK_FINAL[:1], FK_WS)
            e[2].record()
            out.copy_(rms_norm_gated(out, pr[:, 3 * DIM:4 * DIM].view(T_, H, D), NORM_W, None, "sigmoid", eps=EPS))
            o_proj(out.view(T_, DIM))
            e[3].record()
            ev["b"] = e

        acc = {k: [] for k in ("A1", "A2", "B1", "B2", "B3")}
        for r in range(REPS + 2):
            torch.cuda.synchronize()
            a_split()
            torch.cuda.synchronize()
            b_split()
            torch.cuda.synchronize()
            if r >= 2:
                ea, eb = ev["a"], ev["b"]
                acc["A1"].append(ea[0].elapsed_time(ea[1]))
                acc["A2"].append(ea[1].elapsed_time(ea[2]))
                acc["B1"].append(eb[0].elapsed_time(eb[1]))
                acc["B2"].append(eb[1].elapsed_time(eb[2]))
                acc["B3"].append(eb[2].elapsed_time(eb[3]))
        md = {k: statistics.median(v) for k, v in acc.items()}
        ta, tb = md["A1"] + md["A2"], md["B1"] + md["B2"] + md["B3"]
        say(f"{T} rows: whole {tw:.3f} ms; A {ta:.3f} (A1 to the recurrence's end {md['A1']:.3f}, A2 {md['A2']:.3f}); "
            f"B {tb:.3f} (B1 {md['B1']:.3f}, B2 the recurrence {md['B2']:.3f}, B3 {md['B3']:.3f})")
        summary.append(("time", T, tw, ta, tb, md))
        del x, pw
        torch.cuda.empty_cache()
    except Exception as ex:  # noqa: BLE001
        traceback.print_exc()
        check(f"{T} rows: ran", False, f"({type(ex).__name__}: {ex})")
        torch.cuda.empty_cache()

for s in summary:
    if s[0] != "time":
        continue
    _, T, tw, ta, tb, md = s
    # the critical path with the state's hand-over: B's recurrence starts when both its own front (B1) and A's state
    # (A1, then M1's transit: U4) are there; B's rows are done B2 + B3 later; A's are done at A1 + A2
    for m1 in (0.15, 0.3):
        b_end = max(md["B1"], md["A1"] + m1) + md["B2"] + md["B3"]
        a_end = md["A1"] + md["A2"]
        say(f"{T} rows, M1 {m1} ms: A's rows done {a_end:.3f} ms, B's {b_end:.3f} ms; the layer's attention "
            f"{max(a_end, b_end):.3f} ms against {tw:.3f} whole (both before the Y crossing)")
    if T == 8192:
        frac = max(ta, tb) / tw
        print(f"KILL RULE (a design review 3.5, U3: the parts over 65% of the whole's time, or states not reproducible): the "
              f"larger part {max(ta, tb):.3f} ms = {100 * frac:.0f}% of the whole's {tw:.3f}; states, windows and "
              f"checkpoints {'reproducible' if not state_fails else 'NOT reproducible in ' + str(len(state_fails)) + ' cases'}"
              f" -> {'PASS' if frac <= 0.65 and not state_fails else 'KILLED'} (output rows bit for bit: "
              f"{'yes' if not fails else 'NO: see the FAIL lines'})", flush=True)
print(f"ROWS KDA: {'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails[:6])} ({time.time() - t_start:.0f} s)",
      flush=True)
os._exit(1 if fails else 0)
