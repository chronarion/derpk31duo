"""Unit U5 (docs/prompt-rows.md section 8): the KDA layers' split as the build runs it, with the engine's convolution
state, against the whole call; one GB300, no model, no server, Kimi K3.1's shapes, random weights, inputs and states.
Window RS (12-13) found the build's KDA layers never split: the engine's convolution state is BF16 (vLLM's
mamba_cache_dtype "auto" is the model's dtype), where the packed convolution does not apply and vLLM's prefill runs
causal_conv1d_fn three times (q, k, v); U3 had checked the packed one on FP32 states. Here both forms:
  CONV=bf16 (default: the engine's)  BF16 states, causal_conv1d_fn x 3 with its no-wait metadata
                                     (compute_causal_conv1d_metadata from a host query_start_loc, as vLLM's builder)
  CONV=fp32                          FP32 states, the packed convolution (U3's form)
For pieces of TS rows (8,192 and 16,384, and real prompts' last pieces, all on 64 rows: 2,112, 2,304, 4,032, 6,080 and
7,104), with and without a state before; DIAG_TS (5,000, 5,008 and 4,996 rows: not on 64, which the build does not split
since UR5 found two of B's rows differing at 5,000) are run the same way and reported as DIAG lines (which rows differ,
where they sit against the last chunk):
  the whole call   rows [0, T) from the slot's window and state: o_proj's rows, the final state and window
  A                rows [0, m) (m = prows.kda_cut(T)), FlashKDA with its checkpoint at m - 64 (M1)
  B                in_proj of rows [m - 67, T), its rows m - 67 .. m - 65 as the slot's window (in the state's dtype),
                   the convolution and FlashKDA of rows [m - 64, T) from M1, its rows from m on
Checks (bit for bit): A's rows and B's rows from m on (after the gated norm and after o_proj) = the whole call's; B's final
recurrent state (M2) and final window = the whole call's; a difference names its rows. "ROWS KDA LEAD: ALL PASS" or
"ROWS KDA LEAD: FAILED ...".
Env: TS, DIAG_TS, CONV, SEED, WATCHDOG_S (900)."""
import os
import sys
import threading
import time
import traceback
import types

for _k, _v in (("K31_FLAGS_FILE", "/nonexistent/k31-flags.json"), ("K31_I8_BIG_M_KERNEL", "1"),
               ("K31_BIGM_CFG", "/engine/profiles/bigm-duo.json"), ("K31_W8A16_BIG_M", "1"), ("K31_PDL", "1"),
               ("K31_I8_PDL", "1"), ("K31_MXFP4_PAD", "1"), ("K31_W8_MARLIN", "1"),
               ("K31_W8A16_CFG", "/engine/profiles/w8a16-bench.json"),
               ("K31_MARLIN_TABLE", "/engine/profiles/marlin-bench.json"),
               ("K31_W8A16_OVERRIDE", "3584x7168=32,1792,4,4,3;7168x6144=32,3072,2,4,4;12288x7168=64,2432,3,4,3")):
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

WATCHDOG_S = int(os.environ.get("WATCHDOG_S", "900"))


def _timeout():
    print(f"ROWS KDA LEAD: FAILED (watchdog after {WATCHDOG_S} s)", flush=True)
    os._exit(3)


_wd = threading.Timer(WATCHDOG_S, _timeout)
_wd.daemon = True
_wd.start()
t_start = time.time()
dev = torch.device("cuda")
bf16 = torch.bfloat16
H, D, HID, LB, EPS = 96, 128, 7168, -5.0, 1e-5
DIM = H * D
N_IN = 4 * DIM + D + H
TS = [int(v) for v in (os.environ.get("TS") or "8192 16384 2112 2304 4032 6080 7104").split()]
DIAG_TS = [int(v) for v in os.environ.get("DIAG_TS", "5000 5008 4996").split()]    # (set empty: none)
CONV = os.environ.get("CONV", "bf16")
CONV_DT = bf16 if CONV == "bf16" else torch.float32
fails = []
gen = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "1713")))


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def randn(*s, scale=1.0):
    return torch.randn(*s, device=dev, generator=gen) * scale


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}; pieces {TS}; convolution state {CONV}", flush=True)
import vllm._flashkda_C  # noqa: E402,F401
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn  # noqa: E402
from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states  # noqa: E402
from vllm.models.kimi_k3.nvidia.kda import _flashkda_prefill  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops.kda_conv import (packed_causal_conv1d_fn,  # noqa: E402
                                                     packed_causal_conv1d_supported)
from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated  # noqa: E402
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata  # noqa: E402

from k31_engine import mxfp4dg, prows, w8a16, w8i  # noqa: E402

# ------------------------------------------------------------------------------- the layer (U3's, fp6.py's formats)
w_in = (randn(N_IN, HID) * HID ** -0.5).to(bf16)
IN_Q, IN_S = mxfp4dg.prepare(w_in)
del w_in
w_fb = (randn(DIM, D) * 1.5 * D ** -0.5).to(bf16)
if w8a16.preferred(DIM, D):
    FB_Q, FB_S = w8a16.maybe_marlin(*w8a16.quantize(w_fb))

    def f_b_proj(x):
        return w8a16.linear(x, FB_Q, FB_S)
else:
    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (GroupShape, create_fp8_quant_key,
                                                                            kFp8Dynamic128Sym)
    from vllm.utils.deep_gemm import per_block_cast_to_fp8
    _fk = init_fp8_linear_kernel(activation_quant_key=kFp8Dynamic128Sym,
                                 weight_quant_key=create_fp8_quant_key(static=True, group_shape=GroupShape(128, 128)),
                                 input_dtype=bf16, out_dtype=bf16, weight_shape=(DIM, D), module_name="U5 f_b_proj")
    _fl = torch.nn.Module()
    _qw, _sinv = per_block_cast_to_fp8(w_fb, block_size=[128, 128], use_ue8m0=False)
    _fl.register_parameter("weight", torch.nn.Parameter(_qw, requires_grad=False))
    _fl.register_parameter("weight_scale_inv", torch.nn.Parameter(_sinv, requires_grad=False))
    _fl.weight_block_size, _fl.input_scale = [128, 128], None
    _fk.process_weights_after_loading(_fl)

    def f_b_proj(x):
        return _fk.apply_weights(_fl, x if x.is_contiguous() else x.contiguous(), None)
O_W = w8i.I8W((randn(HID, DIM) * DIM ** -0.5).to(bf16))
CONV_W = randn(3 * DIM, 4, scale=0.5)                    # FP32 taps (the layer's conv1d: params_dtype float32)
A_LOG = torch.rand(H, device=dev, generator=gen) * 2 - 1
DT_BIAS = randn(DIM)
NORM_W = (1 + 0.1 * randn(D)).to(bf16)
DIM_FIRST = is_conv_state_dim_first()
LINES = 4
# the engine's slot: 3 + the drafts' columns (vLLM's kda_state_shape num_spec; DRAFTS=4: 7); the prefill reads
# and writes the first 3, which are what B's window and M2 carry (window RS3: the build refused the whole slot)
NUM_SPEC = int(os.environ.get("NUM_SPEC", "4"))
CONV_RAW = torch.zeros((LINES, 3 * DIM, 3 + NUM_SPEC) if DIM_FIRST else (LINES, 3 + NUM_SPEC, 3 * DIM), dtype=CONV_DT,
                       device=dev)
CONV_STATE = CONV_RAW if DIM_FIRST else CONV_RAW.transpose(-1, -2)        # [lines, channels, 3], as the layer views it
REC_STATE = torch.zeros((LINES, H, D, D), dtype=torch.float32, device=dev)
WS = torch.empty(torch.ops._flashkda_C.get_workspace_size(max(TS + DIAG_TS), H, 1), dtype=torch.uint8, device=dev)
FIN = torch.empty((1, H, D, D), dtype=torch.float32, device=dev)
CKPT = torch.empty((1, H, D, D), dtype=torch.float32, device=dev)
SLOT = torch.tensor([1], dtype=torch.int32, device=dev)
PACKED = packed_causal_conv1d_supported(torch.empty((1, 3 * DIM), dtype=bf16, device=dev), CONV_W, CONV_STATE, DIM)
print(f"convolution: {'the packed one' if PACKED else 'causal_conv1d_fn x 3'} ({CONV} states, "
      f"{'dim-first' if DIM_FIRST else 'state-first'})", flush=True)


def conv(mixed, hs):
    """vLLM's prefill convolution of one request's rows `mixed` [n, 3 x 12,288] from slot SLOT's window (updated in
    place): the packed form where it applies, else _prefill_conv's three calls with their metadata."""
    n = mixed.shape[0]
    qsl = torch.tensor([0, n], dtype=torch.int32, device=dev)
    if PACKED:
        return packed_causal_conv1d_fn(mixed, CONV_W, None, CONV_STATE, qsl, SLOT, hs, DIM).unbind(0)
    nd, bp, tp = compute_causal_conv1d_metadata(torch.tensor([0, n], dtype=torch.int32), device=dev)
    meta = types.SimpleNamespace(nums_dict=nd, batch_ptr=bp, token_chunk_offset_ptr=tp)
    ws_, ss_ = CONV_W.split(DIM, dim=0), CONV_STATE.split(DIM, dim=-2)
    return tuple(causal_conv1d_fn(x.transpose(0, 1), w, None, activation="silu", conv_states=s, has_initial_state=hs,
                                  cache_indices=SLOT, query_start_loc=qsl, metadata=meta).transpose(0, 1)
                 for x, w, s in zip(mixed.split(DIM, dim=-1), ws_, ss_))


def core(p, hs, init, ckpt_off=0, fin=FIN):
    """vLLM's prefill after in_proj for rows p: f_b_proj, the convolution, FlashKDA (a checkpoint at ckpt_off), the gated
    norm -> (the normed rows [n, 12,288], o_proj's rows)."""
    n = p.shape[0]
    mixed, g_st = p[:, :3 * DIM], p[:, 3 * DIM:4 * DIM]
    f_a, beta = p[:, 4 * DIM:4 * DIM + D], p[:, 4 * DIM + D:4 * DIM + D + H]
    g1 = f_b_proj(f_a).view(1, n, H, D)
    q, k, v = (t.reshape(1, n, H, D) for t in conv(mixed, hs))
    qsl = torch.tensor([0, n], dtype=torch.int32, device=dev)
    out = torch.empty((1, n, H, D), dtype=bf16, device=dev)
    kw = dict(checkpoint_state=CKPT[:1], checkpoint_offsets=torch.tensor([ckpt_off], dtype=torch.int32, device=dev)) \
        if ckpt_off > 0 else {}
    _flashkda_prefill(q, k, v, g1, beta.unsqueeze(0), A_LOG, DT_BIAS, LB, init, qsl, out, fin, WS, **kw)
    o = rms_norm_gated(out, g_st.view(n, H, D), NORM_W, None, "sigmoid", eps=EPS).reshape(n, DIM)
    return o, O_W(o)


def in_proj(x):
    return mxfp4dg.linear(x, IN_Q, IN_S, N_IN)


def rows_where(a, b, base, T):
    """The rows (absolute, of the whole call) where a and b differ, and where they sit against the chunks of 64."""
    idx = ((a != b).reshape(a.shape[0], -1).any(1)).nonzero().flatten().tolist()
    last = (T - 1) // 64 * 64
    at = [base + i for i in idx]
    return (f"rows {at[:8]}{' ...' if len(at) > 8 else ''} (of {a.shape[0]} compared; mod 64: "
            f"{sorted({r % 64 for r in at})[:8]}; the last chunk is rows {last}-{T - 1}, "
            f"{sum(1 for r in at if r >= last)} of them in it)") if at else "no rows"


def run(T, diag):
    m = prows.kda_split_cut(T)                           # (K31_PROMPT_ROWS_KDA_ALIGN / _LEAD: the build's rule)
    lead, c3 = prows.KDA_LEAD, prows.CONV_ROWS
    x = randn(T, HID).to(bf16)
    conv0 = randn(*CONV_STATE.shape[1:]).to(CONV_DT)
    rec0 = randn(H, D, D, scale=0.05)
    for has in (True, False):
        hs = torch.tensor([has], dtype=torch.bool, device=dev)
        lab = f"{T} rows cut at {m}, {'a state before' if has else 'a new request'}, {CONV} states"
        CONV_STATE[1].copy_(conv0)
        REC_STATE[1].copy_(rec0)
        ow, yw = core(in_proj(x), hs, gather_initial_states(REC_STATE, SLOT, hs))
        fin_w, win_w = FIN.clone(), CONV_RAW[1].clone()
        if diag:                                         # (does the whole call itself repeat bit for bit here?)
            CONV_STATE[1].copy_(conv0)
            REC_STATE[1].copy_(rec0)
            ow2, _ = core(in_proj(x), hs, gather_initial_states(REC_STATE, SLOT, hs))
            print(f"DIAG {'equal' if torch.equal(ow2, ow) else 'DIFFERS'}: {lab}: the whole call run twice "
                  f"{'' if torch.equal(ow2, ow) else rows_where(ow2, ow, 0, T)}", flush=True)
        # A: rows [0, m) from the same states, its checkpoint at m - 64 (M1)
        CONV_STATE[1].copy_(conv0)
        REC_STATE[1].copy_(rec0)
        oa, ya = core(in_proj(x[:m]), hs, gather_initial_states(REC_STATE, SLOT, hs), ckpt_off=m - lead)
        m1 = CKPT.clone()
        # B: in_proj of [m - 67, T), its first 3 rows as the window, rows [m - 64, T) from M1
        pb = in_proj(x[m - lead - c3:])
        CONV_STATE[1, :, :c3].copy_(pb[:c3, :3 * DIM].to(CONV_DT).t())    # (the window columns only)
        REC_STATE[1].fill_(7.0)                          # (B's own slot holds nothing useful: M1 is its start)
        fin_b = torch.empty_like(FIN)
        ob, yb = core(pb[c3:], torch.tensor([True], dtype=torch.bool, device=dev), m1, fin=fin_b)
        ok_a = torch.equal(oa, ow[:m]) and torch.equal(ya, yw[:m])
        ok_b = torch.equal(ob[lead:], ow[m:]) and torch.equal(yb[lead:], yw[m:])
        ok_s, ok_w = torch.equal(fin_b, fin_w), torch.equal(CONV_RAW[1], win_w)
        da = "" if ok_a else (f"(normed max abs {maxdiff(oa, ow[:m]):.3e}, o_proj {maxdiff(ya, yw[:m]):.3e}; "
                              f"{rows_where(oa, ow[:m], 0, T)})")
        db = "" if ok_b else (f"(normed max abs {maxdiff(ob[lead:], ow[m:]):.3e}, o_proj {maxdiff(yb[lead:], yw[m:]):.3e}; "
                              f"{rows_where(ob[lead:], ow[m:], m, T)})")
        if diag:
            for name, ok, d in ((f"{lab}: A's rows", ok_a, da), (f"{lab}: B's rows from the cut", ok_b, db),
                                (f"{lab}: the final state", ok_s, ""), (f"{lab}: the final window", ok_w, "")):
                print(f"DIAG {'equal' if ok else 'DIFFERS'}: {name} {d}", flush=True)
            continue
        check(f"{lab}: A's rows = the whole call's", ok_a, da)
        check(f"{lab}: B's rows from the cut = the whole call's", ok_b, db)
        check(f"{lab}: the final state (M2) = the whole call's", ok_s, f"(max abs {maxdiff(fin_b, fin_w):.3e})")
        check(f"{lab}: the final window = the whole call's", ok_w, f"(max abs {maxdiff(CONV_RAW[1], win_w):.3e})")
    del x
    torch.cuda.empty_cache()


for T, diag in [(t, False) for t in TS] + [(t, True) for t in DIAG_TS]:
    try:
        run(T, diag)
    except Exception as ex:  # noqa: BLE001
        traceback.print_exc()
        check(f"{T} rows: ran", False, f"({type(ex).__name__}: {ex})")
print("ROWS KDA LEAD: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}: {'; '.join(fails[:4])})")
      + f" ({time.time() - t_start:.0f} s)", flush=True)
os._exit(1 if fails else 0)
