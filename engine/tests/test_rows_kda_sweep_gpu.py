"""Unit U5c (docs/prompt-rows.md section 8): where a KDA layer's split gives the whole call's bits, as a sweep; one GB300,
no model, no server, Kimi K3.1's shapes, random weights, inputs and states (U5's layer).
UR5b (12-13 10:54) found the split equal at 8,192 / 16,384 / 2,112 / 2,304 rows (cuts at 4,096 / 8,192 / 1,024 / 1,152) and
B's rows just after the 64-row lead (B's chunk 1) differing at 4,032 / 6,080 / 7,104 (cuts at 1,984 / 3,008 / 3,520) and at
5,000 (cut 2,496), but not at 4,996 or 5,008 with the same cut, in both convolution forms; A's rows, the final state and
window always equal, and the whole call repeats bit for bit. FlashKDA's own source is not in the image: the rule is found
here by sweeping what the build can choose.
  matrix   the real piece sizes (MATRIX_TS: 2,112, 2,304, 4,032, 6,080, 7,104, 8,192, 16,384; DIAG_TS 5,000 and 4,996) x cuts
           near T / 2 (two multiples of 128, two odd multiples of 64) x B's lead (LEADS: 64, 128, 192, 256 rows) x with and
           without a state before: A's rows, B's rows from the cut (which of B's chunks differ), the final state and window
  scan     every piece of a multiple of 64 rows from SCAN_FROM (2,048) to SCAN_TO (16,384) x the build's candidate rules:
           the cut on ALIGN (64 or 128) rows nearest T / 2 and a lead of LEADS rows, with a state before: which sizes pass
Each part's inputs are the whole call's in_proj rows (in_proj is row by row the same at any row count: U3, U5), so only the
convolution, FlashKDA and the gated norm differ between the whole call and the parts, as the build runs them (B: its window
from its own rows before its start, in the state's dtype; A's FlashKDA checkpoint at m - lead as B's start).
Output: "SWEEP ..." and "SCAN ..." lines, /out/sweep-CONV.json, "ROWS KDA SWEEP: DONE". Env: CONV (bf16: the engine's
states and causal_conv1d_fn x 3; fp32: the packed convolution), PARTS ("matrix scan"), MATRIX_TS, DIAG_TS, LEADS, ALIGNS,
SCAN_FROM, SCAN_TO, SEED, WATCHDOG_S (1,200)."""
import json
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

WATCHDOG_S = int(os.environ.get("WATCHDOG_S", "1200"))


def _timeout():
    print(f"ROWS KDA SWEEP: FAILED (watchdog after {WATCHDOG_S} s)", flush=True)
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
C3 = 3                                                   # the convolution's window rows
CONV = os.environ.get("CONV", "bf16")
CONV_DT = bf16 if CONV == "bf16" else torch.float32
PARTS = (os.environ.get("PARTS") or "matrix scan").split()
MATRIX_TS = [int(v) for v in (os.environ.get("MATRIX_TS") or "2112 2304 4032 6080 7104 8192 16384").split()]
DIAG_TS = [int(v) for v in (os.environ.get("DIAG_TS") or "5000 4996").split()]
LEADS = [int(v) for v in (os.environ.get("LEADS") or "64 128 192 256").split()]
ALIGNS = [int(v) for v in (os.environ.get("ALIGNS") or "64 128").split()]
SCAN_FROM = int(os.environ.get("SCAN_FROM", "2048"))
SCAN_TO = int(os.environ.get("SCAN_TO", "16384"))
T_MAX = max(MATRIX_TS + DIAG_TS + [SCAN_TO])
gen = torch.Generator(device=dev).manual_seed(int(os.environ.get("SEED", "1813")))
OUT = {"conv": CONV, "matrix": [], "scan": {}}


def randn(*s, scale=1.0):
    return torch.randn(*s, device=dev, generator=gen) * scale


print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}; convolution state {CONV}; parts {PARTS}",
      flush=True)
import vllm._flashkda_C  # noqa: E402,F401
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn  # noqa: E402
from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states  # noqa: E402
from vllm.models.kimi_k3.nvidia.kda import _flashkda_prefill  # noqa: E402
from vllm.models.kimi_k3.nvidia.ops.kda_conv import (packed_causal_conv1d_fn,  # noqa: E402
                                                     packed_causal_conv1d_supported)
from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated  # noqa: E402
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata  # noqa: E402

from k31_engine import mxfp4dg, prows, w8a16  # noqa: E402

# ------------------------------------------------------------------------------- the layer (U5's, fp6.py's formats)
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
                                 input_dtype=bf16, out_dtype=bf16, weight_shape=(DIM, D), module_name="U5c f_b_proj")
    _fl = torch.nn.Module()
    _qw, _sinv = per_block_cast_to_fp8(w_fb, block_size=[128, 128], use_ue8m0=False)
    _fl.register_parameter("weight", torch.nn.Parameter(_qw, requires_grad=False))
    _fl.register_parameter("weight_scale_inv", torch.nn.Parameter(_sinv, requires_grad=False))
    _fl.weight_block_size, _fl.input_scale = [128, 128], None
    _fk.process_weights_after_loading(_fl)

    def f_b_proj(x):
        return _fk.apply_weights(_fl, x if x.is_contiguous() else x.contiguous(), None)
CONV_W = randn(3 * DIM, 4, scale=0.5)
A_LOG = torch.rand(H, device=dev, generator=gen) * 2 - 1
DT_BIAS = randn(DIM)
NORM_W = (1 + 0.1 * randn(D)).to(bf16)
DIM_FIRST = is_conv_state_dim_first()
# the engine's slot: 3 + the drafts' columns (vLLM's kda_state_shape num_spec; DRAFTS=4: 7); the prefill reads
# and writes the first 3, which are what B's window and M2 carry (window RS3: the build refused the whole slot)
NUM_SPEC = int(os.environ.get("NUM_SPEC", "4"))
CONV_RAW = torch.zeros((4, 3 * DIM, 3 + NUM_SPEC) if DIM_FIRST else (4, 3 + NUM_SPEC, 3 * DIM), dtype=CONV_DT,
                       device=dev)
CONV_STATE = CONV_RAW if DIM_FIRST else CONV_RAW.transpose(-1, -2)
REC_STATE = torch.zeros((4, H, D, D), dtype=torch.float32, device=dev)
WS = torch.empty(torch.ops._flashkda_C.get_workspace_size(T_MAX, H, 1), dtype=torch.uint8, device=dev)
FIN = torch.empty((1, H, D, D), dtype=torch.float32, device=dev)
CKPT = torch.empty((1, H, D, D), dtype=torch.float32, device=dev)
SLOT = torch.tensor([1], dtype=torch.int32, device=dev)
HS1 = torch.tensor([True], dtype=torch.bool, device=dev)
HS0 = torch.tensor([False], dtype=torch.bool, device=dev)
PACKED = packed_causal_conv1d_supported(torch.empty((1, 3 * DIM), dtype=bf16, device=dev), CONV_W, CONV_STATE, DIM)
print(f"convolution: {'the packed one' if PACKED else 'causal_conv1d_fn x 3'}", flush=True)
_META: dict = {}


def conv(mixed, hs):
    n = mixed.shape[0]
    qsl = torch.tensor([0, n], dtype=torch.int32, device=dev)
    if PACKED:
        return packed_causal_conv1d_fn(mixed, CONV_W, None, CONV_STATE, qsl, SLOT, hs, DIM).unbind(0)
    meta = _META.get(n)
    if meta is None:
        nd, bp, tp = compute_causal_conv1d_metadata(torch.tensor([0, n], dtype=torch.int32), device=dev)
        meta = _META[n] = types.SimpleNamespace(nums_dict=nd, batch_ptr=bp, token_chunk_offset_ptr=tp)
    ws_, ss_ = CONV_W.split(DIM, dim=0), CONV_STATE.split(DIM, dim=-2)
    return tuple(causal_conv1d_fn(x.transpose(0, 1), w, None, activation="silu", conv_states=s, has_initial_state=hs,
                                  cache_indices=SLOT, query_start_loc=qsl, metadata=meta).transpose(0, 1)
                 for x, w, s in zip(mixed.split(DIM, dim=-1), ws_, ss_))


def core(p, hs, init, ckpt_off=0, fin=FIN):
    """vLLM's prefill after in_proj for rows p -> the gated norm's rows [n, 12,288]."""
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
    return rms_norm_gated(out, g_st.view(n, H, D), NORM_W, None, "sigmoid", eps=EPS).reshape(n, DIM)


def set_states(conv0, rec0):
    CONV_STATE[1].copy_(conv0)
    REC_STATE[1].copy_(rec0)


def whole(pw, T, hs, conv0, rec0):
    set_states(conv0, rec0)
    o = core(pw[:T], hs, gather_initial_states(REC_STATE, SLOT, hs))
    return o, FIN.clone(), CONV_RAW[1].clone()


def split(pw, T, m, g, hs, conv0, rec0):
    """A on [0, m) with its checkpoint at m - g; B on [m - g, T) from it, its window from rows m - g - 3 .. m - g - 1."""
    set_states(conv0, rec0)
    oa = core(pw[:m], hs, gather_initial_states(REC_STATE, SLOT, hs), ckpt_off=m - g)
    m1 = CKPT.clone()
    CONV_STATE[1, :, :C3].copy_(pw[m - g - C3:m - g, :3 * DIM].to(CONV_DT).t())    # (the window columns only)
    REC_STATE[1].fill_(7.0)
    fin_b = torch.empty_like(FIN)
    ob = core(pw[m - g:T], HS1, m1, fin=fin_b)
    return oa, ob, fin_b, CONV_RAW[1].clone()


def compare(T, m, g, wo, wf, ww, oa, ob, fb, wb):
    bad = ((ob[g:] != wo[m:]).any(1)).nonzero().flatten().tolist()
    return dict(T=T, m=m, g=g, a=torch.equal(oa, wo[:m]), b=not bad, state=torch.equal(fb, wf), window=torch.equal(wb, ww),
                b_chunks=sorted({(i + g) // 64 for i in bad}), b_rows=len(bad))


def cuts(T):
    """Two multiples of 128 and two odd multiples of 64 nearest T / 2, each part at least 1,024 rows."""
    h = T / 2
    c128 = sorted(range(128, T, 128), key=lambda c: (abs(c - h), c))[:2]
    odd = sorted((c for c in range(64, T, 128)), key=lambda c: (abs(c - h), c))[:2]
    return sorted(c for c in set(c128 + odd) if c >= 1024 and T - c >= 1024)


if "matrix" in PARTS:
    for T, diag in [(t, False) for t in MATRIX_TS] + [(t, True) for t in DIAG_TS]:
        try:
            x = randn(T, HID).to(bf16)
            pw = mxfp4dg.linear(x, IN_Q, IN_S, N_IN)
            conv0 = randn(*CONV_STATE.shape[1:]).to(CONV_DT)
            rec0 = randn(H, D, D, scale=0.05)
            for hs, hl in ((HS1, 1), (HS0, 0)):
                wo, wf, ww = whole(pw, T, hs, conv0, rec0)
                for m in cuts(T):
                    for g in LEADS:
                        if m - g - C3 < 0:
                            continue
                        r = compare(T, m, g, wo, wf, ww, *split(pw, T, m, g, hs, conv0, rec0))
                        r.update(has=hl, diag=diag, m64=m // 64)
                        OUT["matrix"].append(r)
                        ok = r["a"] and r["b"] and r["state"] and r["window"]
                        if ok:
                            what = "EQUAL"
                        else:
                            bw = "equal" if r["b"] else f"DIFFER in B's chunks {r['b_chunks']} ({r['b_rows']} rows)"
                            what = (f"B's rows {bw}; A {'equal' if r['a'] else 'DIFFERS'}; state "
                                    f"{'equal' if r['state'] else 'DIFFERS'}; window "
                                    f"{'equal' if r['window'] else 'DIFFERS'}")
                        kind = ", on 128" if m % 128 == 0 else ""
                        print(f"SWEEP {CONV} T={T}{' (DIAG)' if diag else ''} cut={m} ({m // 64} x 64{kind}) lead={g} "
                              f"B from {(m - g) // 64} x 64, has={hl}: {what}", flush=True)
            del x, pw
            torch.cuda.empty_cache()
        except Exception as ex:  # noqa: BLE001
            traceback.print_exc()
            print(f"SWEEP {CONV} T={T}: ERROR {type(ex).__name__}: {ex}", flush=True)
    # the matrix by (size, lead): all of that size's cuts equal?
    for g in LEADS:
        row = []
        for T in MATRIX_TS + DIAG_TS:
            rs = [r for r in OUT["matrix"] if r["T"] == T and r["g"] == g]
            row.append(f"{T}:{'=' if rs and all(r['a'] and r['b'] and r['state'] and r['window'] for r in rs) else 'x'}"
                       f"[{''.join('=' if r['b'] else 'x' for r in rs if r['has'] == 1)}]")
        print(f"SWEEP {CONV} lead {g}: " + " ".join(row) + "  (size:all cuts equal?[each cut, a state before])",
              flush=True)

if "scan" in PARTS:
    xs = randn(SCAN_TO, HID).to(bf16)
    pws = mxfp4dg.linear(xs, IN_Q, IN_S, N_IN)           # (in_proj row by row: each piece takes its first T rows)
    conv0 = randn(*CONV_STATE.shape[1:]).to(CONV_DT)
    rec0 = randn(H, D, D, scale=0.05)
    res = {f"a{a}g{g}": {"pass": [], "fail": []} for a in ALIGNS for g in LEADS}
    for T in range(SCAN_FROM, SCAN_TO + 1, 64):
        try:
            wo, wf, ww = whole(pws, T, HS1, conv0, rec0)
            for a in ALIGNS:
                if T < 2 * a:
                    continue
                m = prows.kda_cut(T, a)
                for g in LEADS:
                    if m - g - C3 < 0 or m < 1024 or T - m < 1024:
                        continue
                    r = compare(T, m, g, wo, wf, ww, *split(pws, T, m, g, HS1, conv0, rec0))
                    ok = r["a"] and r["b"] and r["state"] and r["window"]
                    res[f"a{a}g{g}"]["pass" if ok else "fail"].append(T)
        except Exception as ex:  # noqa: BLE001
            traceback.print_exc()
            print(f"SCAN {CONV} T={T}: ERROR {type(ex).__name__}: {ex}", flush=True)
        if T % 2048 == 0:
            print(f"SCAN {CONV} through {T} rows ({time.time() - t_start:.0f} s)", flush=True)
    OUT["scan"] = res
    for k, v in res.items():
        n = len(v["pass"]) + len(v["fail"])
        print(f"SCAN {CONV} rule {k} (the cut on {k[1:k.index('g')]} rows nearest T / 2, lead {k[k.index('g') + 1:]}): "
              f"{len(v['pass'])} of {n} sizes equal; differ: {v['fail'][:40]}{' ...' if len(v['fail']) > 40 else ''}",
              flush=True)
with open(os.path.join(os.environ.get("OUTDIR", "/out"), f"sweep-{CONV}.json"), "w") as f:
    json.dump(OUT, f)
print(f"ROWS KDA SWEEP: DONE ({time.time() - t_start:.0f} s)", flush=True)
os._exit(0)
