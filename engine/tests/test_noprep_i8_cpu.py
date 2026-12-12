"""CPU check of K31_MEGAMOE_NOPREP's int8 latent down (round 7), no GPU: noprep._static admits a layer whose latent
down is the int8 GEMV (w8i.I8W, 3584 x 7168, SPW 4) only when the library has dense_i8_rows_mx; begin() refuses calls of
more than 8 rows for it; latent_down() calls dense_i8_rows_mx with the layer's codes, scales and SPW, writes MegaMoE's
x / x_sf views and marks the call's x half done; the W8A16 path is unchanged (linear_mx); a layer on another format is
refused with a reason. Stand-ins for the MoE module, the library and the symmetric buffer views.
  python3 tests/test_noprep_i8_cpu.py      (in the image: torch on CPU)"""
import os
import sys
import types

os.environ["K31_MEGAMOE_NOPREP"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import noprep, w8i  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


CALLS = []


class FakeLib:
    def dense_i8_rows_mx(self, x, q, s, y, xq, xsf, spw):
        CALLS.append(("mx", tuple(x.shape), q.data_ptr(), s.data_ptr(), tuple(y.shape), xq.data_ptr(), xsf.data_ptr(), spw))
        y.fill_(1.5)
        xq.view(torch.uint8)[:x.shape[0]].fill_(7)
        xsf[:x.shape[0]].fill_(9)


class FakeLibOld:                                    # a k31i8.so without the MX entry point
    pass


def moe_with(down):
    fmt = types.SimpleNamespace(kernel="fp8_fp4_mega_moe", name="mxfp4",
                                hidden_quant=types.SimpleNamespace(dtype=torch.float8_e4m3fn,
                                                                   scale=types.SimpleNamespace(
                                                                       group_shape=types.SimpleNamespace(col=32),
                                                                       dtype=torch.uint8)))
    experts = types.SimpleNamespace(weight_format=fmt, has_fused_shared_experts=False, shared_spec=None, hidden_size=3584,
                                    top_k=16, capture_fn=None,
                                    eplb_state=types.SimpleNamespace(logical_to_physical_map=None),
                                    _k31=types.SimpleNamespace(row_map=torch.zeros(4), strong=3, idx=7))
    return types.SimpleNamespace(experts=experts, routed_expert_down_proj=down)


iw = types.SimpleNamespace(K=7168, spw=4, q=torch.zeros(3584 * 7168 // 64, dtype=torch.uint8), s=torch.zeros(3584))
down_i8 = types.SimpleNamespace(bias=None, _k31_i8=(iw, 3584))
w8i._LIB["m"] = FakeLib()
check("int8 latent down with dense_i8_rows_mx: eligible", noprep._static(moe_with(down_i8), None) == "",
      repr(noprep._static(moe_with(down_i8), None)))
w8i._LIB["m"] = FakeLibOld()
r = noprep._static(moe_with(down_i8), None)
check("int8 latent down without dense_i8_rows_mx: refused with a reason", "dense_i8_rows_mx" in r, repr(r))
w8i._LIB["m"] = FakeLib()
iw2 = types.SimpleNamespace(K=7168, spw=1, q=iw.q, s=iw.s)
r = noprep._static(moe_with(types.SimpleNamespace(bias=None, _k31_i8=(iw2, 3584))), None)
check("int8 latent down at SPW 1: refused", r != "", repr(r))
r = noprep._static(moe_with(types.SimpleNamespace(bias=None, _k31_c8=object())), None)
check("CUTLASS FP8 latent down: refused", r != "" and "int8" in r, repr(r))
# latent_down: the MX entry point with the layer's operands, the call's views, x half marked
xq = torch.zeros(16, 3584, dtype=torch.float8_e4m3fn)
xsf = torch.zeros(16, 28, dtype=torch.int32)
noprep._CALL.update(idx=7, T=5, x=False, index=False, plan=None, pad=None,
                    views=(xq, xsf, torch.zeros(16, 16, dtype=torch.int64), torch.zeros(16, 16)))
h = torch.randn(5, 7168).to(torch.bfloat16)
CALLS.clear()
y = noprep.latent_down(moe_with(down_i8), h)
ok = len(CALLS) == 1 and CALLS[0][0] == "mx" and CALLS[0][1] == (5, 7168) and CALLS[0][2] == iw.q.data_ptr() and \
    CALLS[0][3] == iw.s.data_ptr() and CALLS[0][4] == (5, 3584) and CALLS[0][5] == xq.data_ptr() and \
    CALLS[0][6] == xsf.data_ptr() and CALLS[0][7] == 4
check("latent_down: dense_i8_rows_mx on the layer's codes / scales / SPW into the call's views", ok, str(CALLS))
check("latent_down: bf16 [5, 3584] out, x half marked, the views written",
      tuple(y.shape) == (5, 3584) and y.dtype == torch.bfloat16 and noprep._CALL["x"] is True and
      int(xq.view(torch.uint8)[:5].min()) == 7 and int(xsf[:5].min()) == 9)
print(f"NOPREP I8 CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
