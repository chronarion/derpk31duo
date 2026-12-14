"""K31_LS_SHARED_HALF (docs/shared-halves.md, design review 10 move 2): under the lockstep each station computes one of
Kimi K3.1's two shared experts for a lean decode call, from views of the layer's own weights (nothing is copied):

  the shared MLP           gate/up [12,288 x 7,168] (CUTLASS FP8 blockwise, fp6.py `fp8c`: rows 0-6,143 the gates,
                           6,144-12,287 the ups), SiTU, down [7,168 x 6,144] (W8A16, Marlin: w8a16.MarlinW)
  station e's expert       units U = [3,072 e, 3,072 (e + 1)): the gate rows U and the up rows 6,144 + U (two CUTLASS
                           launches: each output element is the whole GEMM's), SiTU on [gate | up], the down over
                           the inputs U (Marlin on a K slice of the packed weight: K tiles of 16 are its rows, the
                           128-wide scale groups its scale rows)
  the result               S_e [T, 7,168] BF16: the down's sum over this station's units only. The consumer adds the
                           two stations' halves with one float add (the same bits on both; not one station's)

Units shown on one GB300 by tests/test_shared_half_gpu.py (predictions 1-2 of docs/shared-halves.md).

With K31_SHARED_I8=1 (docs/shared-i8.md) the shared MLP's linears are int8 rows (w8i.I8W, fp6.py) and the station's
expert is two launches of duo/shi8.cu's kernel (HalfI8): gate + up + SiTU over the units' rows, then the down over the
units' inputs; no activation quantization, no float atomics, few enough blocks that the routing chain keeps SMs."""
import ctypes
import os

import torch

I_UNITS = 6144                          # the shared MLP's units (2 shared experts x 3,072)
U = I_UNITS // 2


def unit_range(rank: int, n_ranks: int = 2) -> tuple[int, int]:
    """Partition I_UNITS = 6144 (48 blocks of 128) across N = 2..8 ranks: returns (u0, u_len) for `rank`.
    b_r = 48 // N + (1 if r < 48 % N else 0), u0 = 128 * sum_{i<r} b_i, u_len = 128 * b_r.
    Every rank gets a multiple of 128 and at least 768 units."""
    nr, r = int(n_ranks), int(rank)
    if not 2 <= nr <= 8:
        raise ValueError(f"shhalf.unit_range: n_ranks={nr} out of range 2..8")
    if not 0 <= r < nr:
        raise ValueError(f"shhalf.unit_range: rank={r} out of range 0..{nr - 1}")
    blocks = I_UNITS // 128
    q, rem = divmod(blocks, nr)
    b_r = q + (1 if r < rem else 0)
    b0 = r * q + min(r, rem)
    return 128 * b0, 128 * b_r


class MarlinSlice:
    """Marlin on the K slice [k0, k1) of an FP8 MarlinW: the packed weight's rows k0 / 16 .. k1 / 16 and the scale
    rows k0 / 128 .. k1 / 128 (views), its own lock workspace (the half runs on a side stream beside other Marlins)."""

    def __init__(self, mw, k0: int, k1: int):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
        assert k0 % 128 == 0 and k1 % 128 == 0 and 0 <= k0 < k1 <= mw.K
        rows = mw.w.shape[0]
        assert rows * 16 == mw.K, f"Marlin's packed weight has {rows} rows for K {mw.K}: not one row per 16 of K"
        srows = mw.s.shape[0]
        assert srows * 128 == mw.K, f"Marlin's scales have {srows} rows for K {mw.K}: not one per 128 of K"
        self.w = mw.w[k0 // 16:k1 // 16]
        self.s = mw.s[k0 // 128:k1 // 128]
        self.N, self.K = mw.N, k1 - k0
        self.tid = mw.tid
        self.ws = marlin_make_workspace_new(mw.w.device, 4)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.stride(-1) != 1 or (x.shape[0] > 1 and x.stride(0) != x.shape[1]):
            x = x.contiguous()
        return torch.ops.vllm.marlin_gemm(a=x, b_q_weight=self.w, b_bias=None, b_scales=self.s, a_scales=None,
                                          global_scale=None, b_zeros=None, workspace=self.ws, b_q_type_id=self.tid,
                                          size_m=x.shape[0], size_n=self.N, size_k=self.K, use_atomic_add=False,
                                          use_fp32_reduce=True)


class Half:
    """Station e's shared expert of the layer's shared MLP `mlp` (views of its weights)."""

    def __init__(self, mlp, e: int, n_ranks: int = 2):
        self.u0, self.U = unit_range(e, n_ranks)
        self.n_ranks = int(n_ranks)
        c8 = getattr(mlp.gate_up_proj, "_k31_c8", None)
        if c8 is None:
            raise RuntimeError("K31_LS_SHARED_HALF needs the shared gate/up on CUTLASS FP8 (K31_DENSE_FMT "
                               "shared_experts.gate_up_proj:fp8c, as the fast profile has it)")
        wq, sw, N = c8
        if N != 2 * I_UNITS or wq.shape[0] != N:
            raise RuntimeError(f"K31_LS_SHARED_HALF: a shared gate/up of {N} rows (expected {2 * I_UNITS})")
        g0, u0 = self.u0, I_UNITS + self.u0
        self.wg, self.sg = wq[g0:g0 + self.U], sw[g0 // 128:(g0 + self.U) // 128]
        self.wu, self.su = wq[u0:u0 + self.U], sw[u0 // 128:(u0 + self.U) // 128]
        w8 = getattr(mlp.down_proj, "_k31_w8", None)
        if w8 is None or w8[1] is not None:
            raise RuntimeError("K31_LS_SHARED_HALF needs the shared down on Marlin W8A16 (K31_W8_MARLIN=1 and "
                               "K31_DENSE_FMT's *:w8a16, as the fast profile has them)")
        self.down = MarlinSlice(w8[0], self.u0, self.u0 + self.U)
        self.act = mlp.act_fn
        self.e = e

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        """S_e [T, 7,168] BF16 for the rows h [T, 7,168]."""
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        x2 = h.reshape(-1, h.shape[-1]).to(torch.bfloat16).contiguous()
        xq, sx = per_token_group_quant_fp8(x2, 128, column_major_scales=True, use_ue8m0=False)
        g = ops.cutlass_scaled_mm(xq, self.wg.t(), sx, self.sg.t(), torch.bfloat16)
        u = ops.cutlass_scaled_mm(xq, self.wu.t(), sx, self.su.t(), torch.bfloat16)
        z = self.act(torch.cat([g, u], dim=1))          # SiTU on [gate | up]: [T, 3,072]
        return self.down(z)


I8 = os.environ.get("K31_SHARED_I8", "0") == "1"
_LIB: dict = {}


def _cfg(name: str, default: str):
    """"W,C" -> (warps per block, blocks per 64-row group): duo/shi8.cu's shapes."""
    w, c = (int(v) for v in os.environ.get(name, default).split(","))
    return w, c


GU_CFG = _cfg("K31_SHARED_I8_GU", "16,2")        # the gate/up: 96 blocks of 512 threads
DN_CFG = _cfg("K31_SHARED_I8_DN", "16,1")        # the down: 112 blocks of 512 threads
PDL = int(os.environ.get("K31_SHARED_I8_PDL", "1"))   # the down launched as the gate/up's programmatic dependent
RING = os.environ.get("K31_SHARED_I8_RING", "0") == "1"   # the down's last block sends the rows to the peer itself
# the MoE call's MegaMoE waits for the gate/up's end: the down, its programmatic dependent, then has its SMs before
# MegaMoE takes every one (L13c: with the routing front MegaMoE was placed first, and the whole half ran after it)
WAIT = os.environ.get("K31_SHARED_I8_WAIT", "0") == "1"
UNIT_B = 2048                                    # bytes per (64-row group, 32-input k-block) of w8i's packed codes


class ShSend(ctypes.Structure):
    """duo/shi8.cu's ShArgs::Send: the down's message to the peer (lockstep.py shared_half; K31_SHARED_I8_RING)."""
    _fields_ = [("slot", ctypes.c_void_p), ("bell", ctypes.c_void_p), ("ringst", ctypes.c_void_p),
                ("plan", ctypes.c_void_p), ("seq_ctr", ctypes.c_void_p), ("cnt", ctypes.c_void_p),
                ("status", ctypes.c_void_p), ("dst_base", ctypes.c_uint64), ("timeout_ns", ctypes.c_uint64),
                ("src_off", ctypes.c_uint32), ("ring_k", ctypes.c_uint32), ("tag", ctypes.c_uint32),
                ("f32", ctypes.c_uint32)]


assert ctypes.sizeof(ShSend) == 88


def _lib():
    if "l" not in _LIB:
        l = ctypes.CDLL(os.environ.get("K31_DUO_SHI8", "/duo/libshi8.so"))
        V, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        l.shi8_gu.argtypes = [V, V, V, V, V, I, V, V, I, I, I, F, F, I, I, I]
        l.shi8_dn.argtypes = [V, V, V, I, V, V, I, I, I, I, I, I]
        if hasattr(l, "shi8_dn_send"):
            l.shi8_dn_send.argtypes = [V, V, V, I, V, V, I, I, I, I, I, I, V]
        _LIB["l"] = l
    return _LIB["l"]


class HalfI8:
    """Station e's shared expert of the layer's shared MLP `mlp`, whose linears are w8i.I8W int8 rows (read in place)."""

    def __init__(self, mlp, e: int, n_ranks: int = 2):
        self.u0, self.U = unit_range(e, n_ranks)
        self.n_ranks = int(n_ranks)
        g, d = (getattr(getattr(mlp, n), "_k31_i8", None) for n in ("gate_up_proj", "down_proj"))
        if g is None or d is None:
            raise RuntimeError("K31_SHARED_I8: the shared experts' linears are not int8 rows (fp6.py's w8i format)")
        g, d = g[0], d[0]
        if (g.N, g.spw, d.K, d.N, d.spw) != (2 * I_UNITS, 4, I_UNITS, g.K, 4):
            raise RuntimeError(f"K31_SHARED_I8: a shared MLP of {g.N} x {g.K} (spw {g.spw}) and {d.N} x {d.K} "
                               f"(spw {d.spw})")
        self.w = (g, d)                                                        # (kept: the pointers below are theirs)
        self.H, self.kg, self.kd = g.K, g.K // 32, d.K // 32
        grp = self.kg * UNIT_B                                                 # bytes of one 64-row group's codes
        q, s = g.q.data_ptr(), g.s.data_ptr()
        self.wg, self.sg = q + (self.u0 // 64) * grp, s + 4 * self.u0
        self.wu, self.su = q + ((I_UNITS + self.u0) // 64) * grp, s + 4 * (I_UNITS + self.u0)
        self.wd, self.sd = d.q.data_ptr() + (self.u0 // 32) * UNIT_B, d.s.data_ptr()   # its k-blocks in group 0
        act = mlp.act_fn
        self.beta = float(act.beta)
        self.lbeta = float(act.linear_beta) if act.linear_beta else -1.0
        self.e = e

    sends = RING
    gu_ev = None                                     # K31_SHARED_I8_WAIT: the last call's gate/up, done

    def __call__(self, h: torch.Tensor, pdl: int = None, send: ShSend = None) -> torch.Tensor:
        """S_e [T, 7,168] BF16 for the rows h [T, 7,168] (T <= 8). send: the down also sends them to the peer."""
        x = h.reshape(-1, self.H).to(torch.bfloat16).contiguous()
        T = x.shape[0]
        act = torch.empty((T, self.U), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((T, self.H), dtype=torch.bfloat16, device=x.device)
        st = torch.cuda.current_stream().cuda_stream
        l = _lib()
        rc = l.shi8_gu(st, self.wg, self.sg, self.wu, self.su, self.kg, x.data_ptr(), act.data_ptr(), T, self.U, self.H,
                       self.beta, self.lbeta, GU_CFG[0], GU_CFG[1], 0)
        if WAIT:                                               # (MegaMoE waits for this: hook.py)
            self.gu_ev = torch.cuda.Event()
            self.gu_ev.record(torch.cuda.current_stream())
        a = (st, self.wd, self.sd, self.kd, act.data_ptr(), y.data_ptr(), T, self.H, self.U, DN_CFG[0], DN_CFG[1],
             PDL if pdl is None else pdl)
        rc = rc or (l.shi8_dn(*a) if send is None else l.shi8_dn_send(*a, ctypes.addressof(send)))
        if rc:
            raise RuntimeError(f"K31_SHARED_I8: launch failed ({rc})")
        return y


class HalfMany(HalfI8):
    """HalfI8 for a decode batch of 9 - 24 rows (K31_LS_MANY_HALF): the same two kernels with two or three tiles of 8 rows,
    each tile's sums those of a call of its 8 rows alone (bit for bit, at the same kernel shapes). Its own shapes:
    K31_SHARED_MANY_GU / _DN (warps, blocks per 64-row group)."""
    MAXT = 24
    gu_cfg = _cfg("K31_SHARED_MANY_GU", "16,2")
    dn_cfg = _cfg("K31_SHARED_MANY_DN", "16,1")

    def __call__(self, h: torch.Tensor, pdl: int = None, send: ShSend = None) -> torch.Tensor:
        x = h.reshape(-1, self.H).to(torch.bfloat16).contiguous()
        T = x.shape[0]
        if not 1 <= T <= self.MAXT:
            raise RuntimeError(f"K31_LS_MANY_HALF: {T} rows (at most {self.MAXT})")
        act = torch.empty((T, self.U), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((T, self.H), dtype=torch.bfloat16, device=x.device)
        st = torch.cuda.current_stream().cuda_stream
        l = _lib()
        rc = l.shi8_gu(st, self.wg, self.sg, self.wu, self.su, self.kg, x.data_ptr(), act.data_ptr(), T, self.U, self.H,
                       self.beta, self.lbeta, self.gu_cfg[0], self.gu_cfg[1], 0)
        a = (st, self.wd, self.sd, self.kd, act.data_ptr(), y.data_ptr(), T, self.H, self.U, self.dn_cfg[0], self.dn_cfg[1],
             PDL if pdl is None else pdl)
        rc = rc or (l.shi8_dn(*a) if send is None else l.shi8_dn_send(*a, ctypes.addressof(send)))
        if rc:
            raise RuntimeError(f"K31_LS_MANY_HALF: launch failed ({rc}; {T} rows, shapes {self.gu_cfg} / {self.dn_cfg})")
        return y


class HalfTC:
    """HalfI8's shared expert for a decode batch of 9-32 rows, on the tensor cores (i8tc.py; K31_LS_MANY_HALF)."""

    def __init__(self, mlp, e: int, n_ranks: int = 2):
        self.u0, self.U = unit_range(e, n_ranks)
        self.n_ranks = int(n_ranks)
        g, d = (getattr(getattr(mlp, n), "_k31_i8", None) for n in ("gate_up_proj", "down_proj"))
        if g is None or d is None:
            raise RuntimeError("K31_LS_MANY_HALF: the shared experts' linears are not int8 rows (K31_SHARED_I8=1)")
        self.g, self.d = g[0], d[0]
        self.beta = float(mlp.act_fn.beta)
        self.lbeta = float(mlp.act_fn.linear_beta) if mlp.act_fn.linear_beta else -1.0
        self.e = e

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        """S_e [T, 7,168] BF16 for the rows h [T, 7,168]."""
        from . import i8tc
        x = h.reshape(-1, self.g.K).to(torch.bfloat16).contiguous()
        act = torch.empty((x.shape[0], self.U), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((x.shape[0], self.d.N), dtype=torch.bfloat16, device=x.device)
        i8tc.gate_up(x, self.g, act, self.u0, I_UNITS + self.u0, self.U, self.beta, self.lbeta)
        i8tc.inputs(act, self.d, y, self.u0)
        return y


def make(mlp, e: int, n_ranks: int = 2):
    """The station's share of this layer's shared MLP, in the form its weights are in (int8 rows or FP8)."""
    return HalfI8(mlp, e, n_ranks) if I8 else Half(mlp, e, n_ranks)
