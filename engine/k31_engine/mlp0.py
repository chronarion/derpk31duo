"""K31_LS_MLP0=1 (docs/mlp0.md): the target's only dense MLP, its first layer's, by halves in the lockstep's decode calls: each
station computes half of its 33,792 units from the int8 rows in place (duo/shi8.cu: gate, up and SiTU in one kernel, the
down over its columns in another) into vsplit.py's send slot; the halves' sums cross and both stations add the two.

K31_LS_DRAFT_MLP=1 (docs/mlp0.md): the same for the MLPs of the drafter's five layers (14,336 units, the same kernels: the
drafter's SiLU is the SiTU of an unbounded gate), an exchange a layer: FP32 sums, sent by the down's last block, rounded to BF16
once after the two are added.

Calls of up to 8 rows, in a captured graph or while the lockstep serves; any other call runs the whole MLP (fp6.py keeps its
two linears as int8 rows). Both stations take the same path, for it depends on the call's shape alone."""
import ctypes
import os
import sys

import torch

GU_CFG = tuple(int(v) for v in os.environ.get("K31_LS_MLP0_GU", "8,1").split(","))     # warps per block, blocks per group
DN_CFG = tuple(int(v) for v in os.environ.get("K31_LS_MLP0_DN", "8,4").split(","))
MAXT = 8                                             # rows
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


class Half:
    """Station e's half of the MLP whose gate/up [2 units, H] and down [H, units] are int8 rows g, d (w8i.I8W)."""

    def __init__(self, g, d, beta: float, linear_beta, e: int):
        self.H, units = g.K, g.N // 2
        U = self.U = units // 2
        if g.spw != 4 or d.spw != 4 or (d.N, d.K) != (g.K, units) or U % 64 or U % 32 or e not in (0, 1):
            raise RuntimeError(f"K31_LS_MLP0: an MLP of {g.N} x {g.K} and {d.N} x {d.K}, strips {g.spw} and {d.spw}")
        self.w, self.e = (g, d), e                   # (kept: the pointers below are theirs)
        self.kg, self.kd = g.K // 32, d.K // 32
        grp = self.kg * 2048                         # bytes of a 64-row group's codes
        q, s = g.q.data_ptr(), g.s.data_ptr()
        self.wg, self.sg = q + e * U // 64 * grp, s + 4 * e * U
        self.wu, self.su = q + (units + e * U) // 64 * grp, s + 4 * (units + e * U)
        self.wd, self.sd = d.q.data_ptr() + e * U // 32 * 2048, d.s.data_ptr()      # its columns' first block of group 0
        self.beta, self.lbeta = float(beta), float(linear_beta) if linear_beta else -1.0

    def __call__(self, x, out) -> None:
        """out [T, H] BF16: this station's share of the MLP of x [T, H] BF16."""
        from . import shhalf
        T, so, st = x.shape[0], shhalf._lib(), torch.cuda.current_stream().cuda_stream
        act = torch.empty((T, self.U), dtype=torch.bfloat16, device=x.device)
        rc = self._gate_up(x, act) or so.shi8_dn(st, self.wd, self.sd, self.kd, act.data_ptr(), out.data_ptr(), T, self.H, self.U,
                                                 DN_CFG[0], DN_CFG[1], 0)
        if rc:
            raise RuntimeError(f"K31_LS_MLP0: a kernel failed to launch ({rc})")

    def send(self, x, msg) -> None:
        """This station's share of x's MLP, FP32, into the slot of msg (shhalf.ShSend), and on its way."""
        from . import shhalf
        T, so, st = x.shape[0], shhalf._lib(), torch.cuda.current_stream().cuda_stream
        act = torch.empty((T, self.U), dtype=torch.bfloat16, device=x.device)
        rc = self._gate_up(x, act) or so.shi8_dn_send(st, self.wd, self.sd, self.kd, act.data_ptr(), None, T, self.H, self.U,
                                                      DN_CFG[0], DN_CFG[1], 0, ctypes.addressof(msg))
        if rc:
            raise RuntimeError(f"K31_LS_DRAFT_MLP: a kernel failed to launch ({rc})")

    def _gate_up(self, x, act) -> int:
        from . import shhalf
        so, st = shhalf._lib(), torch.cuda.current_stream().cuda_stream
        return so.shi8_gu(st, self.wg, self.sg, self.wu, self.su, self.kg, x.data_ptr(), act.data_ptr(), x.shape[0], self.U,
                          self.H, self.beta, self.lbeta, GU_CFG[0], GU_CFG[1], 0)


def _halved(mlp, half, vs, tag, whole, f32=False):
    """mlp.forward by halves over the wire's tag, `whole` for the calls it does not take. f32: K31_LS_DRAFT_MLP's message."""
    def forward(x):
        from . import duomode                            # (K31_DUO_MODES HOME and its graphs: this station alone)
        if x.dim() != 2 or not 1 <= x.shape[0] <= MAXT or x.dtype != torch.bfloat16 or not duomode.lock_now() or \
                not (torch.cuda.is_current_stream_capturing() or getattr(vs.ls, "serving", True)):
            return whole(x)
        x = x.contiguous()
        out = torch.empty_like(x)
        if f32:
            half.send(x, vs.wire.l_send(x.shape[0], half.H, tag))
            vs.wire.l_sum(x.shape[0], half.H, out, tag)
            return out
        mine = vs.wire.m_slot(x.shape[0], half.H, x.device, tag)
        half(x, mine)
        vs.wire.m_exchange(x.shape[0], mine, out, tag)
        return out
    mlp.forward = forward


def bind_draft(model, vs) -> None:
    """K31_LS_DRAFT_MLP: the drafter's layers (its linears are w8i.I8W copies by now), before any graph capture."""
    from . import vsplit
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or len(layers) > len(vsplit.TAG_L):
        raise RuntimeError("K31_LS_DRAFT_MLP: no drafter of up to five layers")
    halves = []
    for x in layers:
        g, d = (getattr(getattr(x.mlp, n, None), "_k31_w8d", (None,))[0] for n in ("gate_up_proj", "down_proj"))
        if type(g).__name__ != "I8W" or type(d).__name__ != "I8W" or type(x.mlp.act_fn).__name__ not in ("SiluAndMul", "Act"):
            raise RuntimeError("K31_LS_DRAFT_MLP: the drafter's MLPs are not int8 rows with a SiLU between them")
        halves.append(Half(g, d, 1e6, None, vs.me))            # (1e6 tanh(g / 1e6) is g)
    for x, half, tag in zip(layers, halves, vsplit.TAG_L):
        _halved(x.mlp, half, vs, tag, x.mlp.forward, f32=True)
    _LOG(f"K31_LS_DRAFT_MLP: the drafter's {len(halves)} MLPs by halves in decode calls: this station's {halves[0].U} of "
         f"{2 * halves[0].U} units")


def bind(model, vs) -> None:
    """runner.load_model, after the VSplit `vs` (its wire) is there, before any graph capture."""
    layers = getattr(getattr(getattr(model, "language_model", model), "model", None), "layers", None)
    mlp = getattr(layers[0], "mlp", None) if layers is not None else None
    g, d = (getattr(getattr(mlp, n, None), "_k31_i8", None) for n in ("gate_up_proj", "down_proj"))
    if g is None or d is None or type(getattr(mlp, "act_fn", None)).__name__ != "SituAndMul":
        raise RuntimeError("K31_LS_MLP0: the first layer's MLP is not int8 rows with a SiTU between them")
    half = Half(g[0], d[0], mlp.act_fn.beta, mlp.act_fn.linear_beta, vs.me)
    from . import vsplit
    _halved(mlp, half, vs, vsplit.TAG_M, mlp.forward)
    _LOG(f"K31_LS_MLP0: the dense layer's MLP by halves in decode calls: this station's {half.U} of {2 * half.U} units, "
         f"int8, up to {MAXT} rows")
