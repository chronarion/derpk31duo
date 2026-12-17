"""K31_COMMIT_CAP=P (docs/between-forwards.md, item 1): RecoverSSM's Triton KDA state commit on at most P programs per
(value block, request) instead of one per (layer, head), each program looping over the layer-head tiles P apart.

The stock launch (vllm/models/kimi_k3/nvidia/ops/recoverssm.py, KDARecoverSSMCommitContext.commit) is 4 x 6,624
programs: they fill every SM until the last wave drains, so the drafter, which K31_COMMIT_SIDE meant to run beside the
commit, waits ~340 us per step for it (FC3's k2 trace: 3% of the commit's time has any other kernel beside it). With a
capped grid the commit holds a few SMs for longer and the drafter's kernels take the rest.

The capped kernel is the image's _commit_kda_state_kernel, rewritten from its own source text at import (make_source):
the per-request prologue (its early returns) as it is, then the per-tile body inside
`for pid_lh in range(tl.program_id(2), NUM_LH, tl.num_programs(2))`. Every tile is computed by one program with the same
code and the same loads, so the committed states should be the stock ones bit for bit (tests/test_commit_cap_cpu.py
checks the rewrite and runs both in Triton's interpreter; tests/bench_commit_overlap.py checks the bits on the GPU and
times the overlap). With K31_COMMIT_F32 the CuTe commit runs instead and this does nothing (said in the log).

K31_COMMIT_CONV_CAP=P (default 1 with K31_COMMIT_CAP; 0: the stock launch; docs/between-streams.md, item 4): the same for
the commit's other wide kernel, the convolution states' compaction (_compact_conv_state_kernel, 144 x 69 programs: 20 us
of every SM, in which the drafter's input preparation waits): at most P programs per 256 channels and request, looping
over the layers.

K31_COMMIT_HEADS (default 1; used only with K31_LS_KDA_HEADS=1): where the lockstep splits the KDA layers' decode by heads
(kdaheads.py), a station's commit folds its own 48 heads only. The other heads' states are stale there and never read.
Half the programs, half the memory traffic."""
import inspect
import os
import re
import sys

CAP = int(os.environ.get("K31_COMMIT_CAP", "0") or 0)
CONV_CAP = int(os.environ.get("K31_COMMIT_CONV_CAP", "1" if CAP > 0 else "0") or 0)
HEADS = os.environ.get("K31_COMMIT_HEADS", "1") == "1"
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"kernel": None, "conv": None, "n": 0, "n_conv": 0}
STOCK_NAME = "_commit_kda_state_kernel"
CAPPED_NAME = "_commit_kda_state_capped"
CONV_STOCK = "_compact_conv_state_kernel"
CONV_CAPPED = "_compact_conv_state_capped"
SECTIONS = 3                                         # the convolution's channels: q's, k's and v's, every head of each


def make_source(stock_src: str) -> str:
    """The capped kernel's source from the stock kernel's (decorator included): renamed, NUM_LH added after the last
    parameter, the per-tile body (from the first per-layer load on) moved into the loop over pid_lh."""
    s = stock_src
    assert s.count(f"def {STOCK_NAME}(") == 1, "the stock commit kernel's definition"
    s = s.replace(f"def {STOCK_NAME}(", f"def {CAPPED_NAME}(")
    head_end = "    ALIGN_MODE: tl.constexpr,\n):\n"
    assert s.count(head_end) == 1, "the stock kernel's last parameter"
    s = s.replace(head_end, "    ALIGN_MODE: tl.constexpr,\n    NUM_LH,\n    H0: tl.constexpr,\n    NH: tl.constexpr,\n):\n")
    ids = ("    pid_lh = tl.program_id(2)\n"
           "    pid_l = pid_lh // NUM_HEADS\n"
           "    pid_h = pid_lh % NUM_HEADS\n")
    assert s.count(ids) == 1, "the stock kernel's layer-head program id"
    s = s.replace(ids, "")
    tile = "    state_base_addr = tl.load(state_base_addrs_ptr + pid_l)\n"
    assert s.count(tile) == 1, "the stock kernel's first per-layer load"
    pre, body = s.split(tile)
    body = tile + body
    lines = body.rstrip("\n").split("\n")
    assert all(ln == "" or ln.startswith("    ") for ln in lines), "the body is the function's"
    assert "return" not in body, "no early return inside the per-tile body"
    loop = ("    for pid_lh in range(tl.program_id(2), NUM_LH, tl.num_programs(2)):\n"
            "        pid_l = pid_lh // NH\n"
            "        pid_h = H0 + pid_lh % NH\n")
    return pre + loop + "\n".join(("    " + ln) if ln else ln for ln in lines) + "\n"


def make_conv_source(stock_src: str) -> str:
    """The capped compaction's source from the stock one's: renamed, the per-layer body (from the first per-layer load
    on) in a loop over the layers, the channel block of a station's own heads (OWN of every SPAN blocks, from BASE)."""
    s = stock_src
    assert s.count(f"def {CONV_STOCK}(") == 1, "the stock compaction's definition"
    s = s.replace(f"def {CONV_STOCK}(", f"def {CONV_CAPPED}(")
    head_end = "    ALIGN_MODE: tl.constexpr,\n):\n"
    assert s.count(head_end) == 1, "the stock compaction's last parameter"
    s = s.replace(head_end, "    ALIGN_MODE: tl.constexpr,\n    NUM_L,\n    OWN: tl.constexpr,\n    SPAN: tl.constexpr,\n"
                            "    BASE: tl.constexpr,\n):\n")
    for name in ("pid_d = tl.program_id(0)", "pid_l = tl.program_id(2)"):
        assert s.count(f"    {name}\n") == 1, name
    s = s.replace("    pid_d = tl.program_id(0)\n",
                  "    pid_d = (tl.program_id(0) // OWN) * SPAN + BASE + tl.program_id(0) % OWN\n")
    s = s.replace("    pid_l = tl.program_id(2)\n", "")
    tile = "    base_addr = tl.load(conv_state_base_addrs_ptr + pid_l)\n"
    assert s.count(tile) == 1, "the stock compaction's first per-layer load"
    pre, body = s.split(tile)
    lines = (tile + body).rstrip("\n").split("\n")
    assert all(ln == "" or ln.startswith("    ") for ln in lines), "the body is the function's"
    assert "return" not in tile + body, "no early return inside the per-layer body"
    loop = "    for pid_l in range(tl.program_id(2), NUM_L, tl.num_programs(2)):\n"
    return pre + loop + "\n".join(("    " + ln) if ln else ln for ln in lines) + "\n"


def _compiled(module, stock_name: str, name: str, make):
    """A rewritten kernel, compiled from the module's stock one (the same globals: _kda_gate, tl, triton). The source
    is registered in linecache under its own file name, so Triton's JIT (inspect.getsource) reads it like a file's."""
    import linecache
    stock = getattr(module, stock_name)
    src = make(inspect.getsource(stock.fn if hasattr(stock, "fn") else stock))
    fname = f"<k31_engine.commitcap {name}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = dict(module.__dict__)
    exec(compile(src, fname, "exec"), ns)     # noqa: S102 (our rewrite of the image's own kernel, see make_source)
    return ns[name]


def build(module):
    """The capped commit kernel."""
    if _S["kernel"] is None:
        _S["kernel"] = _compiled(module, STOCK_NAME, CAPPED_NAME, make_source)
    return _S["kernel"]


def build_conv(module):
    """The capped compaction."""
    if _S["conv"] is None:
        _S["conv"] = _compiled(module, CONV_STOCK, CONV_CAPPED, make_conv_source)
    return _S["conv"]


def own_heads(heads: int) -> tuple:
    """(first head, heads) a station's commit folds: all, or its own half where decode runs by heads."""
    if HEADS and os.environ.get("K31_LS_KDA_HEADS", "0") == "1":
        try:
            from . import kdaheads
        except ImportError:                                   # (a tree without the split)
            return 0, heads
        ls = kdaheads.lockstep_live()
        if ls is not None:
            if hasattr(kdaheads, "head_range"):
                return kdaheads.head_range(ls.me, getattr(ls, "n_ranks", 2))
            return ls.me * kdaheads.NH, kdaheads.NH
    return 0, heads


class _CappedLaunch:
    """Stands in for the stock kernel object in the module: `kernel[grid](...)` launches the capped kernel."""

    def __init__(self, kernel, cap):
        self.kernel, self.cap = kernel, cap

    def __getitem__(self, grid):
        g0, g1, g2 = grid

        def launch(*args, **kw):
            heads = kw["NUM_HEADS"]
            h0, nh = own_heads(heads)
            tiles = g2 // heads * nh
            _S["n"] += 1
            if _S["n"] in (1, 1000):
                _LOG(f"K31_COMMIT_CAP: the KDA commit on {g0} x {g1} x {min(tiles, self.cap)} programs ({tiles} "
                     f"layer-head tiles, heads {h0}-{h0 + nh - 1}; {_S['n']} commits)")
            return self.kernel[(g0, g1, min(tiles, self.cap))](*args, NUM_LH=tiles, H0=h0, NH=nh, **kw)
        return launch


class _CappedConv:
    """Stands in for the stock compaction: at most `cap` programs per channel block and request, each looping over
    the layers; the station's own heads' channels only, where its commit folds only those."""

    def __init__(self, kernel, cap, heads):
        self.kernel, self.cap, self.heads = kernel, cap, heads

    def __getitem__(self, grid):
        g0, g1, g2 = grid

        def launch(*args, **kw):
            h0, nh = own_heads(self.heads())
            span = own = g0
            base, programs = 0, g0
            if nh != self.heads():                             # q's, k's and v's channels: head h of each from h * span
                assert g0 % SECTIONS == 0 and g0 // SECTIONS * nh % self.heads() == 0, (g0, nh)
                span = g0 // SECTIONS
                own, base = span * nh // self.heads(), span * h0 // self.heads()
                programs = own * SECTIONS
            _S["n_conv"] += 1
            if _S["n_conv"] == 1:
                _LOG(f"K31_COMMIT_CONV_CAP: the convolution states' compaction on {programs} x {g1} x "
                     f"{min(g2, self.cap)} programs ({g0} x {g1} x {g2} stock)")
            return self.kernel[(programs, g1, min(g2, self.cap))](*args, NUM_L=g2, OWN=own, SPAN=span, BASE=base, **kw)
        return launch


def patch(module) -> None:
    """module: vllm.models.kimi_k3.nvidia.ops.recoverssm."""
    if CAP <= 0 or getattr(module, "_k31_cc", False):
        return
    if os.environ.get("K31_COMMIT_F32", "0") == "1":
        _LOG("K31_COMMIT_CAP: K31_COMMIT_F32 serves the CuTe commit; the Triton commit's cap does nothing")
        return
    setattr(module, STOCK_NAME, _CappedLaunch(build(module), CAP))
    said = f"K31_COMMIT_CAP: RecoverSSM's KDA commit on at most {CAP} programs per value block and request"
    if CONV_CAP > 0:
        seen = {}
        ctx = getattr(module, "KDARecoverSSMCommitContext", None)
        if ctx is not None:                                    # the heads of the states being committed
            orig = ctx.commit

            def commit(self, *a, _orig=orig, **kw):
                seen["heads"] = int(self.checkpoints[0].shape[1])
                return _orig(self, *a, **kw)
            ctx.commit = commit
        setattr(module, CONV_STOCK, _CappedConv(build_conv(module), CONV_CAP, lambda: seen.get("heads", 96)))
        said += f", its convolution compaction on at most {CONV_CAP} per 256 channels"
    module._k31_cc = True
    _LOG(said)
