"""CPU check of K31_COMMIT_F32 (commitf32.py; round 7, item 3), no GPU: with stand-ins for vLLM's ops.recoverssm module
(KDARecoverSSMCommitContext.create, cute_recoverssm_commit) and for the image's KdaCommitF32 module (supported,
compile_commit_f32, commit_f32): (1) a Triton context whose checkpoints KdaCommitF32 supports is marked, its backend
becomes "cute" and the kernel is compiled for the plain and the align mode before serving; (2) the module's
cute_recoverssm_commit sends a marked context to commit_f32 with the call's arguments, and any other context to vLLM's
own CuTe commit; (3) an unsupported checkpoint, a context created for vLLM's own CuTe backend, and an image without the
module leave the context as created (Triton or CuTe), compile nothing, and say why.
  python3 tests/test_commit_f32_cpu.py      (in the image: torch on CPU)"""
import io
import os
import sys
import types
from contextlib import redirect_stderr

os.environ["K31_COMMIT_F32"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import commitf32  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


CALLS = []
SUPPORTED = [True]
SDEC = types.ModuleType("vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.commit")
SDEC.supported = lambda state, lb: (CALLS.append(("supported", tuple(state.shape), lb)), SUPPORTED[0])[1]
SDEC.compile_commit_f32 = lambda state, window, params, align: CALLS.append(("compile", window, params, align))
SDEC.commit_f32 = lambda context, si, batch, align, record_rows=None: CALLS.append(("f32", id(context), id(si), batch,
                                                                                   align))
PKG = types.ModuleType("vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda")
PKG.commit = SDEC
sys.modules[PKG.__name__] = PKG
sys.modules[SDEC.__name__] = SDEC


class KDARecoverSSMCommitContext:
    def __init__(self, backend):
        self.backend = backend
        self.checkpoints = (torch.zeros(3, 96, 128, 128),)
        self.lower_bound = -5.0
        self.A_log = torch.zeros(2, 96)

    @classmethod
    def create(cls, layers, *, spec_query_len, max_num_reqs, backend="triton"):
        CALLS.append(("create", len(layers), spec_query_len, max_num_reqs, backend))
        return cls(backend)


def vllm_cute(context, state_indices, batch, align):
    CALLS.append(("vllm-cute", id(context), batch, align))


ops = types.SimpleNamespace(KDARecoverSSMCommitContext=KDARecoverSSMCommitContext, cute_recoverssm_commit=vllm_cute)
err = io.StringIO()
with redirect_stderr(err):
    commitf32.patch(ops)
    commitf32.patch(ops)                         # a second patch() changes nothing
CALLS.clear()
with redirect_stderr(err):
    ctx = ops.KDARecoverSSMCommitContext.create([1, 2], spec_query_len=5, max_num_reqs=4, backend="triton")
check("supported Triton context: created as vLLM does, marked, backend cute, compiled for both modes",
      ctx.backend == "cute" and getattr(ctx, "_k31_f32", False)
      and CALLS == [("create", 2, 5, 4, "triton"), ("supported", (3, 96, 128, 128), -5.0),
                    ("compile", 5, torch.float32, False), ("compile", 5, torch.float32, True)], str(CALLS))
CALLS.clear()
si = torch.zeros(4, dtype=torch.int32)
ops.cute_recoverssm_commit(ctx, si, 1, align=True)
check("a marked context's commit: commit_f32 with the call's arguments", CALLS == [("f32", id(ctx), id(si), 1, True)],
      str(CALLS))
CALLS.clear()
with redirect_stderr(err):
    ctx2 = ops.KDARecoverSSMCommitContext.create([1], spec_query_len=5, max_num_reqs=4, backend="cute")
ops.cute_recoverssm_commit(ctx2, si, 2, align=False)
check("a context for vLLM's own CuTe backend (bf16): untouched, vLLM's CuTe commit",
      ctx2.backend == "cute" and not getattr(ctx2, "_k31_f32", False)
      and CALLS == [("create", 1, 5, 4, "cute"), ("vllm-cute", id(ctx2), 2, False)], str(CALLS))
CALLS.clear()
SUPPORTED[0] = False
err2 = io.StringIO()
with redirect_stderr(err2):
    ctx3 = ops.KDARecoverSSMCommitContext.create([1], spec_query_len=5, max_num_reqs=4, backend="triton")
check("unsupported checkpoints: Triton as created, nothing compiled, a reason logged",
      ctx3.backend == "triton" and not getattr(ctx3, "_k31_f32", False) and not any(c[0] == "compile" for c in CALLS)
      and "Triton commit" in err2.getvalue(), err2.getvalue().strip())
SUPPORTED[0] = True
del sys.modules[SDEC.__name__]
del sys.modules[PKG.__name__]
sys.modules[PKG.__name__] = None                 # an image without the module: the import fails
CALLS.clear()
err3 = io.StringIO()
with redirect_stderr(err3):
    ctx4 = ops.KDARecoverSSMCommitContext.create([1], spec_query_len=5, max_num_reqs=4, backend="triton")
check("an image without KdaCommitF32: Triton as created, a reason logged",
      ctx4.backend == "triton" and not getattr(ctx4, "_k31_f32", False) and "not available" in err3.getvalue(),
      err3.getvalue().strip())
print(f"COMMIT F32 CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
