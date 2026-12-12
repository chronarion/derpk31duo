"""K31_ACC_LEDGER=<path> (round 7, item 5): the acceptance ledger. A start-up flag; it changes nothing that is computed.

Per verified decode step and request, for each draft position i: the step, the request's state slot, the draft token's
position, its log p (the target's processed logits, as vLLM's verifier reads them) and log q (the drafter's cached row
at the request's temperature, as the verifier reads it), whether the verifier kept it, and the request's text kind.
From these, per position and kind: the acceptance rate and E_q[min(1, p / q)] = sum_x min(p(x), q(x)), the token-level
acceptance a drafter that fits the target better can raise (1 minus it is the refit's headroom). Block verification
accepts above that sum; the ledger has both. Greedy requests (temperature 0) and -1 placeholder drafts are skipped.

How: vLLM's rejection_sample computes each row's local statistics (per 8,192-entry vocabulary block: max and sum of
exponentials, target and draft) in _compute_local_logits_stats_kernel. The launcher wrapper keeps the call's statistic
tensors; rejection_sample then runs unchanged; afterwards one small Triton kernel (one program per request) evaluates
vLLM's own _compute_global_logprobs_and_logsumexp at each draft token (the function the block verifier's running ratio
uses) and writes rows into a device ring (atomic row counter). A background thread copies the ring's new rows to the
file every K31_ACC_LEDGER_S seconds (default 5) through a stream of its own and pinned memory. That thread makes no
CUDA call before the worker's start-up is over (serving(), from the hook's compile_or_warm_up_model) nor while a
CUDA-graph capture is open (CUDAGraph.capture_begin / capture_end are wrapped to count open captures; a capture waits
for a flush in progress): vLLM captures in global mode, which forbids other threads' CUDA calls, and one such call
invalidated FC2's npc start (12-10).

Text kind: a request's extra_args "k31_kind" (a short string), recorded by state slot when the request is added
(note_request, called from force.ForceTokens.add_request and from the runner's add hook); "-" otherwise. The names go
to <path>.kinds.json (id -> name) at every flush.

File <path>: raw little-endian float32 rows of 8 columns (LEDGER_COLS), appended; ledger_read(path) -> numpy array.
"""
import json
import os
import sys
import threading
import time

import numpy as np
import torch
import triton
import triton.language as tl

try:                                   # vLLM's helpers (the image); a CPU test without vLLM gets None
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as _rsu
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _compute_global_logprobs_and_logsumexp
except Exception:                      # noqa: BLE001
    _rsu = None
    _compute_global_logprobs_and_logsumexp = None

PATH = os.environ.get("K31_ACC_LEDGER", "")
PERIOD_S = float(os.environ.get("K31_ACC_LEDGER_S", "5") or 5)
RING = 1 << 20                         # rows in the device ring (8 float32 each: 32 MiB)
LEDGER_COLS = ("step", "slot", "pos", "i", "logp", "logq", "acc", "kind")
NC = len(LEDGER_COLS)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"stats": None, "ring": None, "head": None, "kind": None, "names": {"-": 0},
            "thread": None, "calls": 0, "rows_out": 0, "dev": None, "lock": threading.Lock()}
# the flusher's gate: serving (start-up over), open captures, a flush in progress; flushes and skipped periods counted
_GATE = threading.Condition()
_G: dict = {"serving": False, "open": 0, "flushing": False, "flushes": 0, "skipped": 0}


def serving() -> None:
    """The worker's start-up (warm-up, CUDA-graph capture) is over: the flusher may make CUDA calls from here on."""
    with _GATE:
        _G["serving"] = True
        _GATE.notify_all()


def _wrap_capture() -> None:
    """torch.cuda.CUDAGraph.capture_begin / capture_end (torch.cuda.graph and vLLM's breakable capture call them) count
    open captures for the flusher; a capture starts only when no flush is in progress."""
    G = torch.cuda.CUDAGraph
    if getattr(G, "_k31_ledger", False):
        return
    ob, oe = G.capture_begin, G.capture_end

    def capture_begin(self, *a, **kw):
        with _GATE:
            while _G["flushing"]:
                _GATE.wait()
            _G["open"] += 1
        try:
            return ob(self, *a, **kw)
        except BaseException:
            with _GATE:
                _G["open"] = max(0, _G["open"] - 1)
                _GATE.notify_all()
            raise

    def capture_end(self, *a, **kw):
        try:
            return oe(self, *a, **kw)
        finally:
            with _GATE:
                _G["open"] = max(0, _G["open"] - 1)
                _GATE.notify_all()
    G.capture_begin, G.capture_end = capture_begin, capture_end
    G._k31_ledger = True


@triton.jit(do_not_specialize=["step"])
def _ledger_kernel(ring_ptr, head_ptr, step, kind_ptr, num_sampled_ptr,
                   target_logits_ptr, target_logits_stride, t_max_ptr, t_max_stride, t_sum_ptr, t_sum_stride,
                   draft_sampled_ptr, draft_logits_ptr, d_stride0, d_stride1, d_row_map_ptr,
                   d_max_ptr, d_max_stride, d_sum_ptr, d_sum_stride,
                   cu_num_logits_ptr, idx_mapping_ptr, temp_ptr, pos_ptr, vocab_num_blocks, ring_mask,
                   PADDED_VOCAB_NUM_BLOCKS: tl.constexpr, HAS_DRAFT_LOGITS: tl.constexpr, NCOL: tl.constexpr):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_draft = end_idx - start_idx - 1
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp != 0.0 and num_draft > 0:
        n_acc = tl.load(num_sampled_ptr + req_idx).to(tl.int64) - 1
        kind = tl.load(kind_ptr + req_state_idx).to(tl.float32)
        base = tl.atomic_add(head_ptr, num_draft)
        for i in range(num_draft):
            logit_idx = start_idx + i
            tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
            ok = tok >= 0
            lp, lq, _tl, _dl = _compute_global_logprobs_and_logsumexp(
                tl.maximum(tok, 0), ok, logit_idx, req_state_idx, i, temp,
                target_logits_ptr, target_logits_stride, t_max_ptr, t_max_stride, t_sum_ptr, t_sum_stride,
                draft_logits_ptr, d_stride0, d_stride1, d_row_map_ptr, d_max_ptr, d_max_stride, d_sum_ptr,
                d_sum_stride, vocab_num_blocks, PADDED_VOCAB_NUM_BLOCKS, HAS_DRAFT_LOGITS)
            row = ((base + i) & ring_mask) * NCOL
            tl.store(ring_ptr + row + 0, step.to(tl.float32))
            tl.store(ring_ptr + row + 1, req_state_idx.to(tl.float32))
            tl.store(ring_ptr + row + 2, tl.load(pos_ptr + logit_idx).to(tl.float32) + 1.0)
            tl.store(ring_ptr + row + 3, i.to(tl.float32))
            tl.store(ring_ptr + row + 4, tl.where(ok, lp, float("nan")))
            tl.store(ring_ptr + row + 5, tl.where(ok, lq, float("nan")))
            tl.store(ring_ptr + row + 6, tl.where(i < n_acc, 1.0, 0.0))
            tl.store(ring_ptr + row + 7, kind)


class _StatsLauncher:
    """Stands in for rejection_sampler_utils._compute_local_logits_stats_kernel: `kernel[grid](*args, **kw)` keeps the
    statistic tensors of the call (args 0-9: target argmax / max / sumexp and draft max / sumexp with their strides)
    and launches the original unchanged."""

    def __init__(self, orig):
        self.orig = orig

    def __getitem__(self, grid):
        launch = self.orig[grid]

        def run(*args, **kw):
            _S["stats"] = args[:10]
            return launch(*args, **kw)
        return run

    def __getattr__(self, name):           # anything else (e.g. .fn, .cache) from the JITFunction itself
        return getattr(self.orig, name)


def _ensure(dev) -> None:
    if _S["ring"] is not None:
        return
    _S["dev"] = dev
    _S["ring"] = torch.full((RING * NC,), float("nan"), dtype=torch.float32, device=dev)
    _S["head"] = torch.zeros(1, dtype=torch.int64, device=dev)
    if _S["kind"] is None:
        _S["kind"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    open(PATH, "wb").close()
    t = threading.Thread(target=_flusher, name="k31-ledger", daemon=True)
    _S["thread"] = t
    t.start()


def note_request(slot: int, sampling_params) -> None:
    """A request was added in state slot `slot`: its text kind (extra_args k31_kind) for the ledger's rows."""
    if not PATH:
        return
    if _S["kind"] is None:
        _S["kind"] = torch.zeros(4096, dtype=torch.int32, device="cuda")
    name = str(((getattr(sampling_params, "extra_args", None) or {}).get("k31_kind")) or "-")[:64]
    with _S["lock"]:
        kid = _S["names"].setdefault(name, len(_S["names"]))
    if 0 <= slot < _S["kind"].numel():
        _S["kind"][slot].fill_(kid)               # a tiny H2D write on the current stream, before the request's steps


def wrap_rejection_sample(orig):
    """rejection_sample(...) -> (sampled, num_sampled) unchanged, then the ledger kernel on the same stream."""

    def rejection_sample(target_logits, draft_logits_cache, draft_sampled, cu_num_logits, pos, idx_mapping,
                         expanded_idx_mapping, expanded_local_pos, temperature, seed, num_speculative_steps,
                         *args, **kw):
        _S["stats"] = None
        sampled, num_sampled = orig(target_logits, draft_logits_cache, draft_sampled, cu_num_logits, pos, idx_mapping,
                                    expanded_idx_mapping, expanded_local_pos, temperature, seed,
                                    num_speculative_steps, *args, **kw)
        st = _S["stats"]
        _S["stats"] = None
        synth = args[0] if args else kw.get("synthetic_conditional_rates")
        if not PATH or st is None or num_speculative_steps <= 0 or synth is not None:
            return sampled, num_sampled
        try:
            _ensure(target_logits.device)
            t_amax, _s0, t_max, t_max_s, t_sum, t_sum_s, d_max, d_max_s, d_sum, d_sum_s = st
            vocab = target_logits.shape[1]
            dl = rm = None
            d0 = d1 = 0
            if draft_logits_cache is not None:
                dl, rm = draft_logits_cache.values, draft_logits_cache.row_mapping
                d0, d1 = dl.stride(0), dl.stride(1)
                vocab = min(vocab, dl.size(-1))
            nb = triton.cdiv(vocab, 8192)
            num_reqs = cu_num_logits.shape[0] - 1
            _ledger_kernel[(num_reqs,)](
                _S["ring"], _S["head"], _S["calls"], _S["kind"], num_sampled,
                target_logits, target_logits.stride(0), t_max, t_max_s, t_sum, t_sum_s,
                draft_sampled, dl, d0, d1, rm, d_max, d_max_s, d_sum, d_sum_s,
                cu_num_logits, idx_mapping, temperature, pos, nb, RING - 1,
                PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(nb), HAS_DRAFT_LOGITS=dl is not None, NCOL=NC,
                num_warps=1)
            _S["calls"] += 1
            if _S["calls"] in (1, 1000):
                _LOG(f"acceptance ledger: {_S['calls']} verified steps recorded into {PATH}")
        except Exception as ex:                    # noqa: BLE001  (the ledger never stops serving)
            _LOG(f"acceptance ledger: off after an error ({ex!r})")
            globals()["PATH"] = ""
        return sampled, num_sampled
    rejection_sample._k31_ledger = True
    return rejection_sample


def _flush_once(st: dict) -> None:
    """One flush: the ring's new rows since st["done"] to the file (a copy on the flusher's own stream into pinned
    memory; the stream and buffers are made in the first call, inside a flush window)."""
    if st.get("stream") is None:
        st["stream"] = torch.cuda.Stream(_S["dev"])
        st["hbuf"] = torch.empty(2, dtype=torch.int64).pin_memory()
        st["rows"] = torch.empty(RING * NC, dtype=torch.float32).pin_memory()
    stream, hbuf, rows, done = st["stream"], st["hbuf"], st["rows"], st.get("done", 0)
    with torch.cuda.stream(stream):
        hbuf[:1].copy_(_S["head"], non_blocking=True)
    stream.synchronize()
    head = int(hbuf[0])
    if head - done > RING:                     # the ring lapped the file: say so, keep the newest RING rows
        _LOG(f"acceptance ledger: {head - done - RING} rows lost (ring of {RING})")
        done = head - RING
    if head > done:
        a, b = done % RING, head % RING
        with torch.cuda.stream(stream):
            if a < b or head - done == 0:
                rows[:(b - a) * NC].copy_(_S["ring"][a * NC:b * NC], non_blocking=True)
                n = b - a
            else:
                k = RING - a
                rows[:k * NC].copy_(_S["ring"][a * NC:], non_blocking=True)
                rows[k * NC:(k + b) * NC].copy_(_S["ring"][:b * NC], non_blocking=True)
                n = k + b
        stream.synchronize()
        with open(PATH, "ab") as f:
            f.write(rows[:n * NC].numpy().astype("<f4").tobytes())
        done = head
        _S["rows_out"] = done
    st["done"] = done
    with _S["lock"]:
        names = {v: k for k, v in _S["names"].items()}
    with open(PATH + ".kinds.json", "w") as f:
        json.dump(names, f)


_FLUSH = [_flush_once]                         # (tests/test_ledger_gate_cpu.py swaps in a stub)


def _flusher() -> None:
    """Every PERIOD_S a flush (_flush_once), once the start-up is over and only while no capture is open (_GATE): this
    thread makes no CUDA call otherwise."""
    with _GATE:
        while not _G["serving"]:
            _GATE.wait()
    st: dict = {}
    while True:
        time.sleep(PERIOD_S)
        with _GATE:
            if _G["open"]:                         # a capture is open: no CUDA call from this thread now
                _G["skipped"] += 1
                continue
            _G["flushing"] = True
        try:
            _FLUSH[0](st)
            _G["flushes"] += 1
        except Exception as ex:                    # noqa: BLE001
            _LOG(f"acceptance ledger: flush failed ({ex!r}); retrying")
        finally:
            with _GATE:
                _G["flushing"] = False
                _GATE.notify_all()


def ledger_read(path: str) -> np.ndarray:
    """The file's rows as a float32 array [n, 8] (columns LEDGER_COLS)."""
    a = np.fromfile(path, dtype="<f4")
    return a[:a.size // NC * NC].reshape(-1, NC)


def install(log=_LOG) -> bool:
    """Wrap vLLM's statistics launcher and rejection_sample (the module the RejectionSampler calls it from)."""
    if not PATH:
        return False
    if _rsu is None:
        log("acceptance ledger: vLLM's rejection sampler module is missing: off")
        return False
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as _rs
    if not isinstance(_rsu._compute_local_logits_stats_kernel, _StatsLauncher):
        _rsu._compute_local_logits_stats_kernel = _StatsLauncher(_rsu._compute_local_logits_stats_kernel)
    if not getattr(_rs.rejection_sample, "_k31_ledger", False):
        _rs.rejection_sample = wrap_rejection_sample(_rs.rejection_sample)
    _wrap_capture()
    log(f"acceptance ledger: per decode step and draft position log p, log q, kept, kind -> {PATH} "
        f"(every {PERIOD_S:.0f} s once the start-up is over, never during a graph capture; ring of {RING} rows)")
    return True
