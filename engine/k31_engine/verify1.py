"""K31_VERIFY1=1 (docs/verifier.md): a verify step's sampling in one kernel (csrc/verify1.cu) instead of the eight of vLLM's
rejection sampler (block verification): the drafts' gathering, the vocabulary blocks' sums, the joint ratios, the residual
masses, the rejection, the resampling, the resampled token's insertion, the counts.

K31_VERIFY1=2: with the verify head by halves (K31_LS_VSPLIT, path G), the kernel also awaits the peer's half and reads both
where they are, in the wire's slots: no kernel to wait and none to put the rows together. Up to 20 rows.

K31_VERIFY1=3 (docs/between-many.md B): with the head by halves, each station works on its own half, and only the halves' sums and best
tokens cross, 36 bytes a row in two messages from inside the kernel, instead of 164 KB a row.

It serves steps whose requests all sample plainly (temperature 1 or 0 and nothing else: vLLM's `needs_logits_processing`
is off, no logprobs, no grammar), up to 8 of them and 40 rows; every other step runs vLLM's kernels."""
import ctypes
import os
import sys
from collections import Counter

import numpy as np
import torch

MODE = int(os.environ.get("K31_VERIFY1", "0") or 0)
ON = MODE > 0
LIB = os.environ.get("K31_VERIFY1_LIB", "/engine/band/libverify1.so")
MAXR, MAXN, ONCE = 8, 40, 20            # requests, rows; rows of a launch over the whole vocabulary
MAX_RANKS, MAX_PEERS = 8, 7
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"lib": None, "st": None, "n": 0, "why": Counter()}


class _Msg(ctypes.Structure):
    """csrc/verify1.cu Args::Msg."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("slot", "land", "bell", "ringst")] + \
               [("dst", ctypes.c_ulonglong), ("src", ctypes.c_uint32), ("tag", ctypes.c_uint32)]


class _Args(ctypes.Structure):
    """csrc/verify1.cu Args."""
    _fields_ = [(n, ctypes.c_void_p) for n in ("half0", "half1", "draft", "ids", "pos", "seq", "out", "num", "rej", "pa",
                                               "pb", "pc", "ctr", "err", "trailer", "seq_ctr", "status")] + \
               [(n, ctypes.c_longlong) for n in ("timeout_ns", "tag")] + [("msg", _Msg * 2)] + \
               [(n, ctypes.c_longlong) for n in ("ldl", "ds0", "ds1")] + \
               [("seed", ctypes.c_longlong * MAXR)] + \
               [("start", ctypes.c_int * (MAXR + 1))] + [(n, ctypes.c_int * MAXR) for n in ("first", "slot", "prefill")] + \
               [(n, ctypes.c_int) for n in ("greedy", "cols", "R", "N", "me", "ring_k", "wide")] + \
               [("fault", ctypes.c_int), ("cks", ctypes.c_void_p), ("ls_status", ctypes.c_void_p),
                ("fault_fwd", ctypes.c_longlong)]                  # (1.9.1, H6: the tail's checks; verify1.cu)


# 1.9.1 (H6) tests only: K31_TAIL_FAULT=KIND[@FORWARD] makes this station's sampling messages faulty at that lockstep forward
# (every forward without @): flip0 / flip1 a word of message 0's / 1's payload after its trailer is final, cks its head
# checksum sent off by one, invalid its invalid flag set (verify1.cu TFAULT_*)
TAIL_FAULTS = {"flip0": 1, "flip1": 2, "cks": 3, "invalid": 4}


def tail_fault(spec: str):
    """(kind, forward) of a K31_TAIL_FAULT value; (0, -1) for none."""
    if not spec:
        return 0, -1
    kind, _, fwd = spec.partition("@")
    if kind not in TAIL_FAULTS or (fwd and not fwd.lstrip("-").isdigit()):
        raise RuntimeError(f"K31_TAIL_FAULT={spec}: one of {sorted(TAIL_FAULTS)}, then @FORWARD or nothing (every forward)")
    return TAIL_FAULTS[kind], int(fwd) if fwd else -1


FAULT = tail_fault(os.environ.get("K31_TAIL_FAULT", ""))


class _MsgN(ctypes.Structure):
    """csrc/verify1.cu MsgN (96 bytes): N-way fan-out send slot + P peer landing slots."""
    _fields_ = [("slot", ctypes.c_void_p), ("land", ctypes.c_void_p * MAX_PEERS),
                ("bell", ctypes.c_void_p), ("ringst", ctypes.c_void_p),
                ("dst", ctypes.c_ulonglong), ("src", ctypes.c_uint32), ("tag", ctypes.c_uint32)]


class _ArgsN(ctypes.Structure):
    """csrc/verify1.cu ArgsN (752 bytes): N-way verify1 arguments for K31_VERIFY1=2 and 3."""
    _fields_ = [("shard", ctypes.c_void_p * MAX_RANKS)] + \
               [(n, ctypes.c_void_p) for n in ("draft", "ids", "pos", "seq", "out", "num", "rej",
                                               "pa", "pb", "pc", "ctr", "err")] + \
               [("peer_trailer", ctypes.c_void_p * MAX_PEERS),
                ("seq_ctr", ctypes.c_void_p), ("status", ctypes.c_void_p),
                ("timeout_ns", ctypes.c_longlong), ("tag", ctypes.c_longlong),
                ("msg", _MsgN * 2),
                ("ds0", ctypes.c_longlong), ("ds1", ctypes.c_longlong),
                ("seed", ctypes.c_longlong * MAXR),
                ("lo", ctypes.c_int * MAX_RANKS), ("hi", ctypes.c_int * MAX_RANKS),
                ("start", ctypes.c_int * (MAXR + 1))] + \
               [(n, ctypes.c_int * MAXR) for n in ("first", "slot", "prefill")] + \
               [(n, ctypes.c_int) for n in ("greedy", "cols", "R", "N", "n_ranks", "me", "mode", "ring_k", "wide")]


assert ctypes.sizeof(_MsgN) == 96, f"verify1.cu MsgN is 96 bytes, got {ctypes.sizeof(_MsgN)}"
assert ctypes.sizeof(_ArgsN) == 752, f"verify1.cu ArgsN is 752 bytes, got {ctypes.sizeof(_ArgsN)}"


def lib():
    if _S["lib"] is None:
        so = ctypes.CDLL(LIB)
        if so.verify1_sizes(0) != ctypes.sizeof(_Args) or (so.verify1_sizes(2), so.verify1_sizes(3)) != (MAXR, MAXN):
            raise RuntimeError(f"{LIB}: its arguments differ from this module's: rebuild it (build.sh)")
        so.verify1_launch.restype, so.verify1_launch.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(so, "verify1_args_n_size"):
            so.verify1_args_n_size.restype, so.verify1_args_n_size.argtypes = ctypes.c_int, []
            if so.verify1_args_n_size() != ctypes.sizeof(_ArgsN):
                raise RuntimeError(f"{LIB}: ArgsN takes {so.verify1_args_n_size()} bytes there, "
                                   f"{ctypes.sizeof(_ArgsN)} here: rebuild it (build.sh)")
            so.verify1_launch_n.restype, so.verify1_launch_n.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]
        _S["lib"] = so
    return _S["lib"]


class State:
    def __init__(self, dev):
        so = lib()
        self.V, G = so.verify1_sizes(1), so.verify1_sizes(4)
        self.pa = torch.zeros((MAXN, G, 4), dtype=torch.float32, device=dev)
        self.pb = torch.zeros((MAXN, G, 4), dtype=torch.float32, device=dev)
        self.pc = torch.zeros((MAXN, 4), dtype=torch.float32, device=dev)
        self.ctr = torch.zeros(3, dtype=torch.int32, device=dev)
        self.err = torch.zeros(1, dtype=torch.int32, device=dev)


def sample(st: State, logits, values, ids, pos, seq, starts, firsts, slots, seeds, temps, prefills, cols: int, halves=None):
    """(sampled [R, cols] int64, num_sampled [R] int32, num_rejected [R] int32). logits [N, V] BF16; values: the drafter's
    logits [slots, positions, V] BF16; ids, pos: the step's tokens and positions; seq [R]: the requests' lengths; starts
    (R + 1 numbers): each request's first row; firsts: that row's token among ids, the request's other rows' behind it; slots,
    seeds, temps (0 or 1), prefills: one per request, numbers. halves: the logits are still in the wire's slots instead
    (vsplit.py's CudaWire.g_post): its addresses; or this station's shard is, and the messages' (v_slots, K31_VERIFY1=3)."""
    R, N, dev = len(slots), logits.shape[0], logits.device
    out = torch.empty((R, cols), dtype=torch.int64, device=dev)
    num = torch.empty(R, dtype=torch.int32, device=dev)
    rej = torch.empty(R, dtype=torch.int32, device=dev)
    if halves is not None and halves.get("n_ranks", 2) > 2:
        so = lib()
        if not hasattr(so, "verify1_launch_n"):
            raise RuntimeError(f"{LIB}: lacks verify1_launch_n: rebuild it (build.sh)")
        nr, me = int(halves["n_ranks"]), int(halves["me"])
        a = _ArgsN(draft=values.data_ptr(), ids=ids.data_ptr(), pos=pos.data_ptr(), seq=seq.data_ptr(),
                   out=out.data_ptr(), num=num.data_ptr(), rej=rej.data_ptr(), pa=st.pa.data_ptr(),
                   pb=st.pb.data_ptr(), pc=st.pc.data_ptr(), ctr=st.ctr.data_ptr(), err=st.err.data_ptr(),
                   seq_ctr=halves["seq_ptr"], status=halves["status"], timeout_ns=halves["timeout_ns"],
                   ds0=values.stride(0), ds1=values.stride(1), cols=cols, R=R, N=N, n_ranks=nr, me=me)
        for r, (lo_r, hi_r) in enumerate(halves["ranges"]):
            a.lo[r], a.hi[r] = int(lo_r), int(hi_r)
        if "msg" in halves:
            a.mode, a.ring_k, a.wide = 3, int(halves["ring_k"]), int(halves.get("wide", True))
            a.shard[me] = int(halves["mine"])
            for i, m in enumerate(halves["msg"]):
                lands = (ctypes.c_void_p * MAX_PEERS)(*[int(x) for x in m["lands"]])
                a.msg[i] = _MsgN(slot=m["slot"], land=lands, bell=m["bell"], ringst=m["ringst"],
                                 dst=m["dst"], src=m["src"], tag=m["tag"])
        else:
            a.mode, a.tag = 2, int(halves["tag"])
            for r, p_s in enumerate(halves["shards"]):
                a.shard[r] = int(p_s)
            for p, p_t in enumerate(halves["peer_trailers"]):
                a.peer_trailer[p] = int(p_t)
        for r in range(R):
            a.seed[r], a.slot[r], a.prefill[r], a.first[r] = int(seeds[r]), int(slots[r]), int(prefills[r]), int(firsts[r])
            a.greedy |= int(temps[r] == 0.0) << r
        for r in range(R + 1):
            a.start[r] = int(starts[r])
        rc = so.verify1_launch_n(torch.cuda.current_stream().cuda_stream, ctypes.byref(a))
        if rc:
            raise RuntimeError(f"K31_VERIFY1: the N-way kernel failed to launch ({rc})")
        return out, num, rej
    a = _Args(half0=logits.data_ptr(), half1=logits.data_ptr() + st.V, draft=values.data_ptr(), ids=ids.data_ptr(),
              pos=pos.data_ptr(), me=-1,
              seq=seq.data_ptr(), out=out.data_ptr(), num=num.data_ptr(), rej=rej.data_ptr(),
              pa=st.pa.data_ptr(), pb=st.pb.data_ptr(), pc=st.pc.data_ptr(), ctr=st.ctr.data_ptr(), err=st.err.data_ptr(),
              ldl=logits.stride(0), ds0=values.stride(0), ds1=values.stride(1), cols=cols, R=R, N=N)
    if halves is not None:
        a.half0, a.half1, a.ldl = *halves["half"], st.V // 2
        a.seq_ctr, a.status, a.timeout_ns = halves["seq_ptr"], halves["status"], halves["timeout_ns"]
        if "me" in halves:
            a.me, a.ring_k, a.wide = halves["me"], halves["ring_k"], int(halves.get("wide", True))
            for i, m in enumerate(halves["msg"]):
                a.msg[i] = _Msg(**m)
            # 1.9.1 (H6): the head input checksum, the lockstep's status words, a test fault (the dict's, else the env's)
            a.cks, a.ls_status = halves.get("cks"), halves.get("ls_status")
            a.fault, a.fault_fwd = halves.get("fault", FAULT)
        else:
            a.trailer, a.tag = halves["trailer"], halves["tag"]
    for r in range(R):
        a.seed[r], a.slot[r], a.prefill[r], a.first[r] = int(seeds[r]), int(slots[r]), int(prefills[r]), int(firsts[r])
        a.greedy |= int(temps[r] == 0.0) << r
    for r in range(R + 1):
        a.start[r] = int(starts[r])
    rc = lib().verify1_launch(torch.cuda.current_stream().cuda_stream, ctypes.byref(a))
    if rc:
        raise RuntimeError(f"K31_VERIFY1: the kernel failed to launch ({rc})")
    return out, num, rej


def why_not(rs, st: State, logits, batch, draft_logits, invalid_drafts) -> str:
    """'' when the kernel serves this step (the arguments of RejectionSampler.__call__), else the reason."""
    from . import vsplit
    smp, idx = rs.sampler, batch.idx_mapping_np
    if draft_logits is None or draft_logits.row_mapping is not None:
        return "no drafter's logits"
    if invalid_drafts is not None:
        return "grammar"
    if smp.needs_logits_processing[idx].any():
        return "sampling parameters"
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
    if smp.sampling_states.max_num_logprobs(idx) != NO_LOGPROBS:
        return "logprobs"
    v = draft_logits.values
    if not 1 <= len(idx) <= MAXR or not 1 <= logits.shape[0] <= MAXN or len(idx) != batch.num_reqs or \
            max(np.diff(batch.cu_num_logits_np)) > ONCE:
        return "many rows"
    if logits.shape[1] != st.V or v.shape[-1] != st.V or logits.dtype != torch.bfloat16 or v.dtype != torch.bfloat16 or \
            logits.stride(1) != 1 or v.stride(2) != 1:
        return "another vocabulary or type"
    if int(batch.cu_num_logits_np[-1]) != logits.shape[0] or (idx < 0).any():
        return "padding rows"
    if batch.input_ids.dtype != torch.int32 or batch.positions.dtype != torch.int64 or \
            batch.seq_lens.dtype != torch.int32 or len(batch.query_start_loc_np) < len(idx) + 1:
        return "other index types"
    vs = vsplit._cur()
    if vs is not None and vs.step == "S":
        return "the halves' statistics cross"
    if torch.cuda.is_current_stream_capturing():
        return "a capture"
    return ""


def in_pieces(st: State, logits, values, ids, pos, seq, starts, firsts, slots, seeds, temps, prefills, cols: int):
    """sample() of the whole vocabulary's logits, a launch for as many requests as have ONCE rows together."""
    R, out, r0 = len(slots), [], 0
    while r0 < R:
        r1 = r0 + 1
        while r1 < R and starts[r1 + 1] - starts[r0] <= ONCE:
            r1 += 1
        lo, hi = int(starts[r0]), int(starts[r1])
        out.append(sample(st, logits[lo:hi], values, ids, pos, seq[r0:r1], [int(x) - lo for x in starts[r0:r1 + 1]],
                          firsts[r0:r1], slots[r0:r1], seeds[r0:r1], temps[r0:r1], prefills[r0:r1], cols))
        r0 = r1
    return out[0] if len(out) == 1 else tuple(torch.cat(t) for t in zip(*out))


def in_place(runner, batch, grammar_output) -> bool:
    """K31_VERIFY1=2, 3: whether this step's logits may stay in the wire's slots (vsplit.py asks before its head)."""
    st, rs, spec = _S["st"], getattr(runner, "rejection_sampler", None), getattr(runner, "speculator", None)
    if MODE < 2 or st is None or rs is None or spec is None or grammar_output is not None or not batch.num_draft_tokens:
        return False
    n = int(batch.logits_indices.shape[0])
    if MODE == 2 and n > ONCE:
        return False
    return not why_not(rs, st, _Rows(n, st.V), batch, spec.draft_logits, None)


class _Rows:
    """The logits' shape, before they are there (why_not's argument)."""
    dtype = torch.bfloat16

    def __init__(self, n, V):
        self.shape = (n, V)

    def stride(self, _i):
        return 1


def refused(rs) -> str:
    """'' when this rejection sampler's steps are the ones read for this module, else the reason."""
    if not rs.use_block_verification or rs.fly_window_size or rs.synthetic_conditional_rates is not None:
        return "another verification than vLLM's block verification"
    if rs.watermark_key is not None or rs.enable_adaptive_verification:
        return "watermarking or adaptive verification"
    smp = rs.sampler
    if smp.compute_nans or smp.return_sampling_mask or smp.use_fp64_gumbel or smp.trace_replay_state is not None:
        return "sampler outputs"
    return ""


def bind(runner) -> None:
    """runner.load_model, before the other wrappers of the rejection sampler's call."""
    if not ON or _S["st"] is not None:
        return
    rs = getattr(runner, "rejection_sampler", None)
    why = "no rejection sampler" if rs is None else refused(rs)
    if not why and not os.path.exists(LIB):
        why = f"{LIB} is missing (build.sh)"
    if why:
        _LOG(f"K31_VERIFY1: off ({why}): vLLM's kernels")
        return
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    st = _S["st"] = State(torch.device("cuda", torch.cuda.current_device()))
    cls = type(rs)
    orig = cls.__call__

    def __call__(self, logits, input_batch, draft_logits=None, invalid_drafts=None):
        why = why_not(self, st, logits, input_batch, draft_logits, invalid_drafts)
        halves = getattr(logits, "_k31_halves", None)
        if why:
            _S["why"][why] += 1
            if halves is not None:                             # (the rows put together after all)
                halves["finish"](logits)
            return orig(self, logits, input_batch, draft_logits, invalid_drafts)
        smp, idx = self.sampler, input_batch.idx_mapping_np
        ss = smp.sampling_states
        cu = input_batch.cu_num_logits_np
        firsts = input_batch.query_start_loc_np[1:len(idx) + 1] - (cu[1:] - cu[:-1])       # (logits_indices' rule)
        args = (st, logits, draft_logits.values, input_batch.input_ids, input_batch.positions, input_batch.seq_lens, cu,
                firsts, idx, ss.seeds.np[idx], ss.temperature.np[idx], smp.req_states.prefill_len.np[idx],
                self.num_speculative_steps + 1)
        out, num, rej = in_pieces(*args) if halves is None else sample(*args, halves)
        _S["n"] += 1
        if _S["n"] in (1, 1000) or _S["n"] % 20000 == 0:
            _LOG(f"K31_VERIFY1: {_S['n']} verify steps in one kernel (vLLM's: "
                 f"{', '.join(f'{v} {k}' for k, v in _S['why'].most_common(6)) or 'none'})")
        return SamplerOutput(sampled_token_ids=out, logprobs_tensors=None, num_nans=None, num_sampled=num,
                             num_rejected=rej, sampling_mask_tensors=None)
    cls.__call__ = __call__
    _LOG("K31_VERIFY1: plain verify steps sample in one kernel")
