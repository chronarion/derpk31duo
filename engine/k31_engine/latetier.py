"""K31_LATE=1: the late tier on the Grace pool: a MoE call's bank picks that nothing serves on time are
computed by the Grace cores from their 2-bit records where they lie, and land half a layer late. The pool reads
hi2-k1 and hi2-k2 records (cpupool.py, K31_POOL_K2): the late tier runs on a store of either format, with the same
rows for the same expert.

Per call of T <= 8 rows (decode-size calls; FULL CUDA graphs or eager, never inside a breakable capture), in a layer
with late slots:
  after unitk (late stream, forked from main): late.plan (the call's late records: distinct bank experts not served on
      time, by summed weight^2) -> late.mean (the share of the on-time cut-mean those picks got, when the layer has
      mean tables) -> late_send (job header, int8 rows, door tag). The pool computes the job. Nothing on the main stream
      reads any of it: the on-time path (unitk, stager, cut-mean, MegaMoE) is unchanged, so the late picks keep their
      mean on time ("mean now, correction later").
  the routed output transform (main): vLLM's own three steps (RMSNorm, up GEMV, residual add), keeping u (the routed
      latent sum) and y (the up GEMV's output) by reference; then on the late stream late_land (a bounded wait for the
      pool, xl = bf16(ra g v) and the coefficients) and z = up(xl) through the layer's own int8 weights, beside the
      next layer's attention.
  the next layer's _post_attn_norm (main): join the late stream; z + cb y (late.add) goes into its attention output,
      or into the stored AttnRes block state when layer L ended a block, before its MoE input mix reads it.
up(norm(u + v)) - up(norm(u)) = up(ra g v) + (ra / rb - 1) y exactly (check_identity.py), so the completion is one
GEMV. A job the pool does not finish within the landing's bound (K31_LATE_TIMEOUT_US: next layer KDA, MLA) adds
nothing. The last MoE layer sends no job (no next layer to land in).

Switches: K31_LATE=1 (or pool); K31_LATE_SLOTS records per layer-call (default 5, at most 8), K31_LATE_FROM /
K31_LATE_TO the rank range (default 0..15), K31_LATE_MAP=FILE per-layer record counts (JSON {"<layer>": n},
{"layers": {...}}, or a round-13 plan file {"<layer>": {"late": n, ...}}); a K31_POLICY file's `late` / `late_slots`
fields win for the layers that set them. K31_LATE_SELFCHECK=1 (one job posted by the GB300 through the pool at bind:
its rows bit-equal to the pool's single-thread kernel, the landing that collects them bit-equal to the device-row
landing), K31_LATE_LOG_S (counters every n seconds), K31_LATE_ROWW=w0,w1,... (the plan's row weights: an expert's
energy is the sum of weight^2 x w_t over the call's rows t, w_t the chance row t is kept; unset: every row alike).
K31_LATE_EMPTY=1 (a test switch; the C4 item, 12-17): every layer's records 0 whatever the settings say: the tier, its
streams, the pool and every per-call test in place, no job ever posted (what the tier costs with nothing to do).
The pool is the engine's one Grace pool, cpupool.POOL (K31_POOL=1 starts it at bind, with its cores and threads:
K31_POOL_THREADS / K31_POOL_CORE0 / K31_POOL_HOST_CPUS; engine/k31.sh sets K31_POOL=1 and the core layout whenever
K31_LATE=1). The late tier maps the pool's segment for the GB300 and owns its job sequence from POOL.next_seq().
Needs: mode staged, K31_DEFER=0, K31_FUSE_UP=0, the int8 routed up (K31_DENSE_FMT routed_expert_up_proj:w8i).
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import sys
import time

import numpy as np
import torch

from . import late

MODE = os.environ.get("K31_LATE", "0")
ON = MODE in ("1", "pool")
SLOTS = int(os.environ.get("K31_LATE_SLOTS", "5"))
LFROM = int(os.environ.get("K31_LATE_FROM", "0"))
LTO = int(os.environ.get("K31_LATE_TO", "16"))
MAP = os.environ.get("K31_LATE_MAP", "")
TIMEOUT_US = [float(v) for v in os.environ.get("K31_LATE_TIMEOUT_US", "50,105").split(",") if v.strip()]
LIB = os.environ.get("K31_LATE_LIB", "/engine/band/liblate.so")
SELFCHECK = os.environ.get("K31_LATE_SELFCHECK", "1") == "1"
LOG_S = float(os.environ.get("K31_LATE_LOG_S", "60"))
# K31_LATE_POOL_WARN_S (1.9.1 hardening, the failover audit): the pool is warned about at once, not only in the
# counters' minute line, when it is down, or when jobs were posted and it has taken none for this many seconds. Its
# station's late shares are zeros meanwhile (both stations land the same message, so they stay in step; the answers
# lose the tier's accuracy).
POOL_WARN_S = float(os.environ.get("K31_LATE_POOL_WARN_S", "2") or 2)
EMPTY = os.environ.get("K31_LATE_EMPTY", "0") == "1"
# K31_LATE_LAG (K31_LATE with K31_LS, LsTier): 1 (the default) = a layer L's late share lands half a layer late, at
# L + 1's MoE input: its take waits after L's receiver, and L + 1's join waits for the chain; 2 = a layer and a half late,
# at L + 2's MoE input (window LTG2, 12-17: at 1 the take's wait sat on the critical path, C1 -22.5%, 10-19% landed):
# L's take looks once at L + 1's receiver (two jobs in flight: the state's tag for even layers, tag2 for odd ones), the
# message both ways, the landing and z = up(xl) there, and L + 2's join adds z + cb y_r (the runner's late 2, land "mlp").
LAG = int(os.environ.get("K31_LATE_LAG", "1") or 1)
if LAG not in (1, 2):
    raise RuntimeError(f"K31_LATE_LAG={LAG}: 1 or 2")
# K31_LATE with K31_LS (LsTier): how long a station's late_take waits for its pool, us; past it the station sends zeros
# and lands them (docs/late-tier.md). Default 45 at K31_LATE_LAG=1, 0 (it looks once) at 2
BOUND_US = float(os.environ.get("K31_LATE_BOUND_US", "45" if LAG == 1 else "0") or 0)
# K31_LATE_MISS_RANK=B (or A; the same on both stations, for the settings check): that station's take sends zeros for
# every job, the other's as usual: a station's misses must stay its own (window LTG's missB). Its take is asked for no
# layer's job (-1), so it never takes its pool's rows, however early they are done (at one record the pool can finish
# before the take looks, and a bound of 0 alone would land them): zeros, counted under "no job"
MISS_RANK = os.environ.get("K31_LATE_MISS_RANK", "").strip().upper()
# K31_LATE_CHECK=1 (window LTF): each landing's inputs recorded on the device, the first CHECK_N of them: (step x 256 +
# layer, checksums of u, y_r, the previous landing's z, v); the lockstep's monitor writes them to
# DUMP_DIR/late-check-ROLE.bin, and the window compares both stations' records offline
CHECK = os.environ.get("K31_LATE_CHECK", "0") == "1"
CHECK_N = 1 << 20
PDL = os.environ.get("K31_PDL", "0") == "1"
# K31_LATE_ANY=1 (design review 25 sections 1.2-1.6; with K31_LS and K31_LATE_LAG=2): the anytime job. The post marks
# every candidate of the call (late_post, no plan and no mean on the GB300); the pool orders them by value and publishes
# prefixes record by record, with the mean share already subtracted; the take at L + 1's receiver reads the progress
# word once and lands the prefix it finds (late_takep). K31_LATE_CAP: the records a job at most (1..4, default 4).
# K31_LATE_POST: where the post is launched: "moe" (the default; the late stream waits for an event after MegaMoE's
# launch: the post holds no SM MegaMoE wants) or "unitk" (right after unitk, the door ~50 us earlier, as before).
# K31_LATE_TAKE (the same on both stations): "timed" (the default: the take looks once); "full:n" (tests: the pool
# computes min(n, candidates) records and the take waits for the final prefix, at most the lockstep's bound: a
# reproducible n-record form)
ANY = os.environ.get("K31_LATE_ANY", "0") == "1"
CAP = int(os.environ.get("K31_LATE_CAP", "4") or 4)
POST_AT = os.environ.get("K31_LATE_POST", "moe").strip() or "moe"
TAKE = os.environ.get("K31_LATE_TAKE", "timed").strip() or "timed"
if ANY:
    if not 1 <= CAP <= 4:
        raise RuntimeError(f"K31_LATE_CAP={CAP}: 1..4 records a job")
    if POST_AT not in ("moe", "unitk"):
        raise RuntimeError(f"K31_LATE_POST={POST_AT!r}: moe or unitk")
    if not (TAKE == "timed" or (TAKE.startswith("full:") and TAKE[5:].isdigit() and 1 <= int(TAKE[5:]) <= 4)):
        raise RuntimeError(f"K31_LATE_TAKE={TAKE!r}: timed or full:n (n = 1..4)")
    if TAKE.startswith("full:"):
        CAP = int(TAKE[5:])          # (the pool computes exactly min(n, candidates) records; the take waits for them)
TAKE_WAIT_US = 1e6                   # (K31_LATE_TAKE=full:n: the take's wait for the final prefix, at most 1 s)
# K31_LATE_ORACLE=1 (with K31_LATE_ANY; timing only, never served: window LTG3's arm a0, the floor of a tier that always
# lands): the post writes every job but rings no door (the pool computes nothing), and every take lands one record from
# the slot's first prefix rows, which the bind fills once with filler of a late share's size. The whole path runs every
# layer: post, take, message, receive, landing, up GEMV, join. Each station still lands exactly what it sent.
ORACLE = os.environ.get("K31_LATE_ORACLE", "0") == "1"
if ORACLE and not ANY:
    raise RuntimeError("K31_LATE_ORACLE=1 needs K31_LATE_ANY=1")
NODOOR = 0x100                       # (late.cu LATE_NODOOR: late_post's flags bit)
# K31_LATE_LAND (K31_LATE_LAG=2; design review 25 section 2.3, cut 1): where job L's receive, landing and z = up(xl) run.
# "recv" (the default): on the late stream right after the take and the send, at L + 1's receiver (as before).
# "attn": when layer L + 2 is a KDA layer, behind its in_proj (kdaheads.send calls attn_hook right after in_proj's
# launch): about 22 us later, when the peer's rows have arrived in most layers, so the receive polls rarely and the
# landing runs beside the KDA core; L + 2's join waits for it as before. Other layers keep "recv".
# K31_LATE_RECV_BLOCKS: the late message's receive, blocks a chunk (1-8; 0 = the transport's rule, eight at these sizes;
# window LCU prices one against eight)
LAND_AT = os.environ.get("K31_LATE_LAND", "recv").strip() or "recv"
if LAND_AT not in ("recv", "attn"):
    raise RuntimeError(f"K31_LATE_LAND={LAND_AT!r}: recv or attn")
# K31_LATE_OPERAND (with K31_LATE_LAND=attn; design review 25 section 2.4: the join's add off the main stream): a landing
# behind L + 2's in_proj also adds its share there, on the late stream, into the operand it lands in. "block": into a
# stored block only (2 landings in 12; the join's own add and bits, without the join's kernel or its fence); "all": also
# into the running sum the MoE input mix adds the attention output to in place (the other landings; the same sum with
# the two additions in the other order). The hook records the layer's operands after its _pre_attn_norm. "0": off.
OPERAND = (os.environ.get("K31_LATE_OPERAND", "0").strip() or "0").replace("1", "all")
if OPERAND not in ("0", "block", "all"):
    raise RuntimeError(f"K31_LATE_OPERAND={OPERAND!r}: 0, block or all")
# K31_LATE_STAGER (with the lockstep and K31_LATE_LAG=2; the late tier's speed plan #1, window JOINU3 12-18: 5.1 us
# a delta join under main's event wait and late.add): a delta join (a landing added into the attention output, 10 of
# 12) runs as a stager on the main stream (late.stage_add) instead of main's wait for the landing's event and late.add.
# S_land releases the job's flag with the forward's number (the lockstep's seq) once the landing GEMV has written z
# (late.release); the stager, a programmatic launch between o_proj and the AttnRes, acquires it and adds the same bits,
# so the AttnRes keeps one predecessor (a launch with two has full edges only: docs/hq.md). "1": late.add's grid (56
# programs at 8 rows, JOINU3's better form; window BUNIT 12-18: from 28 spinning programs up, the landing's cluster
# GEMV did not run until the stager gave up); "row": one program a row. A block's end (the stored block, a plain fence
# after) and K31_LATE_OPERAND's joins keep the event wait. Main no longer waits for S_land at a delta join, so the
# tensors the job keeps stay referenced until the forward's end (its late streams joined). "0": off. Experimental, not
# for serving: a wait that gives up is only counted and logged (no rollback: one station alone giving up fails both
# over to HOME at the next input checksum, both alike drop the share silently), and a spinning wait has no guarantee
# that the landing it waits for gets the SMs to run (a review late-11).
STAGER = os.environ.get("K31_LATE_STAGER", "0").strip() or "0"
if STAGER not in ("0", "1", "row"):
    raise RuntimeError(f"K31_LATE_STAGER={STAGER!r}: 0, 1 or row")
STAGER_TMO_US = float(os.environ.get("K31_LATE_STAGER_TMO_US", "100000") or 100000)   # (in polls of ~0.25 us: late.stage_add)
STAGER_CARVE = os.environ.get("K31_LATE_STAGER_CARVE", "0") == "1"   # (the stager asks for the full shared-memory split: late._carve)
RECV_BLOCKS = int(os.environ.get("K31_LATE_RECV_BLOCKS", "0") or 0)
if not 0 <= RECV_BLOCKS <= 8:
    raise RuntimeError(f"K31_LATE_RECV_BLOCKS={RECV_BLOCKS}: 0 (the transport's rule) or 1..8")
# K31_LATE_STAMPS=1 (design review 25 section 2: the profiler sees a replayed graph as one node): each late piece's GPU
# timer at its start and end (late.cu kst_*: the late kernels themselves, the message, the receive, the up GEMV and
# the u sum by one-thread stamp kernels around them), for the forwards the lockstep's phase stamps latch
# (K31_LS_STAMP_MASK), into a ring of KST_RING forwards; the lockstep's monitor appends the ring to
# DUMP_DIR/late-kst-ROLE.bin every K31_LS_STAMP_DUMP_S (duo/win/late_kst.py reads it)
KSTAMPS = os.environ.get("K31_LATE_STAMPS", "0") == "1"
# K31_LATE_STREAMS (K31_LATE_LAG=2; window LTG3b's a0 floor, 12-17: +36.7 us a layer, main's join waiting for the late
# stream): 2 (the default) runs a job's landing (the receive, the landing, z, the operand add) on a stream of its own,
# S_land, after only its take (the rows it sends, an event) and main's in_proj or receiver; the post, the take, the send
# and u's sum stay on the late stream (S_take). One stream (1, as before) queued the landing of J behind J's send and
# the previous layer's u sum: it started 53.6 us into a KDA layer's attention, whose whole length is 56.5 without the
# tier. K31_LATE_PRIO: both streams' priority (default -1, the highest torch offers: their small kernels get SMs ahead
# of main's; in KDA layers the send took 22.7 us beside the attention against 7.6 in full-attention layers); 0: normal.
STREAMS = int(os.environ.get("K31_LATE_STREAMS", "2") or 2)
PRIO = int(os.environ.get("K31_LATE_PRIO", "-1") or 0)
# K31_LATE_SENDFUSE=1 (K31_LATE_ANY's take; off by default): the take writes its rows into the late channel's send slot
# too, and the send only writes the trailer and rings (duok_x_send3 with no source: one block, no copy). Window LTG3b's
# send took 22.7 us beside a KDA attention against 7.6 beside a full one, its system fence plausibly queued behind the
# KDA-by-heads sends' traffic (the RTX band's send: 5-6 us alone, 21-37 beside the stager's C2C stream); fused,
# the message is complete as the take ends and rung right after it, before the attention's traffic. The same bytes.
SENDFUSE = os.environ.get("K31_LATE_SENDFUSE", "0") == "1"
# K31_LATE_LAND_AFTER_SEND=1 (a diagnostic, off by default; a review 12-17): with two streams J's landing waits for this
# station's send too, not only its take (the one-stream order: a receive never polls before its own station's send)
LAND_AFTER_SEND = os.environ.get("K31_LATE_LAND_AFTER_SEND", "0") == "1"
KST_RING = 64
KS = {"post": 0, "take": 1, "send": 2, "recv": 3, "land": 4, "gemv": 5, "usum": 6}


def _roww(spec: str) -> list:
    """K31_LATE_ROWW "w0,w1,...": each row position's weight in the plan's energy (weight^2 x w_t; the chance a call's
    row t is kept: 1 for the verified row, then the drafts' cumulative acceptance), at most 8 values, each in [0, 1],
    the last repeated to row 8. "" (the default): every row alike, the plan as before (the same bits)."""
    if not spec.strip():
        return []
    v = [float(x) for x in spec.split(",") if x.strip()]
    if not 1 <= len(v) <= 8 or not all(0.0 <= x <= 1.0 for x in v):
        raise RuntimeError(f"K31_LATE_ROWW={spec!r}: one to eight weights in [0, 1]")
    return (v + [v[-1]] * 8)[:8]


ROWW = _roww(os.environ.get("K31_LATE_ROWW", ""))
# K31_LATE_ROWW_T: the largest call (rows) that takes the weights. They are one conversation's, its verified row first; a call
# of several conversations starts over at each one's first row, so there every row counts alike.
ROWW_T = int(os.environ.get("K31_LATE_ROWW_T", "5"))
FLAGS = 1                     # CPUJOB_OUT_BF16: each record's output rounded to bfloat16 before the sum (MegaMoE's order)
E_MIN = -100                  # lowest block exponent of the int8 activations
SITU_ALPHA, SITU_BETA = 4.0, 25.0          # config.json: activation_situ_beta, activation_situ_linear_beta (band.py)
ATTN_RES_BLOCK = 12
STATE_WORDS = ("seq", "tag", "n_jobs", "n_recs", "n_added", "n_timeout", "n_error", "n_empty", "n_down", "wait_ns",
               "wait_max", "t_pub", "n_rows")
POOL_STATE = ("running", "done", "abandoned", "refused", "job_ns", "picks", "max_ns", "stale")
LAYOUT = ("bytes", "door", "state", "done", "job", "job_bytes", "x", "x_stride", "res", "res_bytes", "nslot", "pmax",
          "maxt", "h", "kb", "magic", "job_size", "off_slot", "off_w", "state_bytes", "threads",
          # the anytime job's (cpustage_seg2.h, K31_LATE_ANY)
          "taken", "cand", "cand_bytes", "prefix", "prefix_bytes", "prog_off", "capmax", "cmax", "cand_size", "lh")
V = ctypes.c_void_p
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


class _Send(ctypes.Structure):
    _fields_ = [("seg", V), ("st", V), ("lslot", V), ("lw", V), ("x", V), ("T", ctypes.c_int),
                ("layer", ctypes.c_int), ("flags", ctypes.c_int), ("e_min", ctypes.c_int), ("alpha", ctypes.c_float),
                ("beta", ctypes.c_float), ("slot", ctypes.c_int)]


class _Land(ctypes.Structure):
    _fields_ = [("seg", V), ("st", V), ("u", V), ("v_dev", V), ("mfix", V), ("g", V), ("xl", V), ("coef", V),
                ("T", ctypes.c_int), ("v_bf16", ctypes.c_int), ("eps", ctypes.c_float), ("layer", ctypes.c_int),
                ("timeout_ns", ctypes.c_ulonglong)]


class _Take(ctypes.Structure):
    _fields_ = [("seg", V), ("st", V), ("mfix", V), ("vout", V), ("T", ctypes.c_int), ("layer", ctypes.c_int),
                ("timeout_ns", ctypes.c_ulonglong), ("slot", ctypes.c_int), ("lcount", V), ("lmask", V), ("cids", V),
                ("cw", V), ("cmean", V), ("ne", ctypes.c_int)]


class _Usum(ctypes.Structure):
    _fields_ = [("own", V), ("peer", V), ("u", V), ("T", ctypes.c_int), ("flow", ctypes.c_int)]


class _Post(ctypes.Structure):
    _fields_ = [("seg", V), ("st", V), ("ids", V), ("w", V), ("rows", V), ("row_map", V), ("bank_map", V),
                ("band_map", V), ("roww", V), ("x", V), ("cnt", V), ("T", ctypes.c_int), ("layer", ctypes.c_int),
                ("flags", ctypes.c_int), ("e_min", ctypes.c_int), ("alpha", ctypes.c_float), ("beta", ctypes.c_float),
                ("slot", ctypes.c_int), ("lfrom", ctypes.c_int), ("lto", ctypes.c_int), ("cap", ctypes.c_int),
                ("ne", ctypes.c_int), ("ids64", ctypes.c_int), ("w_bf16", ctypes.c_int)]


class _TakeP(ctypes.Structure):
    _fields_ = [("seg", V), ("st", V), ("vout", V), ("lhist", V), ("timeout_ns", ctypes.c_ulonglong),
                ("T", ctypes.c_int), ("layer", ctypes.c_int), ("slot", ctypes.c_int), ("final_wait", ctypes.c_int),
                ("send", V)]


class Lib:
    """liblate.so (csrc/late.cu): the kernels, the segment's mapping, its layout, and the host twins."""

    def __init__(self, path: str = LIB):
        self.lib = ctypes.CDLL(path)
        L = self.lib
        L.late_send.argtypes = [ctypes.POINTER(_Send), V, ctypes.c_int]
        L.late_land.argtypes = [ctypes.POINTER(_Land), V, ctypes.c_int]
        L.late_take.argtypes = [ctypes.POINTER(_Take), V, ctypes.c_int]       # the lockstep's form (docs/late-tier.md)
        L.late_usum.argtypes = [ctypes.POINTER(_Usum), V, ctypes.c_int]
        self.any = hasattr(L, "late_post")                                  # (the anytime job's kernels)
        if self.any:
            L.late_post.argtypes = [ctypes.POINTER(_Post), V, ctypes.c_int]
            L.late_takep.argtypes = [ctypes.POINTER(_TakeP), V, ctypes.c_int]
        self.kst = hasattr(L, "late_set_stamps")                            # (K31_LATE_STAMPS)
        if self.kst:
            L.late_set_stamps.argtypes = [V, V, V, ctypes.c_ulonglong, ctypes.c_ulonglong]
            L.late_kstamp.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, V]
        L.late_map.argtypes = [V, ctypes.c_longlong, ctypes.POINTER(V)]
        L.late_unmap.argtypes = [V]
        L.late_layout.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
        L.late_host_quant_rows.argtypes = [V, ctypes.c_int, ctypes.c_int, V, V]
        L.late_host_header.argtypes = [ctypes.c_ulonglong, ctypes.c_int, ctypes.c_int, V, V, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_float, ctypes.c_float, V]
        L.late_host_coef.argtypes = [V, ctypes.c_int, ctypes.c_float, V]
        L.late_host_get.argtypes = [V, ctypes.c_longlong]
        L.late_host_get.restype = ctypes.c_ulonglong
        L.late_host_set.argtypes = [V, ctypes.c_longlong, ctypes.c_ulonglong]
        L.late_host_wait.argtypes = [V, ctypes.c_longlong, ctypes.c_ulonglong, ctypes.c_longlong]
        out = (ctypes.c_longlong * 32)()
        L.late_layout(out)
        self.layout = {k: int(out[i]) for i, k in enumerate(LAYOUT)}
        lo = self.layout
        assert lo["maxt"] == late.MAXT and lo["pmax"] == late.PMAX and lo["h"] == late.H, "cpustage_seg2.h constants"
        assert lo["state_bytes"] == 8 * 16, "late state block"

    def send(self, seg, st, lslot, lw, x, T: int, layer: int, stream=None, flags: int = FLAGS, e_min: int = E_MIN,
             alpha: float = SITU_ALPHA, beta: float = SITU_BETA, pdl: bool = PDL, slot: int = 0) -> None:
        """slot: the state's tag word the job's tag goes to (0 tag, 1 tag2: K31_LATE_LAG=2's odd layers)"""
        a = _Send(seg, st.data_ptr(), lslot.data_ptr(), lw.data_ptr(), x.data_ptr(), int(T), int(layer), int(flags),
                  int(e_min), float(alpha), float(beta), int(slot))
        s = torch.cuda.current_stream() if stream is None else stream
        rc = self.lib.late_send(ctypes.byref(a), V(s.cuda_stream), 1 if pdl else 0)
        if rc != 0:
            raise RuntimeError(f"K31 late: send launch failed ({rc})")

    def land(self, seg, st, u, v_dev, mfix, g, xl, coef, T: int, eps: float, layer: int, timeout_us: float,
             stream=None, pdl: bool = PDL) -> None:
        """seg None: the rows come from v_dev (float32 or bf16 [T, 3584]) instead of the pool."""
        a = _Land(seg, st.data_ptr() if st is not None else None, u.data_ptr(),
                  v_dev.data_ptr() if v_dev is not None else None, mfix.data_ptr() if mfix is not None else None,
                  g.data_ptr(), xl.data_ptr(), coef.data_ptr(), int(T),
                  1 if (v_dev is not None and v_dev.dtype == torch.bfloat16) else 0, float(eps), int(layer),
                  int(timeout_us * 1000))
        s = torch.cuda.current_stream() if stream is None else stream
        rc = self.lib.late_land(ctypes.byref(a), V(s.cuda_stream), 1 if pdl else 0)
        if rc != 0:
            raise RuntimeError(f"K31 late: landing launch failed ({rc})")

    def take(self, seg, st, mfix, vout, T: int, layer: int, timeout_us: float, stream=None, pdl: bool = PDL,
             slot: int = 0, lcount=None, cm=None) -> None:
        """The lockstep's form: the bounded wait, then vout [T, 3584] bf16 = bf16(rows - mfix) for a job that is done,
        zeros for one that is late, refused, absent or another layer's (the message this station sends and lands).
        slot: the state's tag word the job's tag is in (as send's). lcount: int64 [128, 2] or None, per layer the jobs
        taken and those landed. cm (K31_LATE_LAG=2): (lmask int32 [8, 16], ids int32 [8, 16], w float32 [8, 16], the
        cut-mean table bf16 [896, 3584]): the mean fix computed in the take (mfix then None)."""
        lm, ci, cw, cmt = cm if cm is not None else (None, None, None, None)
        if cmt is not None:
            assert cmt.dtype == torch.bfloat16 and cmt.is_contiguous() and cmt.shape[1] == late.H, "the cut-mean table"
            assert lm.dtype == ci.dtype == torch.int32 and cw.dtype == torch.float32 and lm.shape[-1] == late.K
        a = _Take(seg, st.data_ptr(), mfix.data_ptr() if mfix is not None else None, vout.data_ptr(), int(T), int(layer),
                  int(timeout_us * 1000), int(slot), lcount.data_ptr() if lcount is not None else None,
                  lm.data_ptr() if lm is not None else None, ci.data_ptr() if ci is not None else None,
                  cw.data_ptr() if cw is not None else None, cmt.data_ptr() if cmt is not None else None,
                  int(cmt.shape[0]) if cmt is not None else 0)
        s = torch.cuda.current_stream() if stream is None else stream
        rc = self.lib.late_take(ctypes.byref(a), V(s.cuda_stream), 1 if pdl else 0)
        if rc != 0:
            raise RuntimeError(f"K31 late: take launch failed ({rc})")

    def usum(self, own, peer, u, T: int, flow: bool, stream=None, pdl: bool = PDL) -> None:
        """u [T, 3584] bf16 = bf16(own + peer): own [T, 3584] bf16 (this station's partial), peer the address of the
        peer's partial as it landed (the flow layout of K31_FIN_PARTS, or [T, 3584] bf16 with flow False)."""
        a = _Usum(own.data_ptr(), int(peer) if not isinstance(peer, torch.Tensor) else peer.data_ptr(), u.data_ptr(),
                  int(T), 1 if flow else 0)
        s = torch.cuda.current_stream() if stream is None else stream
        rc = self.lib.late_usum(ctypes.byref(a), V(s.cuda_stream), 1 if pdl else 0)
        if rc != 0:
            raise RuntimeError(f"K31 late: usum launch failed ({rc})")

    def post(self, seg, st, ids, w, rows, row_map, bank_map, band_map, roww, x, T: int, layer: int, cap: int,
             lfrom: int = 0, lto: int = 16, stream=None, cnt=None, slot: int = 0, flags: int = FLAGS,
             e_min: int = E_MIN, alpha: float = SITU_ALPHA, beta: float = SITU_BETA, pdl: bool = PDL) -> None:
        """The anytime post (late_post, K31_LATE_ANY): the call's candidate picks (ids [T, 16] int32 / int64, w [T, 16]
        float32 / bf16, unitk's rows [T, 16] int32, the expert maps int32 [896]; band_map and roww may be None) and its
        latent rows x [T, 3584] bf16 into job slot seq % NSLOT, then the door; cap: the records the pool may compute."""
        for t, n in ((ids, "ids"), (w, "w"), (rows, "rows"), (x, "x")):
            assert t.is_contiguous(), f"late_post: {n} must be contiguous"
        assert ids.dtype in (torch.int32, torch.int64) and w.dtype in (torch.float32, torch.bfloat16) and \
            rows.dtype == torch.int32 and x.dtype == torch.bfloat16 and ids.shape[-1] == late.K, "late_post inputs"
        a = _Post(seg, st.data_ptr(), ids.data_ptr(), w.data_ptr(), rows.data_ptr(), row_map.data_ptr(),
                  bank_map.data_ptr(), band_map.data_ptr() if band_map is not None else None,
                  roww.data_ptr() if roww is not None else None, x.data_ptr(),
                  cnt.data_ptr() if cnt is not None else None, int(T), int(layer), int(flags), int(e_min),
                  float(alpha), float(beta), int(slot), int(lfrom), int(lto), int(cap), int(row_map.numel()),
                  1 if ids.dtype == torch.int64 else 0, 1 if w.dtype == torch.bfloat16 else 0)
        s = torch.cuda.current_stream() if stream is None else stream
        rc = self.lib.late_post(ctypes.byref(a), V(s.cuda_stream), 1 if pdl else 0)
        if rc != 0:
            raise RuntimeError(f"K31 late: post launch failed ({rc})")

    def takep(self, seg, st, vout, T: int, layer: int, stream=None, slot: int = 0, lhist=None, final_wait: bool = False,
              timeout_us: float = 0.0, pdl: bool = PDL, oracle: bool = False, send=None) -> None:
        """The anytime take (late_takep): the job's progress word read once, its prefix (the pool's bf16(S_k - M_k))
        into vout [T, 3584] bf16 or zeros, the taken word written. lhist: int64 [128, LH] or None (per layer: jobs, the
        count taken at each k, final-wait timeouts). final_wait: the test modes' wait for the final prefix. send: the
        late channel's send slot (an address; K31_LATE_SENDFUSE): the same rows written there too."""
        a = _TakeP(seg, st.data_ptr(), vout.data_ptr(), lhist.data_ptr() if lhist is not None else None,
                   int(timeout_us * 1000), int(T), int(layer), int(slot), 2 if oracle else (1 if final_wait else 0),
                   send)
        s = torch.cuda.current_stream() if stream is None else stream
        rc = self.lib.late_takep(ctypes.byref(a), V(s.cuda_stream), 1 if pdl else 0)
        if rc != 0:
            raise RuntimeError(f"K31 late: prefix take launch failed ({rc})")

    def set_stamps(self, tab, step, steps, mask: int, ring: int) -> None:
        """K31_LATE_STAMPS: tab int64 [ring, 128, 8, 4] and steps int64 [ring] (device), step the lockstep's step
        counter (device int64); tab None turns them off."""
        rc = self.lib.late_set_stamps(V(tab.data_ptr()) if tab is not None else None,
                                      V(step.data_ptr()) if step is not None else None,
                                      V(steps.data_ptr()) if steps is not None else None, int(mask), int(ring))
        if rc != 0:
            raise RuntimeError(f"K31 late: the stamps could not be set ({rc})")

    def kstamp(self, layer: int, kid: int, which: int, stream) -> None:
        rc = self.lib.late_kstamp(int(layer), int(kid), int(which), V(stream.cuda_stream))
        if rc != 0:
            raise RuntimeError(f"K31 late: a stamp launch failed ({rc})")

    # host twins (CPU tests)
    def host_quant_rows(self, x: torch.Tensor, e_min: int = E_MIN):
        xf = np.ascontiguousarray(x.float().cpu().numpy(), dtype=np.float32)
        T = xf.shape[0]
        xq = np.zeros((T, late.H), dtype=np.uint8)
        xe = np.zeros((T, late.H // 32), dtype=np.uint8)
        self.lib.late_host_quant_rows(xf.ctypes.data, T, e_min, xq.ctypes.data, xe.ctypes.data)
        return xq, xe

    def host_header(self, seq: int, layer: int, T: int, lslot, lw, flags: int = FLAGS, e_min: int = E_MIN,
                    alpha: float = SITU_ALPHA, beta: float = SITU_BETA) -> bytes:
        ls = np.ascontiguousarray(np.asarray(lslot, dtype=np.int32).reshape(-1)[:late.PMAX])
        w = np.ascontiguousarray(np.asarray(lw, dtype=np.float32).reshape(late.PMAX, late.MAXT))
        out = np.zeros(self.layout["job_bytes"], dtype=np.uint8)
        self.lib.late_host_header(seq, layer, T, ls.ctypes.data, w.ctypes.data, flags, e_min, alpha, beta,
                                  out.ctypes.data)
        return out.tobytes()

    def host_coef(self, sums, rows: bool, eps: float):
        s = np.ascontiguousarray(np.asarray(sums, dtype=np.float32))
        c = np.zeros(4, dtype=np.float32)
        self.lib.late_host_coef(s.ctypes.data, 1 if rows else 0, eps, c.ctypes.data)
        return c


class Segment:
    """The pool's mailbox (cpustage_seg2.h): the pool uses the host address, the kernels the device pointer of the
    same pinned pages. Segment(lib): new anonymous zeroed pages pinned with late_map (tests, with a stand-in pool);
    Segment.attach(lib, pool): the pages of the engine's pool (cpupool.CpuPool), mapped by pool.map_device()."""

    def __init__(self, lib: Lib):
        self.lib = lib
        lo = lib.layout
        self.lo = lo
        self.nbytes = lo["bytes"]
        self.buf = mmap.mmap(-1, self.nbytes)
        self.u8 = np.frombuffer(self.buf, dtype=np.uint8)
        self.host = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        dptr = V()
        rc = lib.lib.late_map(V(self.host), self.nbytes, ctypes.byref(dptr))
        if rc != 0:
            raise RuntimeError(f"K31 late: pinning the pool segment failed (CUDA error {rc})")
        self.dev = dptr.value

    @classmethod
    def attach(cls, lib: Lib, pool, dev: int = None) -> "Segment":
        """The segment of a cpupool.CpuPool (its buffer and host address); dev: its device pointer (default
        pool.map_device(), which pins the pages; the CPU tests' emulated kernels pass the host address)."""
        seg = cls.__new__(cls)
        seg.lib, seg.lo, seg.nbytes = lib, lib.layout, lib.layout["bytes"]
        seg.buf, seg.u8, seg.host = pool.buf, pool.u8, pool.addr
        seg.dev = int(dev) if dev is not None else int(pool.map_device())
        return seg

    def get(self, off: int) -> int:
        return int(self.lib.lib.late_host_get(V(self.host), off))

    def set(self, off: int, v: int) -> None:
        self.lib.lib.late_host_set(V(self.host), off, v)

    def wait(self, off: int, v: int, timeout_s: float) -> bool:
        return self.lib.lib.late_host_wait(V(self.host), off, v, int(timeout_s * 1e9)) == 0

    def done_off(self, slot: int) -> int:
        return self.lo["done"] + 128 * slot

    def job_off(self, slot: int) -> int:
        return self.lo["job"] + slot * self.lo["job_bytes"]

    def x_off(self, slot: int) -> int:
        return self.lo["x"] + slot * self.lo["x_stride"]

    def res_off(self, slot: int) -> int:
        return self.lo["res"] + slot * self.lo["res_bytes"]

    def rows(self, slot: int, T: int) -> np.ndarray:
        """The result slot's first T rows (float32 [T, 3584], a view of the host pages)."""
        return np.frombuffer(self.buf, dtype=np.float32, count=T * late.H, offset=self.res_off(slot)).reshape(T, late.H)

    # the anytime job's words and buffers (cpustage_seg2.h, K31_LATE_ANY)
    def prog_off(self, slot: int) -> int:
        return self.done_off(slot) + self.lo["prog_off"]

    def taken_off(self, slot: int) -> int:
        return self.lo["taken"] + 128 * slot

    def cand_off(self, slot: int) -> int:
        return self.lo["cand"] + slot * self.lo["cand_bytes"]

    def prefix(self, slot: int, k: int, T: int) -> np.ndarray:
        """Prefix k (1-based) of the slot's job: its first T rows (bf16 bits as int16 [T, 3584], a view of the pages)."""
        off = self.lo["prefix"] + (slot * self.lo["capmax"] + k - 1) * self.lo["prefix_bytes"]
        return np.frombuffer(self.buf, dtype=np.int16, count=T * late.H, offset=off).reshape(T, late.H)

    def pool_state(self) -> dict:
        return {k: self.get(self.lo["state"] + 8 * i) for i, k in enumerate(POOL_STATE)}


def _late_map(path: str) -> dict:
    """K31_LATE_MAP: {layer: records} from {"<layer>": n}, {"layers": {...}} or a round-13 plan {"<layer>": {"late": n}}."""
    raw = json.load(open(path))
    raw = raw.get("layers", raw)
    out = {}
    for k, v in raw.items():
        n = v.get("late", 0) if isinstance(v, dict) else v
        out[int(k)] = int(n)
    return out


class Tier:
    """The engine's late tier: the segment, the pool, the device state and buffers, and the per-call steps."""

    fused = False                    # (hook: the lean receiver gives no y; its calls take the transform's path)

    def __init__(self, dev, lib: Lib, seg: Segment, pool=None):
        self.dev = dev
        self.lib, self.seg, self.pool = lib, seg, pool
        self.st = torch.zeros(16, dtype=torch.int64, device=dev)          # LateState (late.cu)
        # the job sequence continues above the door and every done tag (cpupool.CpuPool.next_seq): a sender that
        # restarted below a published tag could match a stale done line
        self.st[0] = (pool.next_seq() - 1) if hasattr(pool, "next_seq") else self._door_seq()
        self.lslot = torch.full((late.PMAX,), -1, dtype=torch.int32, device=dev)
        self.lw = torch.zeros((late.PMAX, late.MAXT), dtype=torch.float32, device=dev)
        self.lmask = torch.full((late.MAXT, late.K), -1, dtype=torch.int32, device=dev)
        self.count = torch.zeros(1, dtype=torch.int64, device=dev)       # late picks planned
        # K31_LATE_ROWW: the plan's row weights (None: every row alike)
        self.roww = torch.tensor(ROWW, dtype=torch.float32, device=dev) if ROWW else None
        self.mfix = torch.zeros((late.MAXT, late.H), dtype=torch.float32, device=dev)
        self.xl = torch.zeros((late.MAXT, late.H), dtype=torch.bfloat16, device=dev)
        self.coef = torch.zeros((late.MAXT, 4), dtype=torch.float32, device=dev)
        self.z = torch.zeros((late.MAXT, 7168), dtype=torch.float32, device=dev)
        self.fence = torch.zeros(1, dtype=torch.int32, device=dev)      # join's plain kernel after a block-end add
        self.stream = torch.cuda.Stream(device=dev, priority=PRIO) if PRIO else torch.cuda.Stream(device=dev)
        self.cfg: dict = {}          # layer -> (records, rank from, rank to, timeout us)
        # The late stream reads tensors of the main stream (the router's picks, unitk's rows, the latent rows, u, y):
        # they stay referenced until main has joined the late stream, or the caching allocator could give their memory
        # to a later main-stream tensor while the late stream still reads it (as hook's _FIN["keep"])
        self.sent = None             # (layer, T, event, mfix or None, kept tensors) of the job this call's layer sent
        self.pend = None             # (layer, T, event, y, kept tensors) of a landing the next layer joins
        self.n_join = self.n_drop = 0
        self.t_log = time.time()
        self.host_st = torch.zeros(16, dtype=torch.int64).pin_memory()
        self.host_cnt = torch.zeros(1, dtype=torch.int64).pin_memory()
        self.log_ev = None
        # the pool's watch (_pool_watch): the last look, the door and the pool's progress then, since when the pool has
        # taken no job, whether it is down or stuck now, when that was last said; steps seen with it down or stuck
        self.pw = {"t": 0.0, "door": -1, "prog": -1, "moved": time.time(), "bad": "", "since": 0.0, "said": 0.0}
        self.n_pool_down = 0

    def _pool_watch(self) -> None:
        """Twice a second at most (host reads of the pool's counters and the door): a WARNING at once when the pool is
        down (stopped) or stuck (jobs posted and none taken for POOL_WARN_S), again each minute while it lasts, and a
        line when it serves again; self.n_pool_down counts the engine steps seen meanwhile (tick). The engine looks only
        while it steps, so the first look after it stood idle is a new baseline (unless the pool was down or stuck
        before): otherwise the idle time would read as time without a job taken when that look meets a job just posted."""
        now = time.time()
        gap = now - self.pw["t"]
        if gap < 0.5:
            return
        self.pw["t"] = now
        try:
            ps = self.pool.stats() if hasattr(self.pool, "stats") else self.seg.pool_state()
            door = self._door_seq()
        except Exception:  # noqa: BLE001  (a reporting path: never in the forward's way)
            return
        prog = sum(int(ps.get(k, 0)) for k in ("done", "abandoned", "stale", "refused", "any_jobs"))
        if self.pw["door"] < 0 or (gap > 2.0 and not self.pw["bad"]):   # (the first look, or the first after an idle
            self.pw.update(door=door, prog=prog, moved=now)             #  engine: the baseline)
            return
        if prog != self.pw["prog"] or door == self.pw["door"]:   # (it took a job, or nothing new was posted)
            self.pw["moved"] = now
        posted = door != self.pw["door"]
        self.pw["door"], self.pw["prog"] = door, prog
        bad = ("down (stopped)" if not ps.get("running", 1) and posted else
               f"stuck (jobs posted, none taken for {now - self.pw['moved']:.0f} s)"
               if now - self.pw["moved"] > POOL_WARN_S else "")
        if bad and (not self.pw["bad"] or now - self.pw["said"] > 60.0):
            _LOG(f"WARNING late tier: the Grace pool is {bad}: this station's late shares are zeros until it serves "
                 f"again (both stations land the same message, so they stay in step; the answers lose the late tier's "
                 f"accuracy); {self.n_pool_down} engine steps so far")
            self.pw["said"] = now
            if not self.pw["bad"]:
                self.pw["since"] = now
        elif not bad and self.pw["bad"]:
            _LOG(f"late tier: the Grace pool serves again after {now - self.pw['since']:.0f} s ({self.n_pool_down} "
                 f"engine steps in all with it down or stuck)")
        self.pw["bad"] = bad

    def _door_seq(self) -> int:
        return self.seg.get(self.seg.lo["door"]) >> 16

    def row_weights(self, T: int):
        """The plan's row weights (K31_LATE_ROWW) for a call of T rows, or None (every row alike): a call of more than
        K31_LATE_ROWW_T rows is no single conversation's plain step."""
        return self.roww if T <= ROWW_T else None

    # ---------------------------------------------------------------------------------------------- per call
    def flush(self, main) -> None:
        """A send or a landing nobody consumed (its layer took another path): join it on main and drop it, so that every
        fork of the late stream is joined in the same forward (a CUDA graph capture must end with none open)."""
        for k in ("sent", "pend"):
            p = getattr(self, k)
            if p is not None:
                main.wait_event(p[2])
                setattr(self, k, None)
                self.n_drop += 1

    def post(self, st, x, topk_ids, topk_weights, rows, main, ld_ev=None, breakable: bool = False, call: int = 0,
             sub: bool = False, front_ev=None) -> None:
        """After unitk (rows = its row ids): this call's late job, on the late stream. (call, sub: the call's index
        and whether it is a split batch's; LsTier posts for a layer's whole call only. front_ev: the routing front's
        event when it ran on another stream than main (K31_HQ's aux): the picks, weights and row ids are its)"""
        self.flush(main)
        cfg = self.cfg.get(st.idx)
        T = topk_ids.shape[0]
        if cfg is None or cfg[0] <= 0 or T > late.MAXT or breakable or x.dim() != 2 or not x.is_contiguous() or \
                x.dtype != torch.bfloat16 or rows.dtype != torch.int32:
            return
        n, lfrom, lto, _ = cfg
        ls = self.stream
        ls.wait_stream(main)                              # the router's picks and unitk's rows
        if front_ev is not None:                          # (the front beside the merged kernel wrote them)
            ls.wait_event(front_ev)
        with torch.cuda.stream(ls):
            late.plan(topk_ids, topk_weights, st.row_map, st.bank_map, rows, lfrom, lto, n, self.lslot, self.lw,
                      self.lmask, self.count, band_map=getattr(st, "band_map", None), roww=self.row_weights(T))
            mfix = None
            if getattr(st, "cut_mean", None) is not None:    # the late picks' share of the on-time mean
                late.mean(self.mfix, self.lmask, topk_ids, topk_weights, st.cut_mean)
                mfix = self.mfix
            if ld_ev is not None:                         # the latent rows (K31_SHARED_SIDE=3's pending down-proj)
                ls.wait_event(ld_ev)
            self.lib.send(self.seg.dev, self.st, self.lslot, self.lw, x, T, st.idx, stream=ls)
            ev = torch.cuda.Event()
            ev.record(ls)
        self.sent = (st.idx, T, ev, mfix, (x, topk_ids, topk_weights, rows))

    def arm(self, idx: int, T: int) -> bool:
        """(LsTier: the lean receiver keeps y_r; this form has no such receiver)"""
        return False

    def rot(self, mod, hidden_states, residual, fin_take):
        """KimiRoutedOutputTransform.forward for a call whose layer sent a job: vLLM's three steps keeping u and y, then
        the landing and the completion GEMV on the late stream. None: not such a call (the caller runs its own path)."""
        s = self.sent
        if s is None:
            return None
        self.sent = None
        idx, T, sev, mfix, keep = s
        main = torch.cuda.current_stream()
        up = getattr(mod, "up_proj", None)
        i8 = getattr(up, "_k31_i8", None)
        norm = getattr(mod, "norm", None)
        if hidden_states.dim() != 2 or hidden_states.shape[0] != T or hidden_states.dtype != torch.bfloat16 or \
                i8 is None or norm is None or getattr(norm, "weight", None) is None:
            main.wait_event(sev)                          # not this call's shape: the job's rows are never read
            self.n_drop += 1
            return None
        fin_take()                                        # the band finish (K31_TAIL1) has written u
        u = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        xn = norm(u)                                      # vLLM's own steps (KimiRoutedOutputTransform.forward with a
        y, _ = up(xn)                                     # quantized up): RMSNorm, up GEMV, residual add
        out = residual.add_(y) if residual is not None else y
        ls = self.stream
        ls.wait_stream(main)                              # u is final (and y exists)
        with torch.cuda.stream(ls):
            self.lib.land(self.seg.dev, self.st, u, None, mfix, norm.weight, self.xl, self.coef, T,
                          float(norm.variance_epsilon), idx, self.cfg[idx][3], stream=ls)
            i8[0](self.xl[:T], self.z[:T])                # z = up(xl): the layer's int8 GEMV, float32 out
            ev = torch.cuda.Event()
            ev.record(ls)
        self.pend = (idx, T, ev, y, (u, keep))
        return out

    def join(self, layer_idx: int, hidden_states, residual):
        """KimiDecoderLayer._post_attn_norm of layer L + 1: the late share of layer L into its attention output, or into
        the stored block state L ended. Returns the hidden states to pass on."""
        p = self.pend
        if p is None or p[0] != layer_idx - 1:
            return hidden_states
        self.pend = None
        L, T, ev, y, _keep = p
        main = torch.cuda.current_stream()
        main.wait_event(ev)
        if hidden_states.dim() != 2 or hidden_states.shape[0] != T:
            self.n_drop += 1
            return hidden_states
        self.n_join += 1
        return self._add(L, layer_idx, hidden_states, residual, self.z[:T], y)

    def _add(self, L: int, at: int, hidden_states, residual, z, y):
        """Layer L's late share joined at layer `at`'s _post_attn_norm (at = L + 1, or L + 2 with K31_LATE_LAG=2): once
        L's AttnRes block is stored (at the layer 12 x (L // 12 + 1), the runner's stored_at) into that stored state,
        res[:, L // 12 + 1, :], in place; before, into the attention output (the block's running sum). Returns the
        hidden states to pass on."""
        if at >= ATTN_RES_BLOCK * (L // ATTN_RES_BLOCK + 1) and residual is not None and residual.dim() == 3:
            late.add(residual[:, L // ATTN_RES_BLOCK + 1, :], z, y, self.coef)      # in place, row-strided
            # The MoE input mix right after this (K31_ATTNRES7's cluster kernel, a programmatic launch) reads the saved
            # blocks before its griddepcontrol.wait, so they must be complete when it launches (attnres7.py). The add
            # lets its dependents launch at its start (K31_PDL), so without the next line the mix can read this block
            # while the add still writes it, old or new by timing: window LTF, input mismatches at 255 layers after a
            # block's last and nowhere else, then plans apart. A plain launch starts only once the add has completed;
            # the mix can overlap that kernel alone.
            self.fence.add_(1)
            return hidden_states
        out = torch.empty_like(hidden_states)
        late.add(hidden_states, z, y, self.coef, out=out)
        return out

    # ---------------------------------------------------------------------------------------------- reporting
    def counters(self) -> dict:
        v = self.st.tolist()
        return {k: int(v[i]) for i, k in enumerate(STATE_WORDS)}

    def tick(self) -> None:
        """Once per engine step (host only, no GPU wait): the pool's watch (a WARNING at once when it is down or stuck),
        and every LOG_S seconds one line of counters."""
        self._pool_watch()
        if self.pw["bad"]:
            self.n_pool_down += 1
        if self.log_ev is not None and self.log_ev.query():
            v = self.host_st.tolist()
            c = {k: int(v[i]) for i, k in enumerate(STATE_WORDS)}
            ps = self.pool.stats() if hasattr(self.pool, "stats") else self.seg.pool_state()
            nl = max(1, c["n_added"] + c["n_timeout"] + c["n_error"] + c["n_down"])
            _LOG(f"late tier: {c['n_jobs']} jobs ({c['n_recs']} records, {int(self.host_cnt[0])} picks), landed "
                 f"{c['n_added']} / timeout {c['n_timeout']} / refused {c['n_error']} / pool down {c['n_down']} / no job "
                 f"{c['n_empty']}, mean wait {c['wait_ns'] / nl / 1e3:.1f} us (max {c['wait_max'] / 1e3:.1f}), rows "
                 f"with a share {c['n_rows']}; pool: done {ps['done']}, abandoned {ps['abandoned']}, stale "
                 f"{ps['stale']}, mean job {ps['job_ns'] / max(1, ps['done']) / 1e3:.1f} us (max "
                 f"{ps.get('max_job_ns', ps.get('max_ns', 0)) / 1e3:.1f})"
                 + (f"; anytime: first record {float(ps['any_first_us']):.1f} us, a record {float(ps['any_record_us']):.1f} us"
                    if ANY and "any_first_us" in ps and "any_record_us" in ps else "")
                 + f"; dropped calls {self.n_drop}; steps with the pool down or stuck {self.n_pool_down}")
            self.log_ev = None
        if self.log_ev is None and time.time() - self.t_log > LOG_S:
            self.t_log = time.time()
            self.host_st.copy_(self.st, non_blocking=True)
            self.host_cnt.copy_(self.count, non_blocking=True)
            self.log_ev = torch.cuda.Event()
            self.log_ev.record()


class LsTier(Tier):
    """K31_LATE with K31_LS (docs/late-tier.md): the lockstep's form. Each station plans and computes its own experts'
    late picks (post, as Tier: its bank map holds its own experts only). After the layer's receiver, on the late stream,
    both stations: late_take (this station's rows less their mean share when its pool is done within K31_LATE_BOUND_US,
    zeros otherwise: decided once, by the station whose pool it is) -> the late message both ways (lockstep late_send /
    late_recv: v = bf16(v_own + v_peer), the same bits on both) -> u, the routed latent sum the receiver normalized
    (late_usum from this station's partial and the peer's as it landed; or the transform's own input) -> late_land on
    device rows (xl, the coefficients) -> z = up(xl). The next layer's _post_attn_norm joins it as Tier does, with y_r,
    the routed up-projection's output before the shared rows (the receiver stores it: duo_up_set_yr). Every input of
    the landing is replicated or sent, so both stations add the same correction; no station waits for the other's pool.
    Only a layer's whole decode call (not a split batch's calls; T <= 8) sends a job, and every such call exchanges its
    message on both stations, rows or zeros. Outside the lockstep (K31_DUO_MODES' HOME) the single-station form."""

    fused = True                     # the lean receiver (duo/upst.cu) stays on: it keeps y_r

    def __init__(self, dev, lib: Lib, seg: Segment, pool=None):
        super().__init__(dev, lib, seg, pool)
        self.ls = None
        self.ls_now = lambda: None   # the lockstep of this forward (hook._ls: None in HOME)
        self.vout = torch.zeros((late.MAXT, late.H), dtype=torch.bfloat16, device=dev)   # the rows this station sends
        self.vsum = torch.zeros_like(self.vout)                                          # bf16(v_own + v_peer)
        self.ub = torch.zeros_like(self.vout)                                            # u (late_usum)
        self.yr = torch.zeros((late.MAXT, 7168), dtype=torch.bfloat16, device=dev)       # y_r (the receiver's)
        self.armed = None            # (layer, T) whose receiver stores y_r
        self.bound, self.miss = BOUND_US, False
        # K31_LATE_LAG=2 (the layer-and-a-half form): the job a layer L posted waits for L + 1's receiver, and its
        # landing for L + 2's join, so two of each are in flight: L's buffers in slot L & 1
        self.lag = LAG
        self.last_moe = None         # (bind: the model's last MoE layer; no job lands past it)
        self.cur = -1                # the layer of the call post() saw last
        self.posted: dict = {}       # L -> {T, ev, mfix, keep, slot, ready, g, eps, i8}: posted, its chain not run yet
        self.pend2: dict = {}        # L -> (T, event, y_r, kept tensors): chained, joined at L + 2
        self.mfix2 = torch.zeros((2, late.MAXT, late.H), dtype=torch.float32, device=dev)
        # the take computes the mean fix (window LTB0: the post's 35-CTA mean beside MegaMoE's launch): per slot, the
        # plan's late mask and the call's picks and weights, kept from the post to the take
        self.lmask2 = torch.full((2, late.MAXT, late.K), -1, dtype=torch.int32, device=dev)
        self.ids2 = torch.zeros((2, late.MAXT, late.K), dtype=torch.int32, device=dev)
        self.w2 = torch.zeros((2, late.MAXT, late.K), dtype=torch.float32, device=dev)
        # per layer, the jobs taken and those landed (late_take adds them; the tick logs them: window LTG3's reading)
        self.lcount = torch.zeros((128, 2), dtype=torch.int64, device=dev)
        self.host_lc = torch.zeros((128, 2), dtype=torch.int64).pin_memory()
        self.lc_ev, self.t_lc = None, time.time()
        self.ub2 = torch.zeros((2, late.MAXT, late.H), dtype=torch.bfloat16, device=dev)
        self.yr2 = torch.zeros((2, late.MAXT, 7168), dtype=torch.bfloat16, device=dev)
        # K31_LATE_STREAMS=2: the landings' stream, and the rows each job sends in its slot (J's landing on S_land reads
        # them while S_take may already take J + 1: one buffer for both would be rewritten under the receive)
        self.two = LAG == 2 and STREAMS == 2
        self.stream2 = (torch.cuda.Stream(device=dev, priority=PRIO) if PRIO else torch.cuda.Stream(device=dev)) \
            if self.two else self.stream
        self.vout2 = torch.zeros((2, late.MAXT, late.H), dtype=torch.bfloat16, device=dev)
        self.used: list = []         # the late streams given work in this forward (_fork), joined at its end
        # K31_LATE_ANY: the post waiting for MegaMoE's launch (K31_LATE_POST=moe), and per layer the jobs taken and how
        # many were taken at each k (late_takep: [jobs, k = 0..4, final-wait timeouts, -])
        self.post_pend = None
        self.n_post_fallback = 0
        self.land_pend: dict = {}    # K31_LATE_LAND=attn: L -> (T, posted entry, its take's event): taken and sent, landing
        #                              behind L + 2's in_proj
        self.kst = self.ksteps = None    # K31_LATE_STAMPS: the ring (attach)
        self.kda_layers = set()      # (bind: the KDA layers, where attn_hook comes)
        self.n_land_fallback = 0
        self.ops = None              # K31_LATE_OPERAND: (layer, its running sum, its stored blocks, block-write) (note_ops)
        self.n_operand = 0
        self.n_fence_op = 0          # (the operand joins' fences)
        self.lhist = torch.zeros((128, 8), dtype=torch.int64, device=dev)
        self.host_lh = torch.zeros((128, 8), dtype=torch.int64).pin_memory()
        self.lh_ev, self.t_lh = None, time.time()
        # K31_LATE_STAGER: per layer, the forward's number its job's z was released with (-1: never; the lockstep's seq
        # starts at 0 and advances before a forward's first exchange), the stager's give-ups, the jobs kept to the end
        self.jflag = torch.full((128,), -1, dtype=torch.int64, device=dev)
        self.stg_err = torch.zeros(1, dtype=torch.int32, device=dev)
        self.host_stg = torch.zeros(1, dtype=torch.int32).pin_memory()
        self.stg_pst = torch.zeros(4, dtype=torch.int32, device=dev)     # (the wait's statistics: late._lstage's pst)
        self.host_pst = torch.zeros(4, dtype=torch.int32).pin_memory()
        self.n_stage = 0
        self.kept: list = []
        # (a review, late-7: z, xl and the coefficients are single buffers; the next landing must wait for the last stager's
        # reads to finish, by a real graph edge, not by the main stream's chain of programmatic launches)
        self.stg_ev = None
        if CHECK:
            self.ck = torch.zeros((4, 2), dtype=torch.int64, device=dev)
            self.chk = torch.zeros((CHECK_N, 5), dtype=torch.int64, device=dev)
            self.chk_n = torch.zeros(1, dtype=torch.int64, device=dev)

    def on_serving(self) -> None:
        """The lockstep's start_serving (quiescent: start-up is over and no forward is in flight), before it restarts
        its counter: K31_LATE_STAGER's flags invalid again (a review, late-7: a release that ran before the counter
        restarts must never match a serving forward's number), and the landing buffers zeroed (start-up's
        single-station warm-up wrote each station's own values there; every landing overwrites them before its join
        reads them, so no bits change, but K31_LATE_CHECK's first record now compares like the others)."""
        self.jflag.fill_(-1)
        for b in (self.z, self.xl, self.coef, self.vsum, self.ub, self.yr, self.ub2, self.yr2):
            b.zero_()
        if STAGER != "0":            # (start-up's waits logged, then the counts restart with serving)
            e, p = int(self.stg_err[0]), self.stg_pst.tolist()
            _LOG(f"late tier stager ({STAGER}) before serving: {e} waits gave up; the wait of program 0: {p[2]} joins, "
                 f"the most polls {p[0]}, {p[1]} joins of at least {late.STAGE_LONG} polls (~1 ms)")
            self.stg_err.zero_()
            self.stg_pst.zero_()

    def attach(self, ls, ls_now) -> None:
        """hook, once the lockstep is connected (it is made after the bind, and its handshake compared digest())."""
        self.ls, self.ls_now = ls, ls_now
        if RECV_BLOCKS and not hasattr(ls.dk, "duok_x_recv_bpc"):
            raise RuntimeError("K31_LATE_RECV_BLOCKS: libduok.so has no duok_x_recv_bpc (rebuild it: duo/build.sh)")
        if KSTAMPS:
            if not self.lib.kst:
                raise RuntimeError("K31_LATE_STAMPS: liblate.so has no late_set_stamps (rebuild it: build.sh)")
            from . import lockstep
            self.kst = torch.zeros((KST_RING, 128, 8, 4), dtype=torch.int64, device=self.dev)
            self.ksteps = torch.full((KST_RING,), -1, dtype=torch.int64, device=self.dev)
            self.lib.set_stamps(self.kst, ls.seq, self.ksteps, lockstep.STAMP_MASK, KST_RING)
            _LOG(f"late tier: K31_LATE_STAMPS: every piece's start and end in the forwards whose step is a multiple of "
                 f"{lockstep.STAMP_MASK + 1}, a ring of {KST_RING}")
        role = "A" if getattr(ls, "me", 0) == 0 else "B"
        if MISS_RANK and MISS_RANK == role:
            self.bound, self.miss = 0.0, True
            _LOG(f"late tier: K31_LATE_MISS_RANK={MISS_RANK}: this station ({role}) sends zeros for every job (its take "
                 f"asks for no layer's job)")

    def _lock(self) -> bool:
        """whether this forward exchanges with the peer: the lockstep this forward (not HOME) and live (serving, or a
        graph being captured: start-up's eager warm-up runs locally on each station and must send nothing)"""
        return self.ls is not None and self.ls_now() is not None and self.ls.live()

    def _fork(self, s) -> None:
        """a late stream given work in this forward (it waited for main, or S_land for the late stream): the forward's
        end joins it whatever is still pending (_join_used), since a CUDA graph capture must end with every fork
        joined. With two streams the joins of the landings' events do not cover the late stream's work after a job's
        take (its send, a u sum): window LTG3c's a0, 12-17 16:5x, "capturing stream has unjoined work" at the first
        decode graph with late jobs (the last job's send)."""
        if not any(u is s for u in self.used):
            self.used.append(s)

    def _join_used(self, main) -> None:
        """every late stream given work in this forward joined on main (and forgotten until the next fork)"""
        for s in self.used:
            main.wait_stream(s)
        self.used = []

    def post(self, st, x, topk_ids, topk_weights, rows, main, ld_ev=None, breakable: bool = False, call: int = 0,
             sub: bool = False, front_ev=None) -> None:
        if st.idx < self.cur:        # (a new forward: a fork an aborted forward left is not this capture's to join)
            self.used = []
            self.stg_ev = None       # (K31_LATE_STAGER: an event of another capture is not this one's to wait on)
        self.cur = st.idx            # (K31_LATE_LAG=2's transform path: the layer of this call)
        if sub or call != 0:         # (a split batch's call: no job; its layer's earlier send or landing is dropped)
            self.flush(main)
            self._flush2(main)
            return
        if self.lag == 1 or not self._lock():      # (HOME and start-up's warm-up: the single station's form, at L + 1)
            super().post(st, x, topk_ids, topk_weights, rows, main, ld_ev, breakable, front_ev=front_ev)
            return
        L = st.idx
        if self.post_pend is not None:              # (K31_LATE_POST=moe and no MegaMoE launch came: launched here)
            self.n_post_fallback += 1
            self.post_launch(main)
        self.flush(main)
        self._flush2(main, older_than=L - 1)        # a job whose chain or landing did not come, on both stations alike
        cfg = self.cfg.get(L)
        T = topk_ids.shape[0]
        if cfg is None or cfg[0] <= 0 or T > late.MAXT or breakable or x.dim() != 2 or not x.is_contiguous() or \
                x.dtype != torch.bfloat16 or rows.dtype != torch.int32 or \
                (self.last_moe is not None and L + 2 > self.last_moe):
            return
        n, lfrom, lto, _ = cfg
        slot = L & 1
        if ANY:                                           # K31_LATE_ANY: every candidate to the pool, which orders them
            self.posted[L] = {"T": T, "ev": None, "mfix": None, "cm": None, "keep": (x, topk_ids, topk_weights, rows),
                              "slot": slot, "ready": False}
            args = (L, st, x, topk_ids, topk_weights, rows, ld_ev, T, slot, min(CAP, n), lfrom, lto, front_ev)
            if POST_AT == "moe":
                self.post_pend = args                     # hook: launched right after MegaMoE's launch (post_launch)
            else:
                self._post_any(main, args)
            return
        ls = self.stream
        ls.wait_stream(main)                              # the router's picks and unitk's rows
        if front_ev is not None:                          # (K31_HQ: the front beside the merged kernel wrote them)
            ls.wait_event(front_ev)
        self._fork(ls)
        with torch.cuda.stream(ls):
            # the plan writes its late mask and the call's picks and weights into the job's slot: the take computes
            # the late picks' share of the on-time mean from them at L + 1's receiver (no mean kernel beside MegaMoE)
            late.plan(topk_ids, topk_weights, st.row_map, st.bank_map, rows, lfrom, lto, n, self.lslot, self.lw,
                      self.lmask2[slot], self.count, band_map=getattr(st, "band_map", None), roww=self.row_weights(T),
                      ids_out=self.ids2[slot], w_out=self.w2[slot])
            cm = None
            if getattr(st, "cut_mean", None) is not None:
                cm = (self.lmask2[slot], self.ids2[slot], self.w2[slot], st.cut_mean)
            if ld_ev is not None:                         # the latent rows (K31_SHARED_SIDE=3's pending down-proj)
                ls.wait_event(ld_ev)
            self.lib.send(self.seg.dev, self.st, self.lslot, self.lw, x, T, L, stream=ls, slot=slot)
            ev = torch.cuda.Event()
            ev.record(ls)
        self.posted[L] = {"T": T, "ev": ev, "mfix": None, "cm": cm, "keep": (x, topk_ids, topk_weights, rows),
                          "slot": slot, "ready": False}

    def post_launch(self, main) -> None:
        """K31_LATE_POST=moe (hook, right after the call's MegaMoE launch): the call's anytime post on the late stream,
        behind everything main holds now, so it runs once MegaMoE has ended and never holds an SM MegaMoE wants
        (design review 25 section 2.1: the post beside MegaMoE's launch cost it ~18 us a layer in window LTB0)."""
        args, self.post_pend = self.post_pend, None
        if args is not None:
            self._post_any(main, args)

    def _post_any(self, main, args) -> None:
        L, st, x, topk_ids, topk_weights, rows, ld_ev, T, slot, cap, lfrom, lto, front_ev = args
        ls = self.stream
        ls.wait_stream(main)                              # the router's picks, unitk's rows (and with "moe", MegaMoE)
        self._fork(ls)
        with torch.cuda.stream(ls):
            if front_ev is not None:                      # F1: under K31_HQ the routing front runs on the merged
                ls.wait_event(front_ev)                   # kernel's aux stream, which main does not wait for by an
            #                                               event (K31_HQ_CHAIN: the stager waits for its word)
            if ld_ev is not None:                         # the latent rows (K31_SHARED_SIDE=3's pending down-proj)
                ls.wait_event(ld_ev)
            self.lib.post(self.seg.dev, self.st, topk_ids, topk_weights, rows, st.row_map, st.bank_map,
                          getattr(st, "band_map", None), self.row_weights(T), x, T, L, cap, lfrom, lto, stream=ls,
                          cnt=self.count, slot=slot, flags=FLAGS | (NODOOR if ORACLE else 0))
            ev = torch.cuda.Event()
            ev.record(ls)
        e = self.posted.get(L)
        if e is not None:
            e["ev"] = ev

    def tick(self) -> None:
        """Tier.tick, then every K31_LATE_LOG_S one line of the per-layer counts (cumulative): "late tier layers:
        L:taken/landed ..." for the layers whose takes ran"""
        super().tick()
        if self.lc_ev is not None and self.lc_ev.query():
            v = self.host_lc.tolist()
            on = [(j, t, a) for j, (t, a) in enumerate(v) if t > 0]
            if on:
                sh = sorted((a / t, j) for j, t, a in on)
                _LOG(f"late tier layers ({len(on)}; the lowest landed shares " + ", ".join(f"{j}: {100 * x:.0f}%"
                                                                                       for x, j in sh[:5])
                     + "): " + " ".join(f"{j}:{t}/{a}" for j, t, a in on))
            if STAGER != "0":        # (K31_LATE_STAGER: the joins launched as stagers, and the waits that gave up)
                p = self.host_pst.tolist()
                _LOG(f"late tier stager ({STAGER}{', the full split' if STAGER_CARVE else ''}): {self.n_stage} delta "
                     f"joins built as stagers (a captured graph's once), {int(self.host_stg[0])} waits gave up "
                     f"(programs whose columns stayed unchanged; logged only: no rollback, the windows stop at any); "
                     f"the wait of program 0: {p[2]} joins, the most polls {p[0]}, {p[1]} joins of at least "
                     f"{late.STAGE_LONG} polls (~1 ms)")
            self.lc_ev = None
        if self.lc_ev is None and time.time() - self.t_lc > LOG_S:
            self.t_lc = time.time()
            self.host_lc.copy_(self.lcount, non_blocking=True)
            if STAGER != "0":
                self.host_stg.copy_(self.stg_err, non_blocking=True)
                self.host_pst.copy_(self.stg_pst, non_blocking=True)
            self.lc_ev = torch.cuda.Event()
            self.lc_ev.record()
        if ANY:                      # "late tier k: L:jobs/k0/k1/k2/k3/k4 ...": how many records each take found
            if self.lh_ev is not None and self.lh_ev.query():
                v = self.host_lh.tolist()
                on = [(j, r) for j, r in enumerate(v) if r[0] > 0]
                if on:
                    tot = [sum(r[1 + k] for _, r in on) for k in range(5)]
                    n = max(1, sum(tot))
                    _LOG(f"late tier k ({len(on)} layers; jobs at k = 0..4: " + " ".join(f"{100 * x / n:.1f}%" for x in tot)
                         + (f"; final waits timed out {sum(r[6] for _, r in on)}" if TAKE != "timed" else "")
                         + (f"; posts launched late {self.n_post_fallback}" if self.n_post_fallback else "") + "): "
                         + " ".join(f"{j}:{r[0]}/" + "/".join(str(r[1 + k]) for k in range(5)) for j, r in on))
                self.lh_ev = None
            if self.lh_ev is None and time.time() - self.t_lh > LOG_S:
                self.t_lh = time.time()
                self.host_lh.copy_(self.lhist, non_blocking=True)
                self.lh_ev = torch.cuda.Event()
                self.lh_ev.record()

    def _flush2(self, main, older_than=None) -> None:
        """K31_LATE_LAG=2: posted jobs and landings that will not be chained or joined any more (older than `older_than`,
        or all): joined on main and dropped, on both stations alike (both take the same paths)"""
        if self.post_pend is not None and (older_than is None or self.post_pend[0] < older_than):
            self.post_pend = None                      # (K31_LATE_POST=moe: a post never launched, its job dropped below)
        for L in [k for k in self.land_pend if older_than is None or k < older_than]:
            self.land_pend.pop(L)                      # (taken and sent, never landed: the late stream's work joined)
            main.wait_stream(self.stream)
            self.n_drop += 1
        if older_than is None:                         # (all of it: both late streams joined, as far as this forward
            self._join_used(main)                      #  gave them work: a stream it never forked is not waited for)
        for d in (self.posted, self.pend2):
            for L in [k for k in d if older_than is None or k < older_than]:
                e = d.pop(L)
                ev = e["ev"] if isinstance(e, dict) else e[1]
                if ev is not None:                  # (K31_LATE_ANY: a post never launched has none)
                    main.wait_event(ev)
                self.n_drop += 1

    def arm(self, idx: int, T: int) -> bool:
        """Before a lean call's receiver (hook, moe_shared_side): whether this call sent a job; then the receiver's next
        launch stores y_r into self.yr (nothing may be launched between the finish and the receiver: this only sets
        the library's pointer for that launch). K31_LATE_LAG=2: also when the previous layer's job waits for its chain
        here (y_r is stored only for this layer's own job, into its slot)."""
        if self.lag == 2 and self._lock():
            mine, prev = self.posted.get(idx), self.posted.get(idx - 1)
            has_mine = mine is not None and mine["T"] == T and not mine["ready"]
            has_prev = prev is not None and prev["T"] == T and prev["ready"]
            if not (has_mine or has_prev):
                return False
            if has_mine:
                self.ls.up.duo_up_set_yr(self.yr2[mine["slot"]].data_ptr())
            self.armed = (idx, T, has_mine, has_prev)
            return True
        s = self.sent
        if s is None or s[0] != idx or s[1] != T or not self._lock():
            return False
        self.ls.up.duo_up_set_yr(self.yr.data_ptr())
        self.armed = (idx, T)
        return True

    def _record(self, idx: int, T: int, u, s, yr=None) -> None:
        """K31_LATE_CHECK: this landing's inputs into the next record (on the late stream, graph-safe): step x 256 +
        layer, the checksums (both words xor-ed) of u, y_r, the previous landing's z and v over the step's real rows"""
        ls = self.ls
        dk = ls.dk
        yr = self.yr[:T] if yr is None else yr
        for i, (t, cols) in enumerate(((u, u.shape[-1]), (yr, yr.shape[-1]),
                                       (self.z[:T], self.z.shape[-1]), (self.vsum[:T], self.vsum.shape[-1]))):
            tt = t if t.is_contiguous() else t.contiguous()
            rc = dk.duok_cksum_rows(s.cuda_stream, tt.data_ptr(), tt.numel(), self.ck[i].data_ptr(), ls.ntok.data_ptr(),
                                    cols, 0)
            if rc:
                raise RuntimeError(f"K31_LATE_CHECK: the checksum launch failed ({rc})")
        key = ls.seq * 256 + (ls.j[idx] + 1)
        row = torch.cat([key, self.ck[:, 0] ^ self.ck[:, 1]]).view(1, 5)
        pos = torch.clamp(self.chk_n, max=CHECK_N - 1)
        self.chk.index_copy_(0, pos, row)
        self.chk_n += 1

    def check_dump(self, path: str) -> int:
        """K31_LATE_CHECK: the records so far to path (int64 rows of 5), from the lockstep's monitor thread: copied on a
        stream of its own into pinned memory (no wait on the engine's streams; the newest records may be torn)"""
        if getattr(self, "_dst", None) is None:
            self._dst = torch.cuda.Stream(device=self.dev)
            self._host = torch.empty((CHECK_N, 5), dtype=torch.int64, pin_memory=True)
            self._hn = torch.empty(1, dtype=torch.int64, pin_memory=True)
        with torch.cuda.stream(self._dst):
            self._hn.copy_(self.chk_n, non_blocking=True)
            self._dst.synchronize()
            n = min(int(self._hn[0]), CHECK_N)
            if n:
                self._host[:n].copy_(self.chk[:n], non_blocking=True)
                self._dst.synchronize()
        self._host[:n].numpy().tofile(path)
        return n

    def _chain(self, idx: int, T: int, mfix, g, eps: float, i8, u=None, own=None, flow: bool = False) -> None:
        """On the late stream: take, the message both ways, u, the landing, z = up(xl)."""
        ls, s = self.ls, self.stream
        self.lib.take(self.seg.dev, self.st, mfix, self.vout, T, -1 if self.miss else idx, self.bound, stream=s,
                      lcount=self.lcount)
        ls.late_send(idx, 0, self.vout[:T], s)
        ls.late_recv(idx, 0, self.vout[:T], self.vsum[:T], s)
        if u is None:
            self.lib.usum(own, ls.lean_landing(idx, 0), self.ub, T, flow, stream=s)
            u = self.ub[:T]
        if CHECK:
            self._record(idx, T, u, s)
        self.lib.land(None, self.st, u, self.vsum[:T], None, g, self.xl, self.coef, T, eps, idx, 0.0, stream=s)
        i8[0](self.xl[:T], self.z[:T])

    def _ks(self, layer: int, piece: str, which: int, s) -> None:
        """K31_LATE_STAMPS: a stamp kernel for a piece that is not a late.cu kernel (start 0, end 1), on stream s"""
        if self.kst is not None:
            self.lib.kstamp(layer, KS[piece], which, s)

    def kst_dump(self, path: str) -> bool:
        """K31_LATE_STAMPS (the lockstep's monitor thread): the ring appended to path, copied on a stream of its own
        (no wait on the engine's streams; a slot being written may be torn: the reader drops ends before starts)."""
        if self.kst is None:
            return False
        if getattr(self, "_kst_stream", None) is None:
            self._kst_stream = torch.cuda.Stream(device=self.dev)
            self._kst_host = torch.empty(self.kst.shape, dtype=torch.int64, pin_memory=True)
            self._ksteps_host = torch.empty(self.ksteps.shape, dtype=torch.int64, pin_memory=True)
        with torch.cuda.stream(self._kst_stream):
            self._kst_host.copy_(self.kst, non_blocking=True)
            self._ksteps_host.copy_(self.ksteps, non_blocking=True)
            self._kst_stream.synchronize()
        import struct
        with open(path, "ab") as f:
            f.write(struct.pack("<dqqqq", time.time(), KST_RING, 128, 8, 4))
            f.write(self._ksteps_host.numpy().tobytes())
            f.write(self._kst_host.numpy().tobytes())
        return True

    def _chain2(self, J: int, T: int) -> None:
        """K31_LATE_LAG=2, on the late stream at J + 1's receiver (or transform): J's take (it looks once, or waits at
        most K31_LATE_BOUND_US; K31_LATE_ANY: the prefix the pool has published), the message both ways, the landing
        from J's u (its slot), z = up_J(xl); J + 2's join adds z + cb y_r. Both stations run it at the same call (each
        only for jobs both posted and readied alike). K31_LATE_LAND=attn: the receive, the landing and z behind
        J + 2's in_proj instead (attn_hook), when J + 2 is a KDA layer."""
        e = self.posted.pop(J)
        slot, ls, s = e["slot"], self.ls, self.stream
        vo = self.vout2[slot] if self.two else self.vout
        send_at = None
        if ANY:                                           # the prefix the pool has published: looked at once
            send_at = ls.late_slot(J, 0) if SENDFUSE else None     # (K31_LATE_SENDFUSE: into the message's slot too)
            self.lib.takep(self.seg.dev, self.st, vo, T, -1 if self.miss else J, stream=s, slot=slot,
                           lhist=self.lhist, final_wait=TAKE != "timed", timeout_us=TAKE_WAIT_US, oracle=ORACLE,
                           send=send_at)
        else:
            self.lib.take(self.seg.dev, self.st, e["mfix"], vo, T, -1 if self.miss else J, self.bound, stream=s,
                          slot=slot, lcount=self.lcount, cm=e.get("cm"))
        evt = None
        if self.two and not LAND_AFTER_SEND:              # (K31_LATE_STREAMS=2: J's landing waits for this take only)
            evt = torch.cuda.Event()
            evt.record(s)
        self._ks(J, "send", 0, s)
        if send_at is not None:
            ls.late_send(J, 0, vo[:T], s, fused=True)    # (the trailer and the ring only: the take wrote the rows)
        else:
            ls.late_send(J, 0, vo[:T], s)
        self._ks(J, "send", 1, s)
        if self.two and LAND_AFTER_SEND:                  # (K31_LATE_LAND_AFTER_SEND: the receive after this
            evt = torch.cuda.Event()                      #  station's send, as with one stream)
            evt.record(s)
        if LAND_AT == "attn" and (J + 2) in self.kda_layers:
            self.land_pend[J] = (T, e, evt)
            return
        if self.two:                                      # here, but on S_land, beside the send and u's sum
            s2 = self.stream2
            s2.wait_event(evt)
            self._fork(s2)
            with torch.cuda.stream(s2):
                self._land2(J, T, e, s2)
            return
        self._land2(J, T, e, s)

    def _land2(self, J: int, T: int, e: dict, s) -> None:
        """J's receive (the peer's rows: vsum = bf16(v_own + v_peer)), its landing from its u, z = up_J(xl), on the late
        stream s (K31_LATE_STREAMS=2: S_land); J + 2's join waits for the event."""
        ls = self.ls
        if self.stg_ev is not None:       # (K31_LATE_STAGER: the last stager's reads of z, xl and the coefficients done)
            s.wait_event(self.stg_ev)
        vo = self.vout2[e["slot"]] if self.two else self.vout
        self._ks(J, "recv", 0, s)
        if RECV_BLOCKS:
            ls.dk.duok_x_recv_bpc(RECV_BLOCKS)
        try:
            ls.late_recv(J, 0, vo[:T], self.vsum[:T], s)
        finally:
            if RECV_BLOCKS:
                ls.dk.duok_x_recv_bpc(0)
        self._ks(J, "recv", 1, s)
        slot = e["slot"]
        u, yr = self.ub2[slot][:T], self.yr2[slot][:T]
        if CHECK:
            self._record(J, T, u, s, yr=yr)
        self.lib.land(None, self.st, u, self.vsum[:T], None, e["g"], self.xl, self.coef, T, e["eps"], J, 0.0, stream=s)
        self._ks(J, "gemv", 0, s)
        e["i8"][0](self.xl[:T], self.z[:T])
        self._ks(J, "gemv", 1, s)
        if STAGER != "0":                                 # (z and the coefficients written: J + 2's stager may add)
            late.release(self.jflag[J:J + 1], self.ls.seq)
        ev = torch.cuda.Event()
        ev.record(s)
        self.pend2[J] = (T, ev, yr, e["keep"])

    def attn_hook(self, idx: int, main) -> None:
        """K31_LATE_LAND=attn (kdaheads.send, right after layer idx's in_proj launch): job idx - 2's receive, landing and
        z on the late stream, behind everything main holds now (in_proj): they run as the KDA core starts. With
        K31_LATE_STREAMS=2 on S_land, after only its take besides (not its send or the u sum the late stream runs on)."""
        p = self.land_pend.pop(idx - 2, None)
        if p is None:
            return
        T, e, evt = p
        s = self.stream2
        s.wait_stream(main)
        self._fork(s)
        if evt is not None:
            s.wait_event(evt)
        with torch.cuda.stream(s):
            self._land2(idx - 2, T, e, s)
            if OPERAND != "0":
                self._operand(idx - 2, idx, T, s)

    def note_ops(self, idx: int, prefix_sum, residual, block_write: bool) -> None:
        """K31_LATE_OPERAND (hook, after layer idx's _pre_attn_norm): its AttnRes operands, for a landing behind its
        in_proj: the running sum the MoE input mix adds the attention output to in place, and the stored blocks"""
        self.ops = (idx, prefix_sum, residual, block_write)

    def _operand(self, J: int, at: int, T: int, s) -> None:
        """K31_LATE_OPERAND (design review 25 section 2.4): job J's share added on the late stream, before the event the
        join waits for, into the operand it lands in: the stored block res[:, J // 12 + 1] once J's block is stored
        (the join's own add, the same bits), or ("all") the running sum, which the layer's MoE input mix adds the
        attention output to in place (the same sum, the two additions in the other order: other bits in the last
        place, alike on both stations). Then the join adds nothing but still launches the fence: the mix (K31_ATTNRES7,
        a programmatic launch) reads the saved blocks and the prefix before its griddepcontrol.wait, and in the
        captured graph the join's wait for this add did not keep it out (window LTG3 a0: input mismatches at the
        landing layer of a block's last job, LTF's signature). The add is a plain launch too (no early trigger). Not
        taken: another layer's operands, a block-write layer's running sum (its mix starts a new one from the attention
        output), a shape that does not fit; the join adds as before."""
        ops = getattr(self, "ops", None)
        p = self.pend2.get(J)
        if ops is None or ops[0] != at or p is None or len(p) != 4:
            return
        _, prefix_sum, residual, bw = ops
        dst = None
        if at >= ATTN_RES_BLOCK * (J // ATTN_RES_BLOCK + 1):
            if residual is not None and residual.dim() == 3 and residual.shape[0] == T:
                dst = residual[:, J // ATTN_RES_BLOCK + 1, :]
        elif OPERAND == "all" and not bw and prefix_sum is not None and prefix_sum.dim() == 2 and \
                prefix_sum.shape[0] == T and prefix_sum.is_contiguous():
            dst = prefix_sum
        if dst is None:
            return
        T_, _ev, y, keep = p
        late.add(dst, self.z[:T], y, self.coef, pdl=False)        # in place, on the late stream (s is current)
        ev = torch.cuda.Event()
        ev.record(s)
        self.pend2[J] = (T_, ev, y, keep, True)
        self.n_operand += 1

    def after_receiver(self, idx: int, final, rot, i8, flow: bool, main) -> None:
        """After the lean receiver of a call arm() armed (main: the finish wrote `final`, this station's routed partial,
        and the receiver has read both partials): the chain on the late stream; the next layer joins it with y_r.
        K31_LATE_LAG=2: first the previous layer's chain (its job had this layer to run), then this layer's u into its
        slot (late_usum); its own chain comes at the next layer's receiver."""
        if self.lag == 2 and self.armed is not None and len(self.armed) == 4:
            _, T, has_mine, has_prev = self.armed
            self.armed = None
            ls = self.stream
            ls.wait_stream(main)
            self._fork(ls)
            with torch.cuda.stream(ls):
                if has_prev:
                    self._chain2(idx - 1, T)
                if has_mine:
                    e = self.posted[idx]
                    own = final.contiguous()
                    self._ks(idx, "usum", 0, ls)
                    self.lib.usum(own, self.ls.lean_landing(idx, 0), self.ub2[e["slot"]], T, flow, stream=ls)
                    self._ks(idx, "usum", 1, ls)
                    e.update(ready=True, g=rot.norm.weight, eps=float(rot.norm.variance_epsilon), i8=i8,
                             keep=e["keep"] + (final, own))
            return
        s, self.sent = self.sent, None
        T = self.armed[1]
        self.armed = None
        idx_, T_, _sev, mfix, keep = s
        ls = self.stream
        ls.wait_stream(main)
        self._fork(ls)
        with torch.cuda.stream(ls):
            self._chain(idx, T, mfix, rot.norm.weight, float(rot.norm.variance_epsilon), i8, own=final.contiguous(),
                        flow=flow)
            ev = torch.cuda.Event()
            ev.record(ls)
        self.pend = (idx, T, ev, self.yr[:T], (final, keep))

    def rot(self, mod, hidden_states, residual, fin_take):
        """The routed output transform of a call that sent a job and was not received by the lean receiver (another
        path of the lockstep): u is its input; vLLM's three steps keep y; then the chain with u."""
        if not self._lock():                 # (HOME, or start-up's local warm-up: the single station's form)
            return super().rot(mod, hidden_states, residual, fin_take)
        if self.lag == 2:
            return self._rot2(mod, hidden_states, residual, fin_take)
        s = self.sent
        if s is None:
            return None
        self.sent = None
        idx, T, sev, mfix, keep = s
        main = torch.cuda.current_stream()
        up = getattr(mod, "up_proj", None)
        i8 = getattr(up, "_k31_i8", None)
        norm = getattr(mod, "norm", None)
        if hidden_states.dim() != 2 or hidden_states.shape[0] != T or hidden_states.dtype != torch.bfloat16 or \
                i8 is None or norm is None or getattr(norm, "weight", None) is None:
            main.wait_event(sev)                          # (the same on both stations: no message either side)
            self.n_drop += 1
            return None
        fin_take()
        u = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        xn = norm(u)
        y, _ = up(xn)
        out = residual.add_(y) if residual is not None else y
        ls = self.stream
        ls.wait_stream(main)
        self._fork(ls)
        with torch.cuda.stream(ls):
            self._chain(idx, T, mfix, norm.weight, float(norm.variance_epsilon), i8, u=u)
            ev = torch.cuda.Event()
            ev.record(ls)
        self.pend = (idx, T, ev, y, (u, keep))
        return out

    def _rot2(self, mod, hidden_states, residual, fin_take):
        """K31_LATE_LAG=2's transform path (a call not received by the lean receiver): the previous layer's chain if its
        job waits for it, and this layer's u (the transform's input) and y_r (its up-projection's output) into its
        slot, with vLLM's three steps on main; None when neither (the caller's own path)."""
        L = self.cur
        T = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
        mine, prev = self.posted.get(L), self.posted.get(L - 1)
        has_mine = mine is not None and not mine["ready"] and mine["T"] == T
        has_prev = prev is not None and prev["ready"] and prev["T"] == T
        if not (has_mine or has_prev):
            return None
        main = torch.cuda.current_stream()
        up = getattr(mod, "up_proj", None)
        i8 = getattr(up, "_k31_i8", None)
        norm = getattr(mod, "norm", None)
        if has_mine and (hidden_states.dtype != torch.bfloat16 or i8 is None or norm is None or
                         getattr(norm, "weight", None) is None):
            main.wait_event(self.posted.pop(L)["ev"])       # (the same on both stations: no message either side)
            self.n_drop += 1
            has_mine = False
        out = None
        if has_mine:
            fin_take()
            u = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
            xn = norm(u)
            y, _ = up(xn)
            out = residual.add_(y) if residual is not None else y
        ls = self.stream
        ls.wait_stream(main)
        self._fork(ls)
        with torch.cuda.stream(ls):
            if has_prev:
                self._chain2(L - 1, T)
            if has_mine:
                self.ub2[mine["slot"]][:T].copy_(u)
                self.yr2[mine["slot"]][:T].copy_(y)
                mine.update(ready=True, g=norm.weight, eps=float(norm.variance_epsilon), i8=i8, keep=mine["keep"] + (u, y))
        return out

    def join(self, layer_idx: int, hidden_states, residual):
        """Tier.join (the single station's form, at L + 1), then K31_LATE_LAG=2's landing of layer L = layer_idx - 2;
        at the last MoE layer every job and landing still open is joined and dropped (a forward ends with none open)."""
        hidden_states = super().join(layer_idx, hidden_states, residual)
        if self.lag != 2:
            return hidden_states
        main = torch.cuda.current_stream()
        if (layer_idx - 2) in self.land_pend:        # (K31_LATE_LAND=attn, and no in_proj hook came: landed here)
            self.n_land_fallback += 1
            self.attn_hook(layer_idx, main)
        p = self.pend2.pop(layer_idx - 2, None)
        if p is not None:
            T, ev, y, _keep = p[:4]
            J = layer_idx - 2
            operand = len(p) > 4 and p[4]
            delta = not operand and hidden_states.dim() == 2 and hidden_states.shape[0] == T \
                and not self._block_end(J, layer_idx, residual)
            if STAGER != "0" and delta:              # K31_LATE_STAGER: no wait here; the stager acquires J's flag
                self.n_join += 1
                self.n_stage += 1
                self.kept.append(p)                  # (its tensors until the forward's end: main joins S_land there)
                out = torch.empty_like(hidden_states)
                late.stage_add(hidden_states, self.z[:T], y, self.coef, out, self.jflag[J:J + 1], self.ls.seq,
                               self.stg_err, tmo_us=STAGER_TMO_US, rows=STAGER == "row", carve=STAGER_CARVE,
                               pst=self.stg_pst)
                self.stg_ev = torch.cuda.Event()     # (the next landing waits for it: a full edge from this stager;
                self.stg_ev.record(main)             #  an event record adds no node, so the AttnRes keeps one predecessor)
                hidden_states = out
            else:
                main.wait_event(ev)
                if operand:                          # (K31_LATE_OPERAND: its share is in the operand already; the
                    self.fence.add_(1)               #  mix right after reads it before its griddepcontrol.wait: a
                    self.n_join += 1                 #  plain kernel between them, as Tier._add's)
                    self.n_fence_op += 1
                elif hidden_states.dim() == 2 and hidden_states.shape[0] == T:
                    self.n_join += 1
                    hidden_states = self._add(J, layer_idx, hidden_states, residual, self.z[:T], y)
                else:
                    self.n_drop += 1
        if self.last_moe is not None and layer_idx >= self.last_moe:
            if self.posted or self.pend2 or self.land_pend:
                self._flush2(main)
            self._join_used(main)                    # (the forward's end: every late stream it forked, joined)
            self.kept = []                           # (K31_LATE_STAGER: main has joined S_land, so the kept jobs' tensors
            #                                          may go)
            self.stg_ev = None
        return hidden_states

    @staticmethod
    def _block_end(L: int, at: int, residual) -> bool:
        """Tier._add's first case: layer L's AttnRes block is stored by layer `at`, so the share goes into it in place
        (a plain fence after: K31_LATE_STAGER leaves this join to the event wait)"""
        return at >= ATTN_RES_BLOCK * (L // ATTN_RES_BLOCK + 1) and residual is not None and residual.dim() == 3


def digest() -> int:
    """K31_LATE with K31_LS: 64 bits of each layer's late records and ranks (the lockstep's handshake: both stations
    must exchange a message for the same calls). Not the bound: it decides only what its own station sends, and both
    land what was sent. 0 when no tier is bound."""
    t = TIER[0]
    if t is None:
        return 0
    import hashlib
    d = {"cfg": sorted((int(k), [int(c[0]), int(c[1]), int(c[2])]) for k, c in t.cfg.items())}
    if ROWW:                         # (the plan's row weights decide the experts both stations send: the same on both)
        d["roww"] = [ROWW, ROWW_T]
    if ANY:                          # (the anytime job; its take's mode is the same on both stations: a test means
        d["any"] = TAKE + (":oracle" if ORACLE else "")    # nothing otherwise. The cap is each station's own.)
    if OPERAND != "0":               # (where a share is added: "all" changes the bits, alike on both stations)
        d["operand"] = OPERAND
    if os.environ.get("K31_LATE_MANY", "1") != "1":   # (hook's K31_LATE_MANY=0: the 9-24-row batches' MoE end; the
        d["many"] = 0                                 # default leaves the digest as before)
    if ANY and os.environ.get("K31_LATE_NOPREP", "0") == "1":   # (F1: the MoE front and the merged kernel kept: both
        d["noprep"] = 1                                          #  stations on the same path; off leaves it as before)
    if STAGER != "0":                # (K31_LATE_STAGER: the same join form on both stations; off leaves it as before)
        d["stager"] = STAGER
    txt = json.dumps(d, sort_keys=True)
    return int.from_bytes(hashlib.sha256(txt.encode()).digest()[:8], "little")


TIER: list = [None]


def _moe_modules(model) -> dict:
    """{layer: the KimiMoE module} of the served model, by its experts' K31 layer state."""
    out = {}
    for _name, m in model.named_modules():
        if type(m).__name__ == "KimiMoE":
            st = getattr(getattr(m, "experts", None), "_k31", None)
            if st is not None:
                out[st.idx] = m
    return out


def config_guard(mode: str, defer: bool, fuse_up: bool) -> None:
    """The refusals the settings alone decide (bind's first step; k31_engine/startguard.py runs it without a GPU, with
    hook's K31_MODE, K31_DEFER and K31_FUSE_UP). The tier's form follows the lockstep: LsTier with K31_LS, else Tier."""
    from . import duomode, lockstep, lsadmit
    if MODE == "gpu":
        raise RuntimeError("K31_LATE=gpu (late shares as MegaMoE pseudo rows) is not built; use K31_LATE=1")
    if not ON:
        raise RuntimeError(f"K31_LATE={MODE!r}: expected 1 (or pool)")
    if mode != "staged" or defer or fuse_up:
        raise RuntimeError("K31_LATE needs K31_MODE=staged, K31_DEFER=0 (the old deferral owns the late rows) and "
                           "K31_FUSE_UP=0 (the fused up leaves no y)")
    if not 1 <= len(TIMEOUT_US) <= 2:
        raise RuntimeError(f"K31_LATE_TIMEOUT_US={TIMEOUT_US}: one or two bounds (next layer KDA, MLA)")
    ls = lockstep.on()
    # (1.9.1 hardening, the failover audit of 12-18: every give-up's net is the modes' watch.) K31_LS_HARNESS=1: a
    # measurement window's harness is the net instead (duo/win/lc.sh sets it on the mirror path with LS_STOP_INPUT=1:
    # lc-a.sh's watch ends the run on what the modes' broken() reads, a lockstep timeout, give-up or input mismatch and
    # a fault of the sampling head's exchange, and on an owner table mismatch; a give-up on the other station shows on
    # this one as input mismatches at its next layer, or in the head's exchange as a half marked invalid, H6)
    if ls and not (duomode.ON and lsadmit.ON) and os.environ.get("K31_LS_HARNESS", "0") != "1":
        raise RuntimeError("K31_LATE with the lockstep needs K31_DUO_MODES=1 and K31_LS_ADMIT=1 (duo.env sets both): "
                           "without the modes' watch, a station that gives up waiting for its peer would go on "
                           "serving with a state that differs from the other station's (a measurement window "
                           "whose harness ends the run on any give-up or mismatch sets K31_LS_HARNESS=1)")
    if OPERAND != "0" and not (ls and LAG == 2 and LAND_AT == "attn"):
        raise RuntimeError("K31_LATE_OPERAND needs the lockstep, K31_LATE_LAG=2 and K31_LATE_LAND=attn (the share is "
                           "added where the landing runs, behind L + 2's in_proj)")
    if STAGER != "0" and not (ls and LAG == 2):
        raise RuntimeError("K31_LATE_STAGER needs the lockstep (its seq numbers the forwards) and K31_LATE_LAG=2")
    if ANY and not (ls and LAG == 2):
        raise RuntimeError("K31_LATE_ANY needs the lockstep (K31_LS) and K31_LATE_LAG=2 (its prefixes land at L + 2)")


def bind(layers: dict, dev, cfg, model, last_moe: int, defer: bool, fuse_up: bool, mode: str) -> Tier:
    """At the end of hook._bind (after the band and the residency, whose pooled maps the plan reads, and after
    cpupool.from_env started the Grace pool): each layer's records per call, the pool's segment mapped for the GB300,
    the self-check. Refuses what the tier cannot run."""
    config_guard(mode, defer, fuse_up)
    from . import cpupool, lockstep
    pool = cpupool.POOL
    if pool is None:
        raise RuntimeError("K31_LATE=1 needs the Grace pool started at bind: K31_POOL=1 (engine/k31.sh sets it, with "
                           "the pool's core layout, whenever K31_LATE=1)")
    if lockstep.on() and os.environ.get("K31_LS_HARNESS", "0") == "1":
        from . import duomode, lsadmit
        if not (duomode.ON and lsadmit.ON):
            _LOG("late tier: K31_LS_HARNESS=1: without the modes' watch; the window's harness ends the run on any "
                 "lockstep timeout, give-up or mismatch, or a fault of the sampling head's exchange (not for serving)")
    t0 = time.time()
    moes = _moe_modules(model)
    lmap = _late_map(MAP) if MAP else {}
    is_kda = getattr(cfg, "is_kda_layer", None)
    conf = {}
    from . import lockstep
    lag = LAG if lockstep.on() else 1        # (K31_LATE_LAG=2 is the lockstep's form; one station lands at L + 1)
    for idx, st in sorted(layers.items()):
        n, lf, lt = lmap.get(idx, SLOTS), LFROM, LTO
        p = getattr(st, "policy", None)
        if p is not None and getattr(p, "late", None) is not None:
            (lf, lt), n = p.late, int(p.late_n)
        if EMPTY or idx > last_moe - lag or not st.bank or getattr(st, "bank_cpu", None) is None:
            n = 0                            # (no layer to land in: the last one, or the last two at K31_LATE_LAG=2)
        if not 0 <= n <= late.PMAX or not 0 <= lf <= lt <= 16:
            raise RuntimeError(f"K31 late: layer {idx}: {n} records per call (0..{late.PMAX}), ranks {lf}..{lt - 1}")
        if n > 0:
            m = moes.get(idx)
            rot = getattr(m, "routed_output_transform", None)
            if rot is None or getattr(getattr(rot, "up_proj", None), "_k31_i8", None) is None or \
                    getattr(rot, "norm", None) is None:
                raise RuntimeError(f"K31 late: layer {idx}'s routed up-projection is not on the int8 GEMV "
                                   f"(K31_DENSE_FMT routed_expert_up_proj:w8i) or has no RMSNorm")
            if pool.layers.get(idx, (None, 0))[1] != len(st.bank):
                raise RuntimeError(f"K31 late: the pool holds no bank of {len(st.bank)} records for layer {idx}")
        kda = bool(is_kda(idx + 1)) if callable(is_kda) else True
        conf[idx] = (n, lf, lt, TIMEOUT_US[0] if (kda or len(TIMEOUT_US) == 1) else TIMEOUT_US[1])
    if not any(c[0] > 0 for c in conf.values()) and not EMPTY:
        raise RuntimeError("K31_LATE=1 but no layer has late records (K31_LATE_SLOTS / K31_LATE_MAP / the policy)")
    lib = Lib(LIB)
    lo = lib.layout
    mine = (lo["bytes"], lo["door"], lo["state"], lo["done"], lo["job"], lo["job_bytes"], lo["x"], lo["x_stride"],
            late.MAXT * late.H, lo["res"], lo["res_bytes"], lo["nslot"], lo["pmax"], lo["maxt"], lo["job_size"])
    if mine != tuple(cpupool.LAYOUT):
        raise RuntimeError(f"K31 late: liblate.so's segment {mine} is not the pool's {tuple(cpupool.LAYOUT)}")
    seg = Segment.attach(lib, pool)
    if seg.get(lo["state"]) == 0:
        raise RuntimeError("K31 late: the pool does not report running (state word 0 of the segment)")
    tier = (LsTier if lockstep.on() else Tier)(dev, lib, seg, pool)
    tier.cfg = conf
    tier.last_moe = last_moe
    if isinstance(tier, LsTier) and callable(is_kda):
        tier.kda_layers = {i for i in range(last_moe + 1) if bool(is_kda(i))}
    if isinstance(tier, LsTier) and LAND_AT == "attn":
        from . import kdaheads               # (its decode send calls the hook right after in_proj's launch)
        kdaheads.LATE_HOOK[0] = tier.attn_hook
    nmean = 0
    if ANY:                                  # the anytime job: the lockstep's L + 2 form, both libraries' new entry points
        if not lib.any:
            raise RuntimeError("K31_LATE_ANY: liblate.so has no late_post / late_takep (rebuild it: build.sh)")
        if not getattr(pool, "any", False):
            raise RuntimeError("K31_LATE_ANY: libcpustage.so serves no anytime job (rebuild it: engine/pool/build.sh)")
        for idx, c in sorted(conf.items()):  # the pool subtracts each prefix's share of the on-time mean itself
            tab = getattr(layers[idx], "cut_mean", None)
            if c[0] > 0 and tab is not None:
                pool.set_mean(idx, tab)
                nmean += 1
    TIER[0] = tier
    if SELFCHECK:
        _selfcheck(tier, layers, conf, moes)
        if ANY and not ORACLE:
            _selfcheck_any(tier, layers, conf)
    if ORACLE:                               # every slot's first prefix: filler of a late share's size, landed every time
        gen = torch.Generator(device="cpu").manual_seed(31)
        for sl in range(seg.lo["nslot"]):
            fill = (torch.randn((late.MAXT, late.H), generator=gen) * 0.02).bfloat16()
            seg.prefix(sl, 1, late.MAXT)[:] = fill.view(torch.int16).numpy()
        _LOG("late tier: K31_LATE_ORACLE=1 (timing only): every take lands one record of filler rows; the pool is given "
             "no anytime job")
    on = [i for i, c in conf.items() if c[0] > 0]
    ns = sorted({c[0] for c in conf.values() if c[0] > 0})
    form = (f"the lockstep's form, {'a layer and a half late (L landed at L + 2; its take at L + 1' + chr(39) + 's receiver' if LAG == 2 else 'half a layer late (its take after L' + chr(39) + 's receiver'}, "
            f"rows or zeros after {BOUND_US:g} us; a message of their own)"
            if isinstance(tier, LsTier) else f"landing bounds {TIMEOUT_US} us")
    what = (f"{len(on)} layers ({on[0]}-{on[-1]}), {ns[0] if len(ns) == 1 else f'{ns[0]}-{ns[-1]}'} records per call"
            if on else "no layer's records (K31_LATE_EMPTY=1, a test switch: no job is ever posted)")
    _LOG(f"late tier (K31_LATE): {what}, ranks from the policy / {LFROM}..{LTO - 1}"
         f"{'; rows weighted ' + ','.join(f'{x:g}' for x in ROWW) + f' in calls of up to {ROWW_T} rows' if ROWW else ''}; {form}; on the Grace "
         f"pool ({pool.threads} threads from core {pool.core0}), jobs from sequence {int(tier.st[0]) + 1}"
         f"{f'; anytime jobs (K31_LATE_ANY): at most {CAP} records, the post {POST_AT}, the take {TAKE}, the mean share in the pool for {nmean} layers' if ANY else ''}; bound in "
         f"{time.time() - t0:.1f} s")
    return tier


@torch.no_grad()
def _selfcheck(tier: Tier, layers: dict, conf: dict, moes: dict) -> None:
    """One job posted by the GB300 (late_send) on a late layer's real records (3 picks, 5 rows): the pool's rows
    against its own single-thread kernel on the same records and rows (cpupool run_single: bit-equal, so the send's
    header and int8 rows are what the pool expects) and against the float64 reference; the landing that collects
    them bit-equal to the device-row landing of the same rows; a landing with no job adds nothing. Stops the bind on
    any difference."""
    idx = next((i for i, c in sorted(conf.items()) if c[0] > 0 and len(layers[i].bank) >= 3), None)
    if idx is None:
        return
    st = layers[idx]
    dev = tier.dev
    rot = moes[idx].routed_output_transform
    gw, eps = rot.norm.weight, float(rot.norm.variance_epsilon)
    g = torch.Generator(device="cpu").manual_seed(0)
    T, P = 5, 3
    x = (torch.randn((T, late.H), generator=g) * 0.5).to(dev, torch.bfloat16)
    u = (torch.randn((T, late.H), generator=g) * 0.5).to(dev, torch.bfloat16)
    lw = torch.zeros(late.PMAX, late.MAXT)
    lw[0, 0], lw[0, 3] = 0.31, 0.12
    lw[1, 1], lw[1, 2], lw[1, 4] = 0.22, 0.05, 0.40
    lw[2, 0] = 0.02
    tier.lslot.copy_(torch.tensor([0, 1, 2] + [-1] * (late.PMAX - P), dtype=torch.int32))
    tier.lw.copy_(lw)
    s = torch.cuda.Stream(device=dev)
    c0 = tier.counters()
    with torch.cuda.stream(s):
        tier.lib.send(tier.seg.dev, tier.st, tier.lslot, tier.lw, x, T, idx, stream=s)
    s.synchronize()
    tag = tier.counters()["tag"]
    slot = (tag >> 16) % tier.seg.lo["nslot"]
    if tag == 0 or not tier.seg.wait(tier.seg.done_off(slot), tag, 10.0):
        raise RuntimeError(f"K31 late selfcheck: the pool did not finish a 3-record job in 10 s (layer {idx}, tag {tag})")
    if tier.seg.get(tier.seg.done_off(slot) + 8) & 1:
        raise RuntimeError(f"K31 late selfcheck: the pool refused the job (layer {idx}, records 0-2)")
    got = tier.seg.rows(slot, T).copy()
    base = st.bank_cpu.data_ptr()
    rec_bytes = int(getattr(tier.pool, "rec_bytes", late.REC_BYTES))        # the store's record format
    single = tier.pool.run_single([base + p * rec_bytes for p in range(P)], x.float().cpu().numpy(),
                                  lw[:P, :T].numpy())
    bit = bool(np.array_equal(got.view(np.uint32), single.view(np.uint32)))
    rows = torch.from_numpy(got).to(dev)
    experts = [late.decode_hi2(st.bank_cpu[p].to(dev)) for p in range(P)]
    _, _, xd = late.quant_rows_reference(x)
    want = late.pool_reference(experts, xd.to(dev), lw[:P].to(dev), FLAGS, SITU_ALPHA, SITU_BETA)
    rel = max(float((rows[t].double() - want[t]).norm() / want[t].norm().clamp_min(1e-30)) for t in range(T))
    with torch.cuda.stream(s):                    # the landing that collects the job (rows in host memory)
        tier.lib.land(tier.seg.dev, tier.st, u, None, None, gw, tier.xl, tier.coef, T, eps, idx, 1e6, stream=s)
    s.synchronize()
    xl1, cf1 = tier.xl[:T].clone(), tier.coef[:T].clone()
    with torch.cuda.stream(s):                    # a landing without a job
        tier.lib.land(tier.seg.dev, tier.st, u, None, None, gw, tier.xl, tier.coef, T, eps, idx, 1e6, stream=s)
    s.synchronize()
    cf2 = tier.coef[:T].clone()
    with torch.cuda.stream(s):                    # the same rows from device memory
        tier.lib.land(None, None, u, rows, None, gw, tier.xl, tier.coef, T, eps, idx, 0.0, stream=s)
    s.synchronize()
    same = bool(torch.equal(xl1, tier.xl[:T]) and torch.equal(cf1, tier.coef[:T]))
    cref = late.coef_reference(u, rows, eps)
    crel = float((cf1[:, 1:3].double() - cref[:, 1:3]).abs().max() / cref[:, 2].abs().max())
    xl_ok = bool(torch.equal(xl1, late.land_reference(u, rows, gw, cf1)))
    c1 = tier.counters()
    msg = (f"late selfcheck layer {idx}: a GB300-posted job of 3 records x 5 rows: the pool's rows "
           f"{'bit-equal to' if bit else 'DIFFERENT from'} its single-thread kernel, {rel:.2e} from the float64 "
           f"reference; landing from host memory = from device memory: {same}; coefficients against float64 "
           f"{crel:.1e}, xl {'bit-equal' if xl_ok else 'DIFFERENT'} to its reference; a landing with no job: has "
           f"{cf2[:, 0].tolist()} (counted added {c1['n_added'] - c0['n_added']}, empty {c1['n_empty'] - c0['n_empty']})")
    _LOG(msg)
    if not (bit and rel < 2e-2 and same and crel < 1e-4 and xl_ok and float(cf2[:, 0].abs().sum()) == 0.0 and
            c1["n_added"] - c0["n_added"] == 1 and c1["n_empty"] - c0["n_empty"] == 1):
        raise RuntimeError(f"K31 {msg}: stop")
    tier.lslot.fill_(-1)
    tier.lw.zero_()


@torch.no_grad()
def _selfcheck_any(tier: Tier, layers: dict, conf: dict) -> None:
    """K31_LATE_ANY: one anytime job posted by the GB300 (late_post) on a late layer's real records: three of this
    station's bank experts as candidates in five rows (the rest of each row staged on time), the pool's order (by
    value: 0.2109, 0.1105, 0.0004), its three prefixes bit-equal to bf16 of its own single-thread kernel's first k
    records less their mean share (float32, one product and one sum, record order), the progress word final at 3, and
    the take (late_takep) copying the last prefix and writing the taken word. Stops the bind on any difference."""
    idx = next((i for i, c in sorted(conf.items()) if c[0] > 0 and len(layers[i].bank) >= 3), None)
    if idx is None:
        return
    st = layers[idx]
    dev = tier.dev
    rm, bm = st.row_map.cpu(), st.bank_map.cpu()
    band = getattr(st, "band_map", None)
    bd = band.cpu() if band is not None else torch.full_like(bm, -1)
    ok_e = [e for e in range(bm.numel()) if bm[e] >= 0 and rm[e] < 0 and bd[e] < 0]
    if len(ok_e) < 3:
        return
    e0, e1, e2 = ok_e[:3]
    T = 5
    w_of = {e0: {0: 0.31, 3: 0.12}, e1: {1: 0.22, 2: 0.05, 4: 0.40}, e2: {0: 0.02}}
    others = [e for e in range(bm.numel()) if e not in (e0, e1, e2)][:16]
    ids = torch.zeros((T, late.K), dtype=torch.int32)
    w = torch.zeros((T, late.K), dtype=torch.float32)
    rows = torch.zeros((T, late.K), dtype=torch.int32)               # staged on time: never a candidate
    for t in range(T):
        k = 0
        for e, ws_ in w_of.items():
            if t in ws_:
                ids[t, k], w[t, k], rows[t, k] = e, ws_[t], -1
                k += 1
        for e in others:
            if k >= late.K:
                break
            ids[t, k], w[t, k] = e, 0.01
            k += 1
    g = torch.Generator(device="cpu").manual_seed(1)
    x = (torch.randn((T, late.H), generator=g) * 0.5).to(dev, torch.bfloat16)
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        tier.lib.post(tier.seg.dev, tier.st, ids.to(dev), w.to(dev), rows.to(dev), st.row_map, st.bank_map, band,
                      None, x, T, idx, 3, 0, 16, stream=s)
    s.synchronize()
    tag = int(tier.st[1])
    seq = tag >> 16
    slot = seq % tier.seg.lo["nslot"]
    final = (seq << 8) | 0x80 | 3
    if tag == 0 or not tier.seg.wait(tier.seg.prog_off(slot), final, 10.0):
        raise RuntimeError(f"K31 late selfcheck (anytime): no final prefix of 3 in 10 s (layer {idx}, tag {tag}, "
                           f"progress {tier.seg.get(tier.seg.prog_off(slot)):#x})")
    order = [e1, e0, e2]                                             # by value, the pool's rule
    base = st.bank_cpu.data_ptr()
    rec_bytes = int(getattr(tier.pool, "rec_bytes", late.REC_BYTES))
    mean = st.cut_mean.cpu().float().numpy() if getattr(st, "cut_mean", None) is not None else None
    xf = x.float().cpu().numpy()
    M = np.zeros((T, late.H), dtype=np.float32)
    bad = []
    for k in range(1, 4):
        recs = [base + int(bm[e]) * rec_bytes for e in order[:k]]
        wk = np.array([[w_of[e].get(t, 0.0) for t in range(T)] for e in order[:k]], dtype=np.float32)
        S = tier.pool.run_single(recs, xf, wk)
        e = order[k - 1]
        if mean is not None:
            for t in range(T):
                if w_of[e].get(t, 0.0) != 0.0:
                    M[t] = (M[t] + (np.float32(w_of[e][t]) * mean[e]).astype(np.float32)).astype(np.float32)
        want = torch.from_numpy((S - M).astype(np.float32)).bfloat16().view(torch.int16).numpy()
        got = tier.seg.prefix(slot, k, T)
        if not np.array_equal(got, want):
            bad.append(k)
    v = torch.zeros((late.MAXT, late.H), dtype=torch.bfloat16, device=dev)
    with torch.cuda.stream(s):
        tier.lib.takep(tier.seg.dev, tier.st, v, T, idx, stream=s)
    s.synchronize()
    took = bool(np.array_equal(v[:T].view(torch.int16).cpu().numpy(), tier.seg.prefix(slot, 3, T)))
    taken = tier.seg.get(tier.seg.taken_off(slot)) == (seq << 8) | 3
    msg = (f"late selfcheck (anytime) layer {idx}: a GB300-posted job of 3 candidates x 5 rows: the pool's prefixes "
           f"{'bit-equal to' if not bad else 'DIFFERENT (k ' + str(bad) + ') from'} its single-thread kernel less the mean "
           f"share{'' if mean is not None else ' (no mean table)'}, final at 3; the take copied the last prefix {took}, "
           f"the taken word {taken}")
    _LOG(msg)
    if bad or not took or not taken:
        raise RuntimeError(f"K31 {msg}: stop")


def policy_from_plan(plan: dict, base_params: dict, base_env: dict = None) -> tuple:
    """A K31_POLICY file (dict) for a round-13 plan file ({"<layer>": {"mode": "A" | "N" | "S", "stage": s,
    "stage_cap": c, "late": n}}): per layer the plan's staged ranks (0..s-1; mode N stages nothing), late ranks 0-15 with
    n records per call (none when n = 0), and the base policy's hit / band / band_cap / mean (policy.load of the base,
    base_params). Returns (policy, notes): mode A needs K31_STAGE_ALL=1 (unitk all rows), and stage caps below 99 have
    no knob yet (listed in the notes; staging then takes up to 16 records per call)."""
    from . import policy as P
    per, capped, modes = {}, [], set()
    for L in P.LAYERS:
        b = base_params[L]
        q = plan.get(str(L), plan.get(L, {}))
        mode, s, cap, n = q.get("mode", "N"), int(q.get("stage", 0)), int(q.get("stage_cap", 99)), int(q.get("late", 0))
        modes.add(mode)
        if mode == "N":
            s = 0
        if s and cap < 99:
            capped.append(L)
        f = {"hit": f"0-{b.resmax - 1}" if b.resmax > 0 else "none", "band": "0-15" if b.band else "none",
             "band_cap": int(b.band_cap), "stage": f"0-{s - 1}" if s > 0 else "none",
             "mean": "0-15" if b.mean else "none"}
        if n > 0:
            f["late"], f["late_slots"] = "0-15", n
        per[L] = f
    names, layers = {}, {}
    for L in P.LAYERS:
        key = json.dumps(per[L], sort_keys=True)
        nm = names.setdefault(key, f"p{len(names)}")
        layers.setdefault(nm, []).append(L)

    def spans(ls):
        out, i = [], 0
        while i < len(ls):
            j = i
            while j + 1 < len(ls) and ls[j + 1] == ls[j] + 1:
                j += 1
            out.append(f"{ls[i]}-{ls[j]}" if j > i else f"{ls[i]}")
            i = j + 1
        return ",".join(out)
    pol = {"version": 1, "note": "plan: staged ranks and late records per layer (latetier.policy_from_plan)",
           "env": dict(base_env or {}), "policies": {nm: json.loads(k) for k, nm in names.items()},
           "layers": {spans(ls): nm for nm, ls in layers.items()}}
    notes = []
    if "A" in modes:
        notes.append("mode A (all rows): run with K31_STAGE_ALL=1")
    if capped:
        notes.append(f"stage caps below 99 in layers {spans(capped)}: no knob yet, those layers stage up to 16 records")
    return pol, notes


if __name__ == "__main__":            # python3 -m k31_engine.latetier PLAN BASE_POLICY OUT: a policy file for a plan
    from . import policy as _P
    _plan = json.load(open(sys.argv[1]))
    _pol, _notes = policy_from_plan(_plan, _P.load(sys.argv[2]), _P.env_section(sys.argv[2]))
    with open(sys.argv[3], "w") as _f:
        json.dump(_pol, _f, indent=1)
    print(f"wrote {sys.argv[3]}: {len(_pol['policies'])} policies; " + "; ".join(_notes))
    print(_P.describe(_P.load(sys.argv[3])))
