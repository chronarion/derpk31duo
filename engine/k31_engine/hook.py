"""derpk31pro engine v0: Kimi K3.1 Pro's routed experts in vLLM's MegaMoE (kimi-k31 image), one GB300.

vLLM loads a checkpoint without routed experts (store/kstrip). This hook
  1. builds every K3.1 MoE layer's `DeepGemmMegaMoEExperts` with only its own rows (the stock module would allocate
     896 rows per layer, 1.4 TB, and DeepGEMM takes at most 512 rows per rank): S resident native experts, plus in
     mode "staged" SLOTS (16) staging rows;
  2. after the model has loaded (GPUModelRunner.load_model), reads each layer's resident experts from Moonshot's
     checkpoint (K31_NATIVE, the official shards) and writes them into the rows through the module's own kernel-layout
     loader (`_load_weight`); in mode "staged" also loads the layer's Grace bank (2-bit records, store/build_store.py,
     from K31_HI2) into pinned host memory; then checks the first MoE layer against float32 reference formulas;
  3. per MoE call maps the router's picks to rows (CUDA-graph safe: fixed shapes, device data):
       hbm:     resident expert -> its row; anything else is cut (id -1: the kernel skips the pick);
       staged:  resident -> its row; a miss of rank < K31_STRONG (by routing weight within its token) whose expert has
                a record in the bank -> one of the SLOTS staging rows, which the stager fills from the record just
                before the call (2-bit, the depth-2 code map); everything else cut. At most SLOTS distinct staged experts
                per call (strongest first by their largest weight); an eager call (a prompt chunk) with more stages them
                in rounds of SLOTS, one MegaMoE call each, and sums the outputs.
Sets per layer: K31_ROWMAP (JSON {"layers": {"<layer>": {"hbm": [...], "bank": [...]}}}) or, without it, the usage
ranking K31_RANK (JSON {"layers": {"<layer>": [expert, ...] most used first}}): the first K31_HBM experts resident, the
next K31_BANK in the bank. One ACTIVE line when bound; a mismatch stops the engine with one line.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import json
import mmap
import os
import re
import sys
import time

import numpy as np
import torch

E, TOPK, LATENT, INTER = 896, 16, 3584, 3072
TARGET = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
RUNNERS = ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner")
PREFIX = re.compile(r"(?:^|\.)model\.layers\.(\d+)\.block_sparse_moe\.experts$")
MODE = os.environ.get("K31_MODE", "hbm")
ROWMAP = os.environ.get("K31_ROWMAP", "")
RANK = os.environ.get("K31_RANK", "")
HBM = int(os.environ.get("K31_HBM", "115"))
# K31_HBM_MAP=FILE (JSON {"layers": {"<layer>": rows}} or {"<layer>": rows}): resident rows per MoE layer (by the
# layer's sensitivity) instead of K31_HBM everywhere; the band and the bank then start after each
# layer's own resident cut of K31_RANK (the RTX sidecar takes the same map: --hbm-map)
HBM_MAP_PATH = os.environ.get("K31_HBM_MAP", "")
_HBM_MAP: dict = {}


def _hbm_of(layer: int) -> int:
    if HBM_MAP_PATH and not _HBM_MAP:
        raw = json.load(open(HBM_MAP_PATH))
        _HBM_MAP.update({int(k): int(v) for k, v in raw.get("layers", raw).items()})
    return _HBM_MAP.get(int(layer), HBM)


# K31_BAND_MAP / K31_BANK_MAP: RTX band records and Grace bank records per layer, same file form; a
# layer's band is the next n_L experts of its rank list after its rows, its bank the next g_L after those (the RTX
# sidecar takes the band map too: --band-map). Unset: K31_BAND_N and K31_BANK for every layer.
BAND_MAP_PATH = os.environ.get("K31_BAND_MAP", "")
BANK_MAP_PATH = os.environ.get("K31_BANK_MAP", "")
_LMAPS: dict = {}


def _layer_count(path: str, layer: int, default: int) -> int:
    if not path:
        return default
    if path not in _LMAPS:
        raw = json.load(open(path))
        _LMAPS[path] = {int(k): int(v) for k, v in raw.get("layers", raw).items()}
    return _LMAPS[path].get(int(layer), default)
BANK = int(os.environ.get("K31_BANK", "300"))
# The bank fill at start-up (_load_bank): pieces of up to K31_BANK_PIECE consecutive records, K31_BANK_READERS at once,
# O_DIRECT where the file system allows it (storeio.Reader; K31_ODIRECT=0: buffered). One buffered stream was held to
# the drive's read-ahead: ~1 GB/s with 128 KiB (a stock md RAID's), ~6-7 GB/s with 2 MiB
BANK_READERS = max(1, int(os.environ.get("K31_BANK_READERS", "12") or 1))
BANK_PIECE = max(1, int(os.environ.get("K31_BANK_PIECE", "4") or 1))
STRONG = int(os.environ.get("K31_STRONG", "3"))
HI2 = os.environ.get("K31_HI2", "/hi2")
NATIVE = os.environ.get("K31_NATIVE", "/native")
# K31_EXACT_SRC=store (exactsrc.py): the resident experts' rows rebuilt from the record store's hi2 + lo2 records (the
# merge promotions use; equal to the checkpoint's rows bit for bit) instead of read from K31_NATIVE, which is then not
# read at all (needs mode staged and every MoE layer's .lo2 file); native (the default): the official shards
EXACT_SRC = os.environ.get("K31_EXACT_SRC", "native")
STAGER_SMS = int(os.environ.get("K31_STAGER_SMS", "24"))
# K31_STAGER_SMS_EAGER: SMs per stager launch on prompt chunks (the eager path stages every bank candidate in rounds,
# with nothing else running beside it; 24 SMs read ~306 GB/s of records, the C2C link carries ~450)
STAGER_SMS_EAGER = int(os.environ.get("K31_STAGER_SMS_EAGER", "0")) or STAGER_SMS
# K31_PROMPT_PATH=1: prompt chunks through prompt_path.py (every bank pick on prompt rows, the residency
# ticking inside the forward, one host sync per layer); 0 (default until its checks pass) = the eager branch below
from . import flags as _flags        # runtime flags (flags.py): the prompt path's settings may change between steps
from . import vstub as _VS          # timing-only switches for test servers (K31_V_*, vstub.py; off by default)
from . import duo as _DUO           # K31_DUO_SHARED: the shared experts on the other station (test only, duo.py)
from . import lockstep as _LSK      # K31_LS: the sharded lockstep's MoE exchange (lockstep.py)
from . import duomode as _DMODE     # K31_DUO_MODES: lockstep or home, per forward (duomode.py)
from . import pgraphs as _PG          # K31_PROMPT_GRAPHS: prompt chunks of fixed sizes from CUDA graphs (pgraphs.py)
_LS = [None]                        # the LockStep, once bound
_ROWS = [None]                      # K31_PROMPT_ROWS_SPLIT: prows (a prompt piece's attention by rows), when on
if os.environ.get("K31_PROMPT_ROWS_SPLIT", "0") not in ("", "0", "off"):
    from . import prows as _prows_mod
    _ROWS[0] = _prows_mod


def _ls():
    """The LockStep of this forward: None in HOME (K31_DUO_MODES, duomode.py), _LS[0] otherwise."""
    return _LS[0] if _LS[0] is not None and _DMODE.lock_now() else None


_CNT = {"step": None}               # round 9 stage 0: each (layer, call)'s step as unitk saw it (the cut-mean's latch)
from . import residency as _RESP    # K31_RES_PLAN (round 9): the replicated residency plan (residency.py, owner.py)
from . import vsplit as _VSP        # K31_LS_VSPLIT: the sampling step's head by vocabulary halves (vsplit.py)
_VSPL = [None]                      # the VSplit, once bound
# K31_PROMPT_SELFCHECK=1: the first two prompt chunks of each layer also go through the older branch on the same
# inputs (mode t1 and K31_PROMPT_TICK_LAYERS=0 serve the same picks: the outputs must agree to the order of additions)
_SELFCHECK: dict = {}
# K31_BAND_HINT=1 (librtxband_fused_v5.so): the call's band plan right after top-k on the band's stream,
# with the served flags and a hint that sends the RTX for the call's records while the latent down still runs. 2: on a
# stream of its own, beside the send, which then need not wait for it (docs/rtx-answer.md 2)
BAND_HINT = os.environ.get("K31_BAND_HINT", "0") in ("1", "2")
# K31_BAND_HINT_J=1 (with K31_JOINT_FRONT=1): a decode batch of several requests sends the RTX one hint, right after its
# picks are known (the joint calls have none otherwise): the records of up to 16 of the experts they need from it
BAND_HINT_J = os.environ.get("K31_BAND_HINT_J", "0") == "1"
HINT_ASIDE = os.environ.get("K31_BAND_HINT", "0") == "2"
# K31_BAND_SEND_AUX=1 (the lockstep's lean calls with K31_FRONT_HINT): the send runs on the latent down's own stream,
# right behind it and as its programmatic dependent, so it holds its SM before MegaMoE takes them all; nothing but a word
# in memory (_FWORD, written by the routing front's kernel: the call's picks are out) orders it behind the front. On its
# own stream it became ready together with MegaMoE: the request left when MegaMoE ended and the RTX's answer came 37 us
# after it (L13c, where MegaMoE's blocks are placed as soon as the routing is done)
SEND_AUX = os.environ.get("K31_BAND_SEND_AUX", "0") == "1" and os.environ.get("K31_FRONT_HINT", "0") == "1"
_FWORD: list = [None]
# K31_FRONT_EARLY=1 (1.10 item M4, off by default; with K31_BAND_SEND_AUX; docs/rtx-answer.md 16): the routing front
# publishes the call's picks and weights on a word of their own right after its step 3a (warp 12, idle there: k31front.cu
# front_early), the second word of the call's _FWORD slot, and the band's send plans from that word instead of the front's
# own, which comes after the staging slots, the rows and MegaMoE's index half (~3.5 us later at 5 rows: TR19's stamps
# [20] -> [21]). Only the send's cut picks' mean sum (K31_FIN_WORD) needs the rows: it reads them after the tag, behind the
# front's own word (rtxband_fused.cu FrontWait.rword). The stager and MegaMoE keep the front's word. The same bits.
FRONT_EARLY = SEND_AUX and os.environ.get("K31_FRONT_EARLY", "0") == "1"


def _early_of(done):
    """K31_FRONT_EARLY: the early word's address for a call's done word (done: _front_word's tuple or None), or None."""
    return done[0] + 8 if FRONT_EARLY and done is not None else None


def _send_wait(fsaid, early):
    """The send's FrontWait fields: fsaid (said()'s word, counter and tag, with K31_HQ's latent rows' word and the stamps
    row), early (said_early()'s address or None). With the early word the send waits for it and reads the cut picks' rows
    behind the front's own word (rword)."""
    if early is None:
        return fsaid
    f = tuple(fsaid) + (None, None, 0)[len(fsaid) - 3:] if len(fsaid) < 6 else tuple(fsaid)
    return (early,) + f[1:6] + (f[0],)


# K31_BAND_ROWS_EARLY=1 (1.10 items M1 + M3, off by default; with K31_BAND_SEND_AUX; docs/rtx-answer.md 17): the send's
# quantizing threads store the rows into their request slot, fence them and announce them in the doorbell line
# (band_mailbox.h DOOR_ROWS) while its plan still runs; the RTX's poller copies them then, and at the tag only the work
# list (rtxband_svc.cu ACT_ROWS; the sidecar takes the same variable: k31.sh). The same request bytes and the same bits.
ROWS_EARLY = SEND_AUX and os.environ.get("K31_BAND_ROWS_EARLY", "0") == "1"


def _send_rows(fsaid):
    """K31_BAND_ROWS_EARLY: the send's FrontWait fields with rflags bit 0 (fsaid: 3, 6 or 7 of them, _send_wait's)."""
    if not ROWS_EARLY:
        return fsaid
    f = tuple(fsaid)
    f = f + (None, None, 0, None)[len(f) - 3:] if len(f) < 7 else f      # (xword, stamps, mask, rword)
    return f[:7] + (1,)
# K31_FIN_MEAN=1 (docs/tail.md): the finish of a lockstep call launched ahead (K31_LS_UP_AHEAD, K31_BAND_FIN_ROWS) makes
# the cut picks' mean sum itself: the kernel that did could seldom get on an SM before MegaMoE ended, and the finish waited
FIN_MEAN = os.environ.get("K31_FIN_MEAN", "0") == "1"
# K31_SIDE_PRIO=1: the streams of the small kernels that must run beside MegaMoE (the band's hint and send, the cut-mean;
# lockstep.py: h's checksum) at priority -1. While a kernel has blocks it cannot place, every later kernel of its priority
# waits, even one that would fit (engine/tests/graph_edges.py): behind MegaMoE's they waited for its end
SIDE_PRIO = os.environ.get("K31_SIDE_PRIO", "0") == "1"


def _small_stream(dev):
    return torch.cuda.Stream(device=dev, priority=-1 if SIDE_PRIO else 0)


# K31_FRONT_HINT=1 (with K31_BAND_HINT and K31_NOPREP_FRONT): the routing front's kernel makes the call's band plan too
# and sends its hint (csrc/k31front.cu): the served flags and the hint are there when the routing is, without the hint
# kernel's launch, so the cut-mean can start before MegaMoE holds the SMs
FRONT_HINT = os.environ.get("K31_FRONT_HINT", "0") == "1" and BAND_HINT
# K31_HQ=1 (docs/hq.md; needs K31_NOPREP_FRONT, K31_SHARED_I8, K31_SHARED_I8_RING, K31_LS_SHARED_HALF): a lean decode call's
# reads of h (router, latent down, the shared half's gate and up, h's checksum) in one kernel on the forward's stream
# (_hq_call); beside it, on the latent down's stream, the routing front (it polls the router's sums) and the stager
HQ = os.environ.get("K31_HQ", "0") == "1"
# K31_HQ_LATE=1 (with K31_HQ, K31_LS_UP_AHEAD): the shared half's down runs behind MegaMoE, beside the band finish and the
# messages, where the HBM is idle; before it, it held the SMs every block of MegaMoE needs (L14a: h + 26 -> h + 40 us). The
# up-projection launched ahead polls the down's word for this station's shared rows
HQ_LATE = HQ and os.environ.get("K31_HQ_LATE", "0") == "1"
# K31_HQ_DOWN=1 (with K31_HQ_CHAIN, K31_LS_UP_AHEAD; in place of K31_HQ_LATE): the shared half's down right behind the merged
# kernel on the forward's stream, before the stager and MegaMoE. The merged kernel ends about 8 us before the routing front's
# word, for which MegaMoE waits, and the HBM is idle in between (L16's stamps, 12-11): as long as the down takes alone. Behind
# MegaMoE it held the SMs: the up-projection's weights came in 7 us later, and the peer's shared rows last of all
HQ_DOWN = HQ and os.environ.get("K31_HQ_DOWN", "0") == "1" and os.environ.get("K31_HQ_CHAIN", "0") == "1" and \
    os.environ.get("K31_LS_UP_AHEAD", "0") == "1"
if HQ_DOWN:
    HQ_LATE = False
# K31_HQ_CHAIN=1 (with K31_HQ; needs K31_SIDE_PRIO, K31_CARVEOUT): the stager on the forward's stream between the merged
# kernel and MegaMoE, so that each has one predecessor and launches as its programmatic dependent (a launch that also waits
# for another stream's event gets full edges: about 2.3 us after its predecessors' end): MegaMoE's blocks take the SMs one by
# one as the merged kernel's leave them, and set up there. The stager waits for the routing front by its word and for the
# merged kernel at its end. The front must be able to launch while MegaMoE's blocks are pending: hence its priority
HQ_CHAIN = HQ and os.environ.get("K31_HQ_CHAIN", "0") == "1"
# K31_FIN_WORD=1 (docs/tail.md; with K31_HQ_LATE, K31_BAND_SEND_AUX, K31_BAND_FIN_ROWS): the finish of such a call takes
# the band send's completion by a word, and the send makes the cut picks' mean sum (no kernel of its own): MegaMoE is the
# finish's only predecessor, so it is launched at MegaMoE's end without the 2 us a launch with more of them takes
FIN_WORD = (HQ_LATE or HQ_DOWN) and os.environ.get("K31_FIN_WORD", "0") == "1"
# K31_MM_GO=1 (docs/hq.md, "MegaMoE by words"; with K31_HQ_CHAIN and the MegaMoE header that reads it): MegaMoE of such a call
# waits for no kernel's end: for the routing front's word and the merged kernel's (its latent rows are out), and only where
# it comes to a staged expert for the stager's. The stager (K31_MM_GO_SMS blocks) stays the kernel before it on the stream,
# which lets it be launched once all its blocks run
MM_GO = HQ_CHAIN and os.environ.get("K31_MM_GO", "0") == "1"
GO_SMS = int(os.environ.get("K31_MM_GO_SMS", "24") or 24)
GO_PAIRS = int(os.environ.get("K31_MM_GO_PAIRS", "1") == "1")   # (the stager's blocks two to a pair of SMs, as MegaMoE's)
_GO: dict = {"words": None}
if HQ_CHAIN and not (os.environ.get("K31_SIDE_PRIO", "0") == "1" and os.environ.get("K31_CARVEOUT", "0") == "1"):
    raise RuntimeError("K31_HQ_CHAIN=1 needs K31_SIDE_PRIO=1 and K31_CARVEOUT=1")
_HQC: dict = {"idx": -1}           # the call _hq_call launched: its layer, rows, streams, events
# K31_LS_UP_AHEAD=1 (needs K31_LS_LEAN=1; docs/rtx-answer.md 4): a lean call's staged up-projection (k_up_rows) starts
# while its band finish still works, by programmatic dependent launch, and polls the band state's word 18 for this
# station's finished partial instead of following the finish's end. So the finish runs on the forward's own stream, after
# every wait either of the two needs (the cut-mean, the send, the early checksum, the shared rows), it lets its dependents
# launch at its first instruction, and nothing may be recorded or waited for between the two launches
UP_AHEAD = os.environ.get("K31_LS_UP_AHEAD", "0") == "1"
OWN_DONE_WORD = 18                # band_gb300.cuh GbState pad[1]
_UPA: dict = {"ev": None, "ran": False}   # a call's shared rows' event (set by moe_shared_side); its finish ran this way
_IN_EXEC: list = [False]          # inside the runner's execute_model (a serving step), set by its wrapper


def _prompt_ticks() -> bool:
    return _flags.on("K31_PROMPT_PATH") and _flags.num("K31_PROMPT_TICK_LAYERS", 4) > 0
PROMOTE = float(os.environ.get("K31_PROMOTE", "0"))        # residency.py: swaps per layer per token (0 = static)
HALFLIFE = float(os.environ.get("K31_HALFLIFE", "32"))     # tokens, for the residency scores
LAM = 2.0 ** (-1.0 / HALFLIFE)
PROMOTE_WORKERS = int(os.environ.get("K31_PROMOTE_WORKERS", "6"))
BANK_PROMOTE = float(os.environ.get("K31_BANK_PROMOTE", "0"))  # residency.py: bank refills per layer per token
BANK_EXCL = os.environ.get("K31_BANK_EXCL", "0") == "1"       # the Grace bank holds no expert that has an HBM row
# K31_BANK_OWN=1 (the lockstep only; docs/bank-own.md): the bank holds every expert this station owns, rows and band included
BANK_OWN = os.environ.get("K31_BANK_OWN", "0") == "1"
DG_SMS = int(os.environ.get("K31_DG_SMS", "0"))            # 0 = DeepGEMM's default (all SMs)
_RES = []                                                   # the Residency (mode staged)
_LAST_MOE = [-1]                                            # index of the last MoE layer (window test join)
_FIRST_MOE = [-1]                                           # index of the first MoE layer (K31_RES_STREAM eager join)
LM_HEAD = [None]                                            # the target model's LM head weight (force.py)
_STEPS = [0]                                                # execute_model calls (residency.py logs the rate)
SELFCHECK = os.environ.get("K31_SELFCHECK", "1") == "1"
WINDOW_TEST = os.environ.get("K31_WINDOW_TEST", "0") == "1"   # capture test: a side-stream window per MoE layer
_WIN = {"side": None, "ev": None, "buf": None}
SLOTS = 16                  # staging slots per call
GROUPS = 7 if os.environ.get("K31_DEFER", "0") == "1" else 8   # slot groups shared by all layers (vmm.py): layer L
                                                    # stages into group L % GROUPS (with deferral the 8th group is the deferral rows)
STAGE_ROWS = SLOTS * GROUPS  # 128 shared staging rows, first in every layer's tensors
# Deferral (engine/DEFERRAL.md v1): a layer's misses of rank DEFER_FROM..DEFER_TO-1 (0-based, by weight) with a bank
# record, the DEFER_SLOTS strongest by weight^2, are staged in a side-stream window after its MegaMoE call into 16
# shared deferral rows and computed as extra rows of the next layer's call; their share lands after that layer's MoE.
DEFER = os.environ.get("K31_DEFER", "0") == "1"
DEFER_FROM = int(os.environ.get("K31_DEFER_FROM", os.environ.get("K31_STRONG", "3")))
DEFER_TO = int(os.environ.get("K31_DEFER_TO", "12"))
DEFER_SLOTS = min(16, int(os.environ.get("K31_DEFER_SLOTS", "8")))
DEFER_BASE = STAGE_ROWS
FUSED_DEFER = os.environ.get("K31_DEFER_FUSED", "1") == "1"   # Triton plan + completion kernels (defer.py)
# where a late share lands: "layer" = after the next layer's MoE (pseudo rows ride in its MegaMoE call); "mlp" = before
# the next layer's MoE input mix (a small MegaMoE call on the pseudo rows right after its attention)
DEFER_LAND = os.environ.get("K31_DEFER_LAND", "layer")
# shared rows (staging, then deferral; resident rows follow). The VMM mapping needs whole 2 MiB granules for every
# kernel tensor (the smallest row is 344,064 B = 21 x 2^14): the shared row count must be a multiple of 128
DEFER_ROWS = SLOTS
# stage 1 ring: the last RING own rows of each layer hold 2-bit records the lane fetched; they stay mapped
# (on time for later tokens) until a later fetch evicts them (stale rows first, then the lowest residency score)
# block ends (layers 11, 23, ..., 83) defer too (sensitivity map 11-17: their late share costs 0.15 of a skip, the
# cheapest place to defer): the share lands in the stored AttnRes block state the next layer wrote, not in the new
# block's running sum; layers listed in K31_DEFER_SKIP_LAYERS never defer (90, 91: late costs as much as a skip)
DEFER_BLOCKEND = os.environ.get("K31_DEFER_BLOCKEND", "1") == "1"
DEFER_SKIP = {int(x) for x in os.environ.get("K31_DEFER_SKIP_LAYERS", "90,91").split(",") if x.strip()}
_AR = {"res": None}             # the AttnRes stored block states of the current forward ([T, blocks, H])
# per-layer deferral slots (JSON {"<layer>": D}, e.g. /engine/profiles/defer-slots-map.json from the sensitivity map:
# slots in proportion to what a late share saves over a skip in that layer, same total as D = 4 everywhere)
DEFER_SLOTS_MAP = os.environ.get("K31_DEFER_SLOTS_MAP", "")
# cut picks served by their expert's mean output (K31_CUT_MEAN = a directory of runner `--save-means` tables
# means-L{i}.pt, [896, 3584]): a pick with no row that is not deferred adds weight x mean to the call's routed latent sum
# (sensitivity study 11-17: halves the cost of skipping, in-sample)
CUT_MEAN = os.environ.get("K31_CUT_MEAN", "")
# per-layer rank bands (sensitivity study layer-opt.json, {"bands": {"<layer>": [dfrom, dto]}}: on time below dfrom,
# late in [dfrom, dto), skipped from dto; held out: half the KL of uniform bands at the same budget). On time here is
# the serial stager, which serves ranks < 4 at most (unitk's SP): ranks the band puts on time beyond that go late.
LAYER_BANDS = os.environ.get("K31_LAYER_BANDS", "")
# K31_RES_MAXRANK=R: a token's picks of weight rank >= R (0-based) are cut even when their expert has an HBM row (fewer
# distinct experts per MegaMoE call: 2.62 us each); with K31_CUT_MEAN they get the mean substitution like any cut.
# K31_RES_MAXRANK_MAP: JSON {"caps": {"<layer>": R}} per MoE layer (others: K31_RES_MAXRANK). Default 16 = off.
RES_MAXRANK = int(os.environ.get("K31_RES_MAXRANK", "16"))
RES_MAXRANK_MAP = os.environ.get("K31_RES_MAXRANK_MAP", "")
# K31_STAGE_ALL=1: every pick of an expert staged for the call uses its staging row, at any rank and in any row (unitk
# ALLROWS; the same in the torch rounds of calls past 16 rows), not only the candidate picks of rank < strong that
# staged it: the same records, the same distinct experts in MegaMoE. Not with K31_DEFER=1 (a deferred pick of a staged
# expert would be served twice). Default 0: candidate picks only.
STAGE_ALL = os.environ.get("K31_STAGE_ALL", "0") == "1"
# K31_POLICY=FILE (policy.py): per-layer, per-rank expert-miss policies (hit / band / stage / defer / mean / skip),
# compiled at bind into each layer's resident cap, staging ranks, deferral range, band on/off + cap and mean on/off;
# it takes precedence over K31_STRONG, K31_LAYER_BANDS, K31_RES_MAXRANK(_MAP) and K31_DEFER_TO for those values
POLICY = os.environ.get("K31_POLICY", "")
BAND_SERVED = os.environ.get("K31_BAND_SERVED", "0") == "1"
# K31_LATE=1: the late tier on the Grace pool (latetier.py): a decode call's bank picks that nothing serves
# on time are computed by the pool's cores and land half a layer late (one up GEMV per layer beside the next attention)
LATE = os.environ.get("K31_LATE", "0") not in ("", "0")
_LT: list = [None]                  # latetier.Tier once bound
# K31_PRESTAGE=1 (prestage.py): decode pre-staging -- a side stream predicts each MoE layer's picks from its inputs
# (the MoE input without the layer's attention output) at the end of _pre_attn_norm and stages their records while
# the attention runs; the MoE call maps its real picks onto them and stages only the misses (unitk PRE + FILL)
PRESTAGE = os.environ.get("K31_PRESTAGE", "0") == "1"
# K31_STAGE_ROWS=c0,c1,... (decode, mode staged): row p of a request's verify block (p = 0 the bonus row, then the
# drafts) stages its picks of rank < min(strong, c_p) only; later rows take the last value. A draft row is used only
# when the drafts before it were accepted (per-position acceptance ~0.69 / 0.43 / 0.24 / 0.14 at 4 drafts), so its
# strong misses buy less KLD per staged record; with K31_STAGE_ALL a staged expert still serves its picks in every row
STAGE_ROWCAPS = [int(x) for x in os.environ.get("K31_STAGE_ROWS", "").split(",") if x.strip()]
_RCAP: list = [None]                # int32 [16] per row of a decode call (bind)
# K31_STAGE_SP=8 (unitk.SP; needs K31_DECODE_SPLIT=1): a policy may stage ranks 0-7 instead of 0-3.
# K31_STAGE_CAP=n (1..16; a policy's `stage_cap` per layer wins): a decode call stages at most n records, the candidates
# with the largest routing weight first (unitk's order), so a layer's staging time per call is bounded whatever ranks
# its policy stages. Default: the 16 slots of the call.
STAGE_SP = int(os.environ.get("K31_STAGE_SP", "4") or 4)
ONE_ROWS = 16 if STAGE_SP == 4 else 8                # the largest call the one-round plan takes (unitk)
STAGE_CAP = int(os.environ.get("K31_STAGE_CAP", "0") or 0) or None
# K31_STAGE_PRIOR=p0,p1,... (as K31_BAND_PRIOR): the experts a decode call stages are ordered by their largest routing
# weight x the prior chance that the pick's row is accepted (row p of a verify block: p0 the bonus row, then the
# drafts; later rows take the last value) instead of by weight alone. It decides which experts keep a slot when a
# call has more candidates than K31_STAGE_CAP (or than its 16 slots); calls under the cap stage what they staged.
STAGE_PRIOR = [float(x) for x in os.environ.get("K31_STAGE_PRIOR", "").split(",") if x.strip()]
_RPRI: list = [None]                # float32 [16] per row of a decode call (bind)
# K31_RES_ROWS=c0,c1,... (decode, mode staged): row p of a request's verify block keeps its resident picks of rank
# < min(the layer's resident cap, c_p) only; the others are cut and take the mean substitute (K31_CUT_MEAN), exactly as
# the layer's resident cap treats its picks. Later rows take the last value. A draft row counts only when the drafts
# before it were accepted, so its weak picks cost MegaMoE time for less closeness than the bonus row's.
RES_ROWCAPS = [int(x) for x in os.environ.get("K31_RES_ROWS", "").split(",") if x.strip()]
_RRES: list = [None]                # int32 [16] per row of a decode call (bind)
# K31_DECODE_SPLIT=1: a decode step of more than 8 rows (several requests' verify blocks in one batch) runs each MoE
# layer as one call per verify block instead of one call for the batch, so every request gets what a request alone
# gets: the RTX band (it takes calls of up to 8 rows), the call's 16 staging slots, the per-row staging caps, the
# resident caps and the accepted-row residency scores. Without it a batch of 9-16 rows loses the band and shares one
# call's slots, and a batch of more than 16 rows (4 requests x (1 + 4 drafts) = 20) takes the one-round fallback
# below: no band, 16 slots for the whole batch, and residency scores from every row with the decay of a prompt chunk.
# Applies to calls captured into CUDA graphs and to eager decode-only steps of up to K31_DECODE_SPLIT_MAX rows
# (default 40); prompt chunks keep the prompt path. Not with K31_DEFER, K31_PRESTAGE, K31_MEGAMOE_NOPREP, K31_LATE.
# K31_DECODE_SPLIT_ROWS=n (1..8, default 8 = the band's call size): the largest batch that stays one call. With few
# drafts several requests fit in 8 rows (4 requests x (1 + 1 draft)) and share one call's band experts, staging
# slots and K31_STAGE_CAP; n = the rows of one verify block gives every request its own call there too.
DECODE_SPLIT = os.environ.get("K31_DECODE_SPLIT", "0") == "1"
SPLIT_ROWS = int(os.environ.get("K31_DECODE_SPLIT_ROWS", "8") or 8)   # the largest call that is not split
SPLIT_MAX = int(os.environ.get("K31_DECODE_SPLIT_MAX", "40"))
SPLIT_FULL = os.environ.get("K31_DECODE_SPLIT_FULL", "0") == "1"
PEND_ROWS = 64                      # rows of the accepted-row buffers with the split (residency.py)
_SPLIT: dict = {"block": SPLIT_ROWS, "rows": SPLIT_ROWS, "P": 1, "sub": False, "row0": 0, "call": 0, "decode": False,
                "seen": set()}


# K31_DRAFTS_BY (drafts.py): the rows of a conversation in a decode step besides 1 + DRAFTS, largest first
_DRAFTS_ROWS = sorted({1 + int(k) for k in os.environ.get("K31_DRAFTS_BY", "").split(",") if k.strip()}, reverse=True)


def split_block(P: int, rows: int = SPLIT_ROWS) -> int:
    """Rows per call of a split batch: as many whole verify blocks (P rows each) as fit in `rows`, else `rows`."""
    return P * (rows // P) if P <= rows else rows


def split_blocks(T: int, block: int, rows: int = SPLIT_ROWS) -> list:
    """The row ranges [(a, b), ...] of a decode batch of T rows as calls of `block` rows (a whole number of verify
    blocks, at most `rows`); a tail of up to `rows` rows (the last blocks plus a graph's padding rows) is one call.
    K31_DECODE_SPLIT_FULL=1: calls of `rows` rows whatever a verify block has, the last one of the rest: the fewest calls
    (of the RTX, of staging slots); a request's rows may lie in two."""
    out, a = [], 0
    if SPLIT_FULL:
        block = rows
    elif rows < T <= 8 * max(_DRAFTS_ROWS, default=0) and T % block:   # K31_DRAFTS_BY: up to eight, of fewer rows each
        q = next((q for q in _DRAFTS_ROWS if T % q == 0), None)
        block = split_block(q, rows) if q is not None else block
    while T - a > rows:
        out.append((a, a + block))
        a += block
    if T > a:
        out.append((a, T))
    return out


class _PadRows:
    """MegaMoE skips the rows the forward context marks as padding: a call on rows [a, b) of the batch needs the
    mask's rows (as prompt_path._PaddingSlice; a no-op without a forward context or a mask)."""

    def __init__(self, a, b):
        self.a, self.b, self.ctx, self.p = a, b, None, None

    def __enter__(self):
        try:
            from vllm.forward_context import get_forward_context, is_forward_context_available
            if is_forward_context_available():
                ctx = get_forward_context()
                p = getattr(ctx, "is_padding", None)
                if p is not None and p.shape[0] > self.b - self.a:
                    self.ctx, self.p = ctx, p
                    ctx.is_padding = p[self.a:self.b]
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        if self.ctx is not None:
            self.ctx.is_padding = self.p


def _split_wanted(hidden_states) -> bool:
    """K31_DECODE_SPLIT: this MoE call is a decode batch to run block by block (not already one of its blocks; a
    call inside a graph capture, or an eager step in which no request brings more rows than a verify block)."""
    return DECODE_SPLIT and hidden_states.dim() == 2 and not _SPLIT["sub"] and \
        _SPLIT["rows"] < hidden_states.shape[0] <= SPLIT_MAX and \
        (_SPLIT["decode"] or torch.cuda.is_current_stream_capturing() or _breakable_capture())


def _split_call(one, hidden_states, idx: int = -1):
    """K31_DECODE_SPLIT: one MoE layer over a decode batch as one call per verify block (split_blocks). `one(rows)`
    is the whole decode-size path (router, band, plan, staging, MegaMoE, finish, up-projection) on those rows; the
    plan reads the block's first row from _SPLIT for the accepted-row buffers. A call's output is copied out before
    the next call runs (kernels may return buffers they reuse)."""
    T = hidden_states.shape[0]
    blocks = split_blocks(T, _SPLIT["block"], _SPLIT["rows"])
    if T not in _SPLIT["seen"]:
        _SPLIT["seen"].add(T)
        _LOG(f"decode split: a batch of {T} rows as calls of {[b - a for a, b in blocks]} rows (first seen in layer "
             f"{idx}, capturing {torch.cuda.is_current_stream_capturing()})")
    out = None
    _SPLIT["sub"] = True
    try:
        for k, (a, b) in enumerate(blocks):
            _SPLIT["row0"], _SPLIT["call"] = a, k
            with _PadRows(a, b):
                y = one(hidden_states[a:b])
            if out is None:
                out = torch.empty((T,) + tuple(y.shape[1:]), dtype=y.dtype, device=y.device)
            out[a:b].copy_(y)
    finally:
        _SPLIT["sub"], _SPLIT["row0"], _SPLIT["call"] = False, 0, 0
    return out


# K31_DECODE_JOINT=1|2 (with K31_DECODE_SPLIT=1): a decode batch that the split runs as one MoE call per verify block
# shares the work that does not depend on the request. Every request keeps its own plan (unitk with its row caps,
# stage cap, slot group and accepted-row offsets), its own RTX band call and its own staged records, as in the split:
# the same picks are computed, staged, sent to the band or given the mean.
#   1: the dense parts of a MoE layer (router gate + top-k, latent down-projection, shared experts, RMSNorm +
#      up-projection) run once per "dense chunk" (consecutive verify blocks of at most K31_DECODE_JOINT_DENSE rows in
#      all, default 16 = the largest call of the decode-size kernels) instead of once per block; the MegaMoE section
#      (plan, band send, stager, MegaMoE, band finish / mean) still runs per block. (The int8 GEMV takes 8 rows per
#      launch: a 10-row chunk costs it two launches, as two 5-row blocks do; the router gate, top-k, the shared
#      experts and the fused up-projection take a chunk in one. K31_DECODE_JOINT_DENSE=40 makes the batch one chunk:
#      20 rows are then 3 int8 launches instead of 4, and the up-projection leaves its fused 16-row kernel.)
#   2: as 1, and one MegaMoE call per layer for the whole batch: block j's plan addresses slot group (L + j) % 8, the
#      blocks' records are staged one after another, their band calls are sent ahead (the mailbox holds 4) and
#      finished after the one MegaMoE call, so a resident expert that several requests pick is read once per step and
#      MegaMoE's fixed cost is paid once. Layers or batches it does not cover (more blocks than slot groups, more
#      band calls than mailbox slots, a band without the fused v4 finish) take level 1.
#      With K31_BAND_HINT its band calls go without hints (each send plans its call and writes its own served flags).
# K31_DECODE_JOINT_CHECK=n: the first n eager decode batches per layer run the split, level 1 and level 2 on the same
# rows and log whether the outputs are bit-equal (start-up dummy runs; the batch then continues with the joint output).
DECODE_JOINT = int(os.environ.get("K31_DECODE_JOINT", "0") or 0)
# K31_LS_JOINT=1 (with K31_LS and K31_DECODE_JOINT=2): the lockstep's joint decode batches: level 2's one MegaMoE call
# computes this station's experts for every request's rows, then one exchange of the layer's partial (all rows, the big
# slots) before the routed output transform. Layers or batches of level 1 run the split (an exchange per request)
LS_JOINT = os.environ.get("K31_LS_JOINT", "0") == "1"
JOINT_DENSE_ROWS = int(os.environ.get("K31_DECODE_JOINT_DENSE", "16") or 16)
JOINT_CHECK = int(os.environ.get("K31_DECODE_JOINT_CHECK", "0") or 0)
# K31_DECODE_JOINT_STAT=1 (a counting run, not a speed run: ~15 small launches per layer): level 2 counts, per joint
# call, the records staged, the records another block of the call stages too, and the distinct rows MegaMoE reads
# against the sum of the blocks' own; logged every 2,000 steps.
JOINT_STAT = os.environ.get("K31_DECODE_JOINT_STAT", "0") == "1"
# K31_J0=1 (1.5, the first step of J; off by default): level 2's one MegaMoE call waits for the band
# stream's sends of all its blocks (main.wait_event(band_ev) before the call), so no send is left to start after
# MegaMoE's blocks have taken every SM. Nothing else changes: the same sends, plans, stagers, finishes and bits.
J0 = os.environ.get("K31_J0", "0") == "1"
# K31_BAND_J=1 (1.5; off unless set, as fast.env does; needs a band library with the joint kernels, e.g.
# K31_BAND_FUSED_LIB=librtxband_fused_j.so): level 2's band calls go out in one send launch (block j = verify block
# j's send: the same plan, bytes and tag protocol, seq = the state's + 1 + j), MegaMoE waits for it (as K31_J0), one
# cut-mean launch takes all rows (the served flags row by row), and one finish launch adds every block's rows (call j's
# bound opens when call j - 1 is done, as today's finishes one after the other; band.py finish_joint). The same request
# bytes, RTX rows and per-row adds.
BAND_J = os.environ.get("K31_BAND_J", "0") == "1"
BAND_NSLOT = 5                      # band_mailbox.h NSLOT: calls the mailbox holds before one is finished
_JT: dict = {"on": False, "r0": 0, "msum": None, "checks": {}, "seen": set(), "level": {}}


def dense_chunks(blocks: list, rows: int = JOINT_DENSE_ROWS) -> list:
    """Consecutive verify blocks grouped into dense chunks of at most `rows` rows: [(first row, end row, [blocks])].
    The fewest chunks a greedy fill needs, then as even as whole blocks allow (20 rows of 5-row blocks at 16:
    10 + 10, not 15 + 5). A block larger than `rows` is a chunk by itself."""
    if not blocks:
        return []
    n, used = 1, 0
    for a, b in blocks:                                  # the fewest chunks
        if used and used + (b - a) > rows:
            n, used = n + 1, 0
        used += b - a
    out, cur, left = [], [], n
    total = blocks[-1][1] - blocks[0][0]
    target = total / n
    for i, (a, b) in enumerate(blocks):
        size = (cur[-1][1] - cur[0][0]) if cur else 0
        rest = len(blocks) - i                           # blocks not placed yet, this one included
        if cur and (size + (b - a) > rows or (left > 1 and size >= target - 1e-9) or rest < left):
            out.append((cur[0][0], cur[-1][1], cur))
            cur, left = [], left - 1
        cur.append((a, b))
    out.append((cur[0][0], cur[-1][1], cur))
    return out


def _joint_level(st, blocks: list) -> int:
    """The joint level this layer runs a batch of these blocks at (see K31_DECODE_JOINT)."""
    if DECODE_JOINT < 2 or getattr(st, "jstagers", None) is None or len(blocks) > GROUPS or \
            max(b - a for a, b in blocks) > ONE_ROWS:
        return min(DECODE_JOINT, 1)
    # (K31_BAND_HINT: a joint call goes out without a hint; the RTX starts on it when its send lands)
    band_on = st.band_map is not None and getattr(st, "band_ok", True)
    if band_on and not (TAIL1 and BAND_FIN_SIDE and BAND_SIDE and _BAND.get("fused") is not None
                        and getattr(st, "jtags", None) is not None and len(blocks) <= BAND_NSLOT
                        and max(b - a for a, b in blocks) <= 8):
        return 1
    return 2


def _joint_stat(rows: list) -> None:
    """K31_DECODE_JOINT_STAT: [calls, blocks, records staged, records staged by an earlier block too, rows read by the
    blocks one by one, distinct rows of the call] += this call's (device counters, no host sync)."""
    dev = rows[0][0].device
    if _JT.get("stat") is None:
        _JT["stat"] = torch.zeros(6, dtype=torch.int64, device=dev)
    c = _JT["stat"]
    sl = torch.stack([sg for _r, sg in rows]).long()                     # [B, SLOTS] bank indices, -1 = none
    live = sl >= 0
    B = sl.shape[0]
    flat = sl.reshape(-1)
    same = (flat[:, None] == flat[None, :]) & live.reshape(-1)[:, None] & live.reshape(-1)[None, :]
    blk = torch.arange(B, device=dev).repeat_interleave(sl.shape[1])
    dup = (same & (blk[None, :] < blk[:, None])).any(1).sum()            # staged by an earlier block as well
    own = torch.zeros(B, 2048, dtype=torch.int64, device=dev)
    for j, (r, _sg) in enumerate(rows):
        ok = r >= 0
        own[j].scatter_(0, r.long().clamp_min(0).reshape(-1), ok.reshape(-1).long())
    # (staged rows of different blocks are different rows, so only resident rows can coincide)
    c += torch.stack([torch.ones((), dtype=torch.int64, device=dev), torch.full((), B, dtype=torch.int64, device=dev),
                      live.sum(), dup, (own > 0).sum(), (own.sum(0) > 0).sum()])


def _joint_moe(self, st, chunks: list, fronts: list, lds: list, psrcs: list = None, ls=None, plan=None):
    """K31_DECODE_JOINT=2: the MegaMoE section of one layer for a decode batch, one MegaMoE call for all its rows.
    fronts[c] = (latent rows, weights, ids, ...) of dense chunk c (the latent rows may be pending on the aux stream:
    lds holds their events). Per verify block: unitk's plan into its own slot group, its band call (sent ahead,
    its tag kept for the finish), its records staged; then one MegaMoE call; then per block the band finish (with the
    cut picks' mean sum and the RMSNorm statistic, K31_TAIL1) or the mean substitution. Returns the routed latent sum
    [T, LATENT]; the band finishes may be pending on the fin stream (_FIN, joined by the routed output transform)."""
    from . import unitk
    from . import defer as _dm
    if st.row_map is None:
        raise RuntimeError(f"K31 layer {st.idx}: experts not bound (load_model hook did not run)")
    if _RES and st.idx == _FIRST_MOE[0]:                 # K31_RES_STREAM (as _forward): an eager step waits for the
        _RES[0].join_eager()                             # tick's GPU work here
    main = torch.cuda.current_stream()
    band_on = st.band_map is not None and getattr(st, "band_ok", True)
    tail = band_on and getattr(st, "msum", None) is not None
    gb, fz = _BAND.get("gb"), _BAND.get("fused")
    base_g = st.idx % GROUPS
    blocks = []                                          # (a, b, chunk index, first row of the chunk)
    for c, (ca, _cb, blks) in enumerate(chunks):
        blocks += [(a, b, c, ca) for a, b in blks]
    band_ev = hint_ev = None
    if band_on and plan is not None and BAND_HINT_J and fz is not None and fz.has_hint_joint:
        if _BSIDE.get("hint") is None:                   # K31_BAND_HINT_J: the RTX starts reading the records now
            _BSIDE["hint"] = _small_stream(main.device)
        hs = _BSIDE["hint"]
        hs.wait_stream(main)
        with torch.cuda.stream(hs):
            fz.hint_joint(plan[1], plan[0], st.row_map, st.band_map)
            hint_ev = torch.cuda.Event()
            hint_ev.record(hs)
    if band_on:                                          # the sends, each block's rows and work list, on the band stream
        if _BSIDE["stream"] is None:
            _BSIDE["stream"] = _small_stream(main.device)
        bs = _BSIDE["stream"]
        bs.wait_stream(main)
        for ev in lds:                                   # the send quantizes the latent rows
            bs.wait_event(ev)
        with torch.cuda.stream(bs):
            if BAND_J:                                   # K31_BAND_J: one launch, block j's tag into st.jbuf
                jblocks = []
                for j, (a, b, c, ca) in enumerate(blocks):
                    x, w, ids = fronts[c][:3]
                    ib, wb = ids[a - ca:b - ca], w[a - ca:b - ca]
                    jblocks.append(((ib if ib.dtype == torch.int32 else ib.int()).contiguous(),
                                    (wb if wb.dtype == torch.float32 else wb.float()).contiguous(),
                                    x[a - ca:b - ca].contiguous(), st.jserved_rows[a:b] if BAND_SERVED else None))
                fz.qsend_joint(jblocks, st.row_map, st.band_map, st.band_stats, st.idx, st.jbuf,
                               cap=getattr(st, "band_cap", None))
            else:
                for j, (a, b, c, ca) in enumerate(blocks):
                    x, w, ids = fronts[c][:3]
                    _band_send(st, x[a - ca:b - ca], ids[a - ca:b - ca], w[a - ca:b - ca],
                               served=st.jserved[j] if BAND_SERVED else None)
                    st.jtags[j:j + 1].copy_(gb.st[1:2])   # the call's tag (0: nothing sent) for its finish
            band_ev = torch.cuda.Event()
            band_ev.record(bs)
    rows, served = [], []
    for j, (a, b, c, ca) in enumerate(blocks):           # the plans: block j stages into slot group (L + j) % GROUPS
        _x, w, ids = fronts[c][:3]
        if plan is not None:                             # (K31_JOINT_FRONT made them)
            rows.append((plan[2][a:b], plan[3][j]))
            served.append((st.jserved_rows[a:b] if BAND_J else st.jserved[j]) if (band_on and BAND_SERVED) else None)
            continue
        r, stage = unitk.plan(ids[a - ca:b - ca], w[a - ca:b - ca], st.row_map, st.bank_map, st.strong,
                              SLOTS * ((base_g + j) % GROUPS), score=st.score, lam=LAM, stats=st.stats,
                              pend=getattr(st, "pend", None), resmax=st.resmax, rowcap=_RCAP[0], cap=st.stage_cap,
                              row0=a, rowprior=_RPRI[0], rowres=_RRES[0],
                              psrc=psrcs[c][a - ca:b - ca] if psrcs is not None and getattr(st, "pend", None) is not None
                              else None)
        rows.append((r, stage))
        served.append((st.jserved_rows[a:b] if BAND_J else st.jserved[j]) if (band_on and BAND_SERVED) else None)
    fs = None
    if tail:
        if _FIN["stream"] is None:
            _FIN["stream"] = _small_stream(main.device)
        fs = _FIN["stream"]
        if st.cut_mean is not None:                      # the mean sums beside the stagers and MegaMoE
            fs.wait_stream(main)                         # the plans' row ids
            with torch.cuda.stream(fs):
                fs.wait_event(band_ev)                   # the sends' served flags
                if BAND_J:                               # one launch over the batch's rows (the kernel works row by row)
                    nt = blocks[-1][1]
                    if plan is not None:
                        w_all, i_all, r_all = plan[:3]
                    else:
                        r_all = rows[0][0] if len(rows) == 1 else torch.cat([r for r, _s in rows])
                        i_all = fronts[0][2] if len(fronts) == 1 else torch.cat([f[2] for f in fronts])
                        w_all = fronts[0][1] if len(fronts) == 1 else torch.cat([f[1] for f in fronts])
                    sv = st.jserved_rows[:nt] if (band_on and BAND_SERVED) else None
                    _dm.cut_mean_pre(_JT["msum"][:nt], r_all, i_all, w_all, st.cut_mean,
                                     band=st.band_map if sv is None else None, served=sv)
                else:
                    for j, (a, b, c, ca) in enumerate(blocks):
                        _x, w, ids = fronts[c][:3]
                        sv = served[j]
                        _dm.cut_mean_pre(_JT["msum"][a:b], rows[j][0], ids[a - ca:b - ca], w[a - ca:b - ca],
                                         st.cut_mean, band=st.band_map if sv is None else None, served=sv)
    if JOINT_STAT:
        _joint_stat(rows)
    many = getattr(st, "jmany", None) if plan is not None and 1 < len(blocks) <= BAND_NSLOT else None
    if many is not None:                                 # K31_STAGE_MANY: the blocks' records in one launch
        many(st.bank_ptr, plan[3], [(base_g + j) % GROUPS for j in range(len(blocks))])
    else:
        for j in range(len(blocks)):
            st.jstagers[(base_g + j) % GROUPS](st.bank_ptr, rows[j][1])
    for ev in lds:                                       # prep and MegaMoE read the latent rows
        main.wait_event(ev)
    one = len(fronts) == 1
    x = fronts[0][0] if one else torch.cat([f[0] for f in fronts])
    ids = fronts[0][2]
    if plan is not None:
        w, _ids, rall = plan[:3]
    else:
        w = fronts[0][1] if one else torch.cat([f[1] for f in fronts])
        rall = rows[0][0] if len(rows) == 1 else torch.cat([r for r, _s in rows])
    if (J0 or BAND_J) and band_ev is not None:           # K31_J0 / K31_BAND_J: the call (prep included) after the sends
        main.wait_event(band_ev)
    out = None
    if plan is not None and _JT.get("views") is not None:     # K31_MANY_NOPREP: its inputs are there
        out = _nop().megamoe_many(self, x)
    elif DECMOE:                                             # K31_DECMOE: our own kernel
        out = _nop().decmoe_rows(self, x, w, rall.to(ids.dtype), SHARED)
    if out is None:
        out = _orig["forward"](self, x, w, rall.to(ids.dtype), None)
    if tail and out.dim() == 2 and out.is_contiguous() and out.dtype == torch.bfloat16:
        if st.up_eps is None:
            moe = _MOE.get(st.idx)
            rot = getattr(moe, "routed_output_transform", None) if moe is not None else None
            st.up_eps = float(getattr(getattr(rot, "norm", None), "variance_epsilon", 1e-6))
        fs.wait_stream(main)                             # after MegaMoE
        if hint_ev is not None:                          # (done long ago: a graph's streams must end joined)
            fs.wait_event(hint_ev)
        with torch.cuda.stream(fs):
            fs.wait_event(band_ev)
            # K31_LS_JOINT_LEAN: the same by rows, and the last row's block sends the batch's partial (ls.exchange then
            # only receives)
            snd = ls.joint_send(st.idx, blocks[-1][1]) if ls is not None and BAND_J and fz.has_joint_rows else None
            if snd is not None:
                fs.wait_event(snd[1])
                fz.finish_joint_rows([(out[a:b], _JT["msum"][a:b] if st.cut_mean is not None else None)
                                      for a, b, _c, _ca in blocks], st.jbuf, ls=snd[0])
            elif BAND_J:                                 # K31_BAND_J: one launch, block j with its tag from st.jbuf
                fz.finish_joint([(out[a:b], _JT["msum"][a:b] if st.cut_mean is not None else None, st.jrstd[a:b])
                                 for a, b, _c, _ca in blocks], st.jbuf, eps=st.up_eps)
            else:
                for j, (a, b, c, ca) in enumerate(blocks):
                    gb.st[1:2].copy_(st.jtags[j:j + 1])   # this block's call
                    _band_finish(st, out[a:b], msum=_JT["msum"][a:b] if st.cut_mean is not None else None,
                                 rstd=st.jrstd[a:], eps=st.up_eps)
            fev = torch.cuda.Event()
            fev.record(fs)
        _FIN["ev"] = fev                                 # joined in the routed output transform (_fin_join)
        _FIN["keep"] = (rows, fronts, x, w, rall)        # referenced until the join
        _JT["rstd"] = st.jrstd
        return out
    assert not band_on, "K31_DECODE_JOINT=2: a band layer without the fused tail finish must take level 1"
    if st.cut_mean is not None:                          # one launch for the batch (the kernel works row by row)
        _dm.cut_mean(out, rall, ids if one else torch.cat([f[2] for f in fronts]), w, st.cut_mean)
    _JT["rstd"] = None
    return out
# K31_W8I_DRAFT=1: the drafter's linears and the FP8 head copy on the int8 GEMV (w8i.py) instead of W8A16 / Marlin
W8I_DRAFT = os.environ.get("K31_W8I_DRAFT", "0") == "1"
# K31_FORCE_DRAFTS=1: in forced decoding (force.py, the KLD harness) the
# drafts of a forced request are the next reference tokens up to an accepted count drawn per step from the bench's
# per-position acceptance (K31_FORCE_ACCEPT, P(draft i accepted); pooled DRAFTS-4 bench windows 11-18: 2.54 tokens
# per step), then a wrong token: verify forwards keep their 5 rows and the engine advances ~2.5 tokens per step, as
# when it serves, so the expert cache adapts per token at the serving rate (the drafter's own guesses of reference
# text accepted ~1.2-1.9 per step: the cache adapted ~2x more per token than in serving). The drafter still runs.
FORCE_DRAFTS = os.environ.get("K31_FORCE_DRAFTS", "0") == "1"
FORCE_ACCEPT = [float(v) for v in os.environ.get("K31_FORCE_ACCEPT", "0.665,0.432,0.266,0.180").split(",") if v]
FORCE_SEED = int(os.environ.get("K31_FORCE_SEED", "1234"))
# K31_FORCE_REJECT=drafter: the first emulated rejection is the drafter's own draft when it differs
# from the reference (else token + 1) and the later drafts stay the drafter's, so rejected rows route like plausible
# text, as in serving ("next", the default: token + 1 at every rejected position: junk rows that took band-cap places
# and staging slots from the real rows of their call)
FORCE_REJECT = os.environ.get("K31_FORCE_REJECT", "next")
# K31_FORCE_RESEED=1 (test only: the determinism probe): every forced request draws its acceptances from its own
# generator, seeded with K31_FORCE_SEED when the request arrives (force.py), so the same request decodes in the same
# verify blocks however many requests came before it and whenever the next one arrives (one shared generator reseeded
# at arrival let the next request's arrival reseed the last steps of the one before: P1, 12-09)
FORCE_RESEED = os.environ.get("K31_FORCE_RESEED", "0") == "1"
_FD: dict = {"gen": None, "p": None, "steps": 0, "rows": 0, "gens": {}}


def _force_drafts(idx_mapping, seq_lens, draft_tokens, cu_num_logits) -> None:
    """Rewrite the forced requests' drafts in the runner's per-slot draft table before the verify inputs are built
    (vllm's combine_sampled_and_draft_tokens): draft j of batch row b sits at input position F + j, F = seq_len -
    num_logits (the last sampled token), and must be the token at that sequence position, force.tok[slot, F + j - 1];
    the first emulated rejection gets (token + 1) % V; slots without a forced token keep the drafter's drafts."""
    from . import force
    ft = force.INSTANCE[0]
    S = draft_tokens.shape[-1]
    if ft is None or S == 0 or not getattr(ft, "live", True):   # no request with forced tokens: nothing below changes
        return                                           # a draft (30 kernels, 68 us of a plain decode step: L13a)
    nr = idx_mapping.shape[0]
    dev = draft_tokens.device
    if _FD["gen"] is None:
        _FD["gen"] = torch.Generator(device=dev).manual_seed(FORCE_SEED)
        p = (FORCE_ACCEPT + [0.0] * S)[:S]
        _FD["p"] = torch.tensor(p, dtype=torch.float32, device=dev)
    slots = idx_mapping.long()
    nl = (cu_num_logits[1:nr + 1] - cu_num_logits[:nr]).long()
    nd = nl - 1
    F = seq_lens[:nr].long() - nl
    j = torch.arange(1, S + 1, device=dev)
    pos = (F[:, None] + j[None, :] - 1).clamp(0, ft.tok.shape[1] - 1)
    forced = ft.tok[slots[:, None], pos].to(draft_tokens.dtype)
    if FORCE_RESEED:                                     # each slot's own generator (force.py made it on arrival)
        u = torch.stack([torch.rand(1, generator=_FD["gens"].get(int(s_), _FD["gen"]), device=dev)[0]
                         for s_ in idx_mapping.tolist()])
    else:
        u = torch.rand(nr, generator=_FD["gen"], device=dev)
    n = (u[:, None] < _FD["p"][None, :]).sum(1)
    cur = draft_tokens[slots]
    if FORCE_REJECT == "drafter":
        rej = torch.where(cur != forced, cur, (forced + 1) % 163840)
        want = torch.where(j[None, :] <= n[:, None], forced, rej)
        lim = torch.minimum(n + 1, nd)
    else:
        want = torch.where(j[None, :] <= n[:, None], forced, (forced + 1) % 163840)
        lim = nd
    use = (forced >= 0) & (j[None, :] <= lim[:, None]) & (F[:, None] >= 0)
    draft_tokens[slots] = torch.where(use, want, cur)


def _patch_combine(runner_module) -> None:
    """K31_FORCE_DRAFTS: wrap the runner module's combine_sampled_and_draft_tokens (verify inputs from the per-slot
    draft table)."""
    orig = getattr(runner_module, "combine_sampled_and_draft_tokens", None)
    if orig is None or getattr(orig, "_k31", False):
        _LOG(f"forced drafts: {runner_module.__name__} has no combine_sampled_and_draft_tokens; not installed")
        return

    def combine(input_ids, idx_mapping, last_sampled_tokens, query_start_loc, seq_lens, prefill_len, draft_tokens,
                cu_num_logits, num_logits, num_new_sampled_tokens=1):
        if num_new_sampled_tokens == 1 and draft_tokens.shape[-1] > 0:
            _force_drafts(idx_mapping, seq_lens, draft_tokens, cu_num_logits)
        return orig(input_ids, idx_mapping, last_sampled_tokens, query_start_loc, seq_lens, prefill_len, draft_tokens,
                    cu_num_logits, num_logits, num_new_sampled_tokens)
    combine._k31 = True
    runner_module.combine_sampled_and_draft_tokens = combine
    _LOG(f"forced drafts: reference tokens as drafts, accepted per step with P(i) = {FORCE_ACCEPT} "
         f"({1 + sum(FORCE_ACCEPT):.2f} tokens per step at full drafts), seed {FORCE_SEED}")
# K31_TAIL1=1 (needs K31_BAND_FIN_SIDE=1 and librtxband_fused_v4.so): the cut picks' mean sum is
# computed into a float32 buffer beside the stager and MegaMoE (defer.cut_mean_pre on the fin stream right after
# unitk), and one kernel after MegaMoE (the v4 band finish) adds the band rows and that sum in one rounding and writes
# the routed up-projection's RMSNorm statistic, which the up GEMM reads (w8a16 NORM 2): the cut-mean, rms_norm and add
# kernels leave the chain
TAIL1 = os.environ.get("K31_TAIL1", "0") == "1"
_FUSED_LIB = os.environ.get("K31_BAND_FUSED_LIB", "")
_POLICY: dict = {}
# RTX band (band.py): picks without a resident row whose expert has a record in the band sidecar's store
# (rtxband/code/band/sidecar.py) are computed on the RTX PRO 6000 from 2-bit records, on time. K31_BAND = the mailbox
# segment (/dev/shm/...); K31_BAND_N = records per layer: the experts ranked K31_HBM .. K31_HBM + N - 1 by K31_RANK
# (the bank's static start follows them: native rows, band and bank are disjoint). The sidecar writes
# <segment>.map.npy (int32 [93, 896] store slots, -1 = none) and <segment>.ready once its store is loaded.
BAND = os.environ.get("K31_BAND", "")
BAND_N = int(os.environ.get("K31_BAND_N", "0")) if BAND else 0
BAND_LIB = os.environ.get("K31_BAND_LIB", "/engine/band/librtxband_gb300.so")
BAND_TIMEOUT_US = float(os.environ.get("K31_BAND_TIMEOUT_US", "60"))      # the finish's spin bound (decode calls)
BAND_EAGER_TIMEOUT_US = float(os.environ.get("K31_BAND_EAGER_TIMEOUT_US", "5000"))
# K31_BAND_BULK=1: prompt chunks of more than K31_BAND_BULK_MIN rows send their band picks in one
# request per MoE layer (band.Bulk; the sidecar parks its service kernel while a prompt is read) instead of decode
# calls of 8 rows; K31_BAND_BULK_MIN stays above the largest captured graph size, so a bulk step never replays one.
# A step that reads a prompt's end (a request with more rows than a verify block) takes it from 17 rows on
BAND_BULK = os.environ.get("K31_BAND_BULK", "0") == "1"
BAND_BULK_MIN = int(os.environ.get("K31_BAND_BULK_MIN", "48"))
_BULK: list = [None]
# K31_BAND_IDLE_S=S (> 0, with K31_BAND_BULK=1; 0 = off): once start-up is over and no step has begun or ended for S
# seconds, a thread parks the sidecar's service kernel with the bulk switch (band.Bulk.park_if), so an idle RTX stops
# spinning. Nothing else changes: every step already calls set_mode first, and a decode step's set_mode(False)
# restarts the kernel and waits for the acknowledgement (~0.2 ms) before its calls go out, as after every prompt
# chunk. The step's start is stamped before set_mode and the park holds set_mode's lock, so a step that begins while
# the park runs waits for it and then restarts the kernel.
BAND_IDLE_S = float(os.environ.get("K31_BAND_IDLE_S", "0") or 0)
_LAST_STEP: list = [time.time()]                            # time.time() at the last step's start or end
BAND_WAIT_S = float(os.environ.get("K31_BAND_WAIT_S", "1200"))            # bind waits this long for the sidecar
BAND_FUSED = os.environ.get("K31_BAND_FUSED", "1") == "1"   # 2 launches per call (rtxband_fused.cu) instead of 6
# K31_BAND_SIDE=1: the band send (plan + MXFP8 rows + mailbox release) on its own side stream forked after the router,
# joined before the finish: unitk, the stager and MegaMoE no longer wait for it (~4 us per layer off the chain). Its own
# stream, not the shared experts' (the send must not queue behind them: the RTX needs its rows early).
BAND_SIDE = os.environ.get("K31_BAND_SIDE", "0") == "1"
_BSIDE: dict = {"stream": None}
# K31_SHARED_SIDE=1: the shared experts (they read only the MoE input) run on a side stream forked at the top of
# KimiMoE.forward and joined just before the routed up-projection adds their output, so they overlap the router,
# unitk, the band send, staging and MegaMoE instead of following them (the 11-17 decode trace has them after MegaMoE
# on the critical path, ~40 us per layer). The same fork / join pattern as the deferral window (captured as a graph
# branch).
# K31_SHARED_SIDE=2: fork after the router GEMV / latent down / top-k instead of at the top of KimiMoE.forward (forked
# at the top, the side gate_up, the router gate and the latent down are launched together and need ~48 us of
# whole-GPU time between them; the chain's router finished last and nothing was left to hide under the stager). Forked
# after the router, the side GEMMs meet only single-CTA kernels and the 24-CTA stager; give them one-wave configs (or
# CUTLASS: fp8c) so they leave SM slots to the chain.
SHARED_SIDE_MODE = int(os.environ.get("K31_SHARED_SIDE", "0") or 0)
SHARED_SIDE = SHARED_SIDE_MODE > 0
# K31_SHARED_EARLY=1: the shared experts fork right after the router GEMV,
# before top-k, so their gate_up can end before MegaMoE takes the SMs (decode-size calls on the deferred-join path)
SHARED_EARLY = os.environ.get("K31_SHARED_EARLY", "0") == "1"
# K31_SHARED_FIRST=1 (round 7, item 1; FC2's bench_shared4: the gate/up ends 19.4 us after h, against 28.4 as served
# and 35.0 after the router, for +2.2 us on the routing chain; that run's gate/up had 6,144 rows, half the served
# 12,288, so the full one ends later: rerun in K2U): the shared experts fork at h, captured ahead of the
# router GEMV, so their gate/up holds its 96 SMs before the router's and the latent down's blocks spread and is done
# before MegaMoE starts. The same kernels on the same rows: the same bits. One station only (a duo call keeps its
# fork); on the deferred-join path (decode-size calls, not under breakable capture), as K31_SHARED_EARLY.
SHARED_FIRST = os.environ.get("K31_SHARED_FIRST", "0") == "1"
# K31_SHARED_LATE=1 (round 8, design 2 / section 4.3 step 4; one station): the shared experts' output joins after the
# routed output's RMSNorm and up-projection instead of before them (the duo's JOIN=late order), so those no longer wait
# for the shared chain, whose down-projection ends ~20 us after MegaMoE and is the last arrival in 61% of calls (E1 e0);
# the add becomes its own small kernel. Bit-equal only where the transform's residual add is the int8 up-projection's
# epilogue add (K31_I8_ACC with the w8i up-projection: bf16(y + bf16(x @ W^T)), what the late add computes): other
# transforms keep the join before them (_late_ok). Pairs with K31_W8_NOMARLIN=shared_experts.down_proj (fp6.py: the
# shared down on the split-K W8A16 kernel, which shares SMs with the norm and the up-projection; that changes bits).
# Both decode paths: one call (moe_shared_side) and the joint batches of several requests (joint_forward, per chunk).
SHARED_LATE = os.environ.get("K31_SHARED_LATE", "0") == "1"
# K31_LATE_MANY=1 (default; 12-17, the C4 item): with the late tier on (K31_LATE), a decode batch of 9-24 rows keeps
# K31_LS_MANY_UP's and K31_LS_MANY_HALF's MoE end (_late_ok's many=True): the tier sends nothing from a batch of more
# than 8 rows, so its transform runs vLLM's own steps there. 0: K31_LATE turns both off in every layer, as windows LTG2
# and LTB0 ran (their C4 cells read -3.3 to -3.45% with almost no jobs; duo.env's note gives that group +3.0% at C4).
LATE_MANY = os.environ.get("K31_LATE_MANY", "1") == "1"
# K31_SHARED_SIDE=3: as 2, and the router's latent down-projection (vLLM runs it on its aux stream and
# joins it before _maybe_overlap_router_and_down_proj returns) is joined only where its output is read: the band send
# (its own branch) and prep / MegaMoE. unitk and the stager read top-k's outputs only, so they no longer wait for it.
_LD = {"ev": None}
_LD_SEEN = {"nojoin": 0, "vllm": 0}
# K31_MEGAMOE_NOPREP=1 (noprep.py, needs K31_SHARED_SIDE=3): decode-size calls feed MegaMoE without vLLM's prep kernel:
# the latent down's epilogue writes the MXFP8 rows, the plan kernel (top-k + unitk) the row ids and weights
NOPREP = os.environ.get("K31_MEGAMOE_NOPREP", "0") == "1"
# K31_JOINT_FRONT=1 (with K31_NOPREP_FRONT=1, for K31_DECODE_JOINT=2): a decode batch of several requests is routed by
# the front's kernel too, one block per request (noprep.front_joint), instead of vLLM's top-k, the owner mask and one
# unitk launch per request.
JOINT_FRONT = os.environ.get("K31_JOINT_FRONT", "0") == "1"
# K31_STAGE_MANY=1 (with K31_JOINT_FRONT=1): the records that a decode batch of several requests stages go out in one
# launch of the stager, not one per request
STAGE_MANY = os.environ.get("K31_STAGE_MANY", "0") == "1"
# K31_DECMOE=1 (docs/decode-moe.md; with K31_MEGAMOE_NOPREP and K31_SF6): the routed experts of a decode call that takes
# NOPREP's path in a kernel of our own instead of MegaMoE
DECMOE = os.environ.get("K31_DECMOE", "0") == "1" and NOPREP
# K31_STAGE_SIDE=1 (round 7, item 2): in the one-round decode path the stager runs on its own stream, forked after the
# plan, while vLLM's prep kernel runs on the main stream; MegaMoE's launch waits for both (vLLM's forward split in two:
# _mm_split). The same kernels on the same inputs give the same bytes; only the order changes. E1's e0 trace (one
# station, fast as served): prep followed the stager, 2.2 us after the plan in calls that stage nothing and 9-48 us
# after it when records land (20% of calls), and took 6.6 us itself (2 us alone) beside the shared gate/up
STAGE_SIDE = os.environ.get("K31_STAGE_SIDE", "0") == "1"
_SSIDE: dict = {"stream": None, "seen": 0}
# K31_COMMIT_SIDE=1 (commitside.py, round 7 item 3): a decode step's postprocess_state (RecoverSSM's KDA state commit,
# the align postprocess) beside the drafter, joined at the start of the next execute_model (or its first reader)
COMMIT_SIDE = os.environ.get("K31_COMMIT_SIDE", "0") == "1"
# K31_MM_COUNT=2: the K31_MM_COUNT counters (distinct MegaMoE rows per call into the layer's stats[4], calls into
# stats[5]) from a small kernel on the finish stream after the band finish (unitk.count), off the chain that leads to
# MegaMoE (K31_MM_COUNT=1 counts inside unitk, which then takes ~15 us instead of ~5 on the main stream).
# K31_MM_COUNT_FILE: the residency log also appends the per-layer counters there (one JSON line per log tick)
MM_COUNT2 = os.environ.get("K31_MM_COUNT", "0") == "2"
_CNT: dict = {"stream": None, "pending": False}


def _nop():
    from . import noprep
    return noprep


def _mm_count2(st, ids, fs, fev, main) -> None:
    """Record the finish branch's event `fev` on the finish stream `fs` (current) and, with K31_MM_COUNT=2, count the
    call's distinct MegaMoE rows (unitk.count) after it on a stream of its own, which nothing waits for until the last
    MoE layer (main joins it there: a CUDA graph capture refuses unjoined work). The count kernel waits for SMs behind
    the shared down projection and delays nothing on the way to the next MegaMoE. `ids` stays referenced in the
    layer's state until its next call (the count may read it after main has let it go)."""
    fev.record(fs)
    if not (MM_COUNT2 and st.stats is not None) or _breakable_capture():
        return                                    # (12-10 FC1: under vLLM's breakable capture a graph segment ends at
                                                  # the next KDA layer's eager part: a count joined later is unjoined
                                                  # there and the capture fails; those graphs go uncounted)
    from . import unitk
    if _CNT["stream"] is None:
        _CNT["stream"] = torch.cuda.Stream(device=main.device)
    cs = _CNT["stream"]
    cs.wait_event(fev)
    with torch.cuda.stream(cs):
        unitk.count(ids, st.stats)
    st.mmc_keep = ids
    _CNT["pending"] = True
    if st.idx == _LAST_MOE[0]:
        main.wait_stream(cs)
        _CNT["pending"] = False


def _mm_count_join() -> None:
    """K31_MM_COUNT=2: the model's forward ends here; main joins the count stream if anything is still on it (12-10
    FC1: a capture whose last MoE layer took no finish-stream path left the counts unjoined and the capture failed)."""
    if _CNT["pending"] and _CNT["stream"] is not None:
        torch.cuda.current_stream().wait_stream(_CNT["stream"])
        _CNT["pending"] = False


def _mm_split_ok(mod, T: int) -> bool:
    """K31_STAGE_SIDE: vLLM's DeepGemmMegaMoEExperts.forward can be run as prep + launch here (the MXFP4 / MXFP8 kernel
    without a fused shared expert, EPLB or a capture hook; a decode-size call, which K31_MEGAMOE_ROWS never slices)."""
    fmt = getattr(mod, "weight_format", None)
    if fmt is None or fmt.uses_nvfp4_api or mod.has_fused_shared_experts or getattr(mod, "capture_fn", None) is not None:
        return False
    ep = getattr(mod, "eplb_state", None)
    if ep is not None and getattr(ep, "logical_to_physical_map", None) is not None:
        return False
    return T <= 16 and T <= int(mod.max_num_tokens)


def _mm_split(mod, hidden_states, topk_weights, topk_ids, stage_ev):
    """DeepGemmMegaMoEExperts.forward (vLLM's, for the formats _mm_split_ok admits) with the main stream's wait for the
    stager's event between the prep kernel and the MegaMoE launch: the same prep call and the same launch arguments."""
    from vllm import envs
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
    from vllm.utils.deep_gemm import _import_deep_gemm
    T = hidden_states.shape[0]
    mod._synchronize_first_launch()
    is_padding = None
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding
        if is_padding is not None:
            is_padding = is_padding[:T]
    dg = _import_deep_gemm()
    fmt = mod.weight_format
    sb = mod.get_symm_buffer()
    quantized = fmt.hidden_quant is not None
    prepare_megamoe_inputs(hidden_states, topk_weights, topk_ids, sb.x[:T], sb.x_sf[:T] if quantized else None,
                           sb.topk_idx[:T], sb.topk_weights[:T], is_padding=is_padding, shared_x_sf=None,
                           shared_block_m=None, hidden_quant=fmt.hidden_quant)
    torch.cuda.current_stream().wait_event(stage_ev)  # the staged records are in their rows
    y = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    getattr(dg, fmt.kernel)(y, mod.l1_weights, mod.l2_weights, sb, fast_math=mod.fast_math, **dict(mod._kernel_kwargs))
    _SSIDE["seen"] += 1
    if _SSIDE["seen"] in (1, 92, 10000):
        _LOG(f"K31_STAGE_SIDE: stager beside prep, {_SSIDE['seen']} calls, capturing "
             f"{torch.cuda.is_current_stream_capturing()}")
    return y


def _breakable_capture() -> bool:
    """vLLM's breakable CUDA graph capture is active: it runs the latent down serially then (a fork and its join must
    stay in one graph segment), and so does K31_SHARED_SIDE=3."""
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        return bool(BreakableCUDAGraphCapture.is_active())
    except Exception:                                    # noqa: BLE001
        return False


def _ld_wait(stream) -> None:
    """`stream` waits for the pending latent down-projection (K31_SHARED_SIDE=3); it stays pending for main."""
    if _LD["ev"] is not None:
        stream.wait_event(_LD["ev"])


def _ld_join() -> None:
    """The current stream joins the pending latent down-projection, if any (before anything reads its output)."""
    if _LD["ev"] is not None:
        torch.cuda.current_stream().wait_event(_LD["ev"])
        _LD["ev"] = None
# K31_BAND_FIN_SIDE=1: the band finish (a one-CTA bounded wait on the RTX's result + the add into the routed sum) and
# the mean substitution run on their own branch forked after MegaMoE, joined at the routed output transform: the shared
# experts after MegaMoE (or their tail) overlap it instead of following it (7.6 us x 92)
BAND_FIN_SIDE = os.environ.get("K31_BAND_FIN_SIDE", "0") == "1"
_FIN: dict = {"stream": None, "ev": None}
# K31_GATE_SIDE=1: the DSA layers' output gate (g_proj, x -> 96 x 128) runs on the side stream forked at the top of
# KimiK3DSAAttention.forward and joined before the indexer's score (the layer's first graph break), so it overlaps the
# attention front; vLLM's MLA wrapper, which calls g_proj after the attention (21.8 us FP8 + 4.9 us quant per DSA layer
# on the critical path in the 11-17 trace), then gets the precomputed gate. Only the unpacked wrapper path (FP8 /
# W8A16 linears); vLLM's own packed BF16 path already overlaps it.
# K31_GATE_SIDE=2: fork g_proj right after q_b (so q_b no longer shares the GPU with it: 28-30 us
# against 11 alone) and join where the MLA wrapper multiplies by the gate, after the indexer and the attention; only in
# decode-size calls outside a breakable (piecewise) capture: the decode graphs are FULL, with no break in between
GATE_SIDE_MODE = int(os.environ.get("K31_GATE_SIDE", "0") or 0)
GATE_SIDE = GATE_SIDE_MODE > 0
_GATE: dict = {"ev": None, "late": False}
# K31_ROUTER_GEMV=1: the MoE gate (BF16 weights [896, 7168], float32 logits) for calls of <= 16 rows by w8a16's
# split-K kernel (linear16) instead of GateLinear's cuteDSL ll_bf16_gemm (7.3 us at 3 rows = 1.8 TB/s, 11-17 trace)
ROUTER_GEMV = os.environ.get("K31_ROUTER_GEMV", "0") == "1"
# K31_ROUTER_LEAN=1 (router16.py, round 7 item 4): calls of 5-16 rows by router16 (ll_bf16's split-K arithmetic in 56
# CTAs without clusters), once load_model's check found its logits equal to GateLinear's own bit for bit
ROUTER_LEAN = os.environ.get("K31_ROUTER_LEAN", "0") == "1"
_GATE_ORIG: list = [None]
# K31_DRAFT_W8=1: the DSpark drafter's own linears matching K31_DRAFT_W8_LAYERS (default its MLPs) get FP8 W8A16 copies
# at load (the BF16 weights stay for any other reader) and run on w8a16's split-K kernel for calls of <= 16 rows. The
# 11-17 trace has the drafter's BF16 GEMMs at ~1.0 ms per step (5.8 TB/s: efficient, but 2 bytes per weight). The
# target's arithmetic is unchanged; only the drafts (acceptance) can move.
DRAFT_W8 = os.environ.get("K31_DRAFT_W8", "0") == "1"
# K31_FUSE_UP=1: KimiRoutedOutputTransform's RMSNorm + up-projection (W8A16) + shared-expert residual add in one launch
# (w8a16.linear_norm_res) for calls of <= 16 rows: drops the rms_norm (4.4 us) and add (1.5 us) kernels per layer
FUSE_UP = os.environ.get("K31_FUSE_UP", "0") == "1"
# K31_I8_ACC=1 (default; 0 = 1.3's two kernels): an int8 up-projection (K31_DENSE_FMT routed_expert_up_proj:w8i) adds
# the shared experts' output in its GEMV's epilogue instead of a separate add kernel (w8i.I8W.addto): the same
# rounding, so the same bits, one kernel fewer per MoE layer and request chunk
I8_ACC = os.environ.get("K31_I8_ACC", "1") == "1"
DRAFT_W8_LAYERS = [p for p in os.environ.get("K31_DRAFT_W8_LAYERS", "mlp.gate_up_proj,mlp.down_proj").split(",") if p]
# K31_DRAFT_W8_HEAD=1: the drafter's base logits (the target's shared BF16 lm_head, 2.35 GB, 405 us per step in the
# 11-17 trace) from an FP8 W8A16 copy of the head (+1.2 GB); the target's own logits keep the BF16 head
DRAFT_W8_HEAD = os.environ.get("K31_DRAFT_W8_HEAD", "0") == "1"
# K31_MARKOV_I8=1 (docs/between-streams.md, item 5): the DSpark drafter's Markov bias (markov_w2, 163,840 x 512 BF16, read
# four times a step) from an int8 copy through the int8 GEMV, as its other weights. Only the drafts (acceptance) can move
MARKOV_I8 = os.environ.get("K31_MARKOV_I8", "0") == "1"
# K31_HEAD_W8=1: the target's logits too from the FP8 copy (415 us BF16 per step; changes the served logits, so the
# KLD harness sees it: its references are rebuilt with the BF16 weight, LM_HEAD, which stays)
HEAD_W8 = os.environ.get("K31_HEAD_W8", "0") == "1"
# K31_DSA_FUSED=1: the DSA layers' small decode kernels (index key insert, index query quant + weight fold + BF16 copy,
# MLA cache insert; q_pe copy + FP8 query quant + head pad; sigmoid gate) in three launches, bit-exact against vLLM's
# path (dsa_fused.py; parts K31_DSA_FUSED_PARTS, rows K31_DSA_FUSED_ROWS, in-engine check K31_DSA_FUSED_CHECK)
DSA_FUSED = os.environ.get("K31_DSA_FUSED", "0") == "1"
# K31_DRAFT_TOPP=1 (drafttopp.py): each request's own top-k / top-p also truncate the DSpark drafter's proposal (the
# drafts and the cached draft logits the verifier reads; exact: the verifier reads the q the drafts came from).
# K31_DRAFT_ARGMAX=1: the drafts of sampled requests are the drafter's argmax (a point-mass q). One of the two.
DRAFT_TOPP = os.environ.get("K31_DRAFT_TOPP", "0") == "1"
# K31_DRAFT_FULL_KV=1: the drafter's sliding-window attention layers are given to vLLM's KV manager as full attention.
# A sliding-window group turns off vLLM's fine-grained (64-token) prefix-cache hits, so every request re-reads its
# whole prompt (the chat template's shared prefix included) and prompts over 40 tokens leave the CUDA graphs for the
# eager prompt path: ~1 s added to every first token with the final DSpark drafter. Attention still applies the
# layer's window; the drafter's KV is kept for the whole context (~2.5 GiB more at 262,144 tokens).
DRAFT_FULL_KV = os.environ.get("K31_DRAFT_FULL_KV", "0") == "1"
DRAFT_ARGMAX = os.environ.get("K31_DRAFT_ARGMAX", "0") == "1"
_DRAFT_HEAD = [False]
_SIDE: dict = {"stream": None}
_BAND: dict = {"gb": None, "stats": None, "eager_call": None, "eager_args": None}
ATTN_RES_BLOCK = 12
RING = int(os.environ.get("K31_RING", "0"))
assert 0 <= RING <= SLOTS
SHARED = STAGE_ROWS + (DEFER_ROWS if DEFER else 0)
assert SHARED % 128 == 0, "shared rows must fill whole 2 MiB granules"
WINDOW = WINDOW_TEST or DEFER
_DEF = {"pending": None, "late": None, "stager": None, "count": None}
_MOE: dict = {}             # layer idx -> vLLM KimiMoE module (completion of late shares)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_flags._log[0] = _LOG
_orig: dict = {}
LAYERS: dict = {}           # layer idx -> LayerState
_rowmap_cache: dict = {}
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
# the depth-2 code map as values (a staged record): magnitude codes 0-3 -> 0.75, 4-7 -> 3.0, in units of the block scale
FP4_TRICK = torch.tensor([.75] * 4 + [3.0] * 4 + [-.75] * 4 + [-3.0] * 4, dtype=torch.float32)


class LayerState:
    def __init__(self, idx: int, hbm: list, bank: list):
        self.idx = idx
        self.hbm = [int(e) for e in hbm]
        self.bank = [int(e) for e in bank] if MODE == "staged" else []
        both = self.hbm + self.bank
        if len(set(self.hbm)) != len(self.hbm) or len(set(self.bank)) != len(self.bank) or \
                not all(0 <= e < E for e in both) or (PROMOTE <= 0 and len(set(both)) != len(both)):
            raise RuntimeError(f"K31 rowmap layer {idx}: resident and bank experts must be distinct ids in 0..{E - 1}"
                               f" (they may overlap only with promotion on)")
        self.S = len(self.hbm)
        self.slots = SHARED if MODE == "staged" else 0          # shared staging rows come first
        self.slot_base = SLOTS * (idx % GROUPS) if MODE == "staged" else 0
        self.row = [-1] * E
        for r, e in enumerate(self.hbm):
            self.row[e] = self.slots + r
        self.bank_idx = [-1] * E
        for j, e in enumerate(self.bank):
            self.bank_idx[e] = j
        self.row_map = self.bank_map = None      # device int32 [E]: resident row / bank index, or -1
        self.mod = self.stager = self.bank_t = self.bank_buf = None
        self.bank_ptr = 0
        self.arange = None
        self.score = self.stats = None               # residency inputs (residency.py), written by unitk
        self.stagers = None                          # eager rounds: one stager per slot group
        self.layout = None
        self.defer_ok = False
        self.defer_slots = DEFER_SLOTS
        self.cut_mean = None
        self.up_eps = None                 # K31_TAIL1: the routed output transform's RMSNorm eps (first call)
        self.strong, self.defer_from, self.defer_to = STRONG, DEFER_FROM, DEFER_TO
        self.resmax = RES_MAXRANK
        self.stage_cap = STAGE_CAP                   # K31_STAGE_CAP / the policy's stage_cap: records per decode call
        self.band = []                               # experts with a record in the RTX band (static start)
        self.band_map = self.band_call = self.band_args = self.band_stats = None
        self.ring_ok = False
        self.ring_base = -1
        self.ring_owner = self.ring_stager = None


def _own_experts(layers) -> dict:
    """K31_BANK_OWN: {layer: this station's experts} from the lockstep's owner table (lockstep.py builds the same one)."""
    if not _LSK.on() or PROMOTE <= 0:
        raise RuntimeError("K31_BANK_OWN=1 needs the lockstep (K31_LS) and K31_PROMOTE > 0")
    own = _LSK.build_owners([int(k) for k in layers])
    me = own.owned(_LSK.parse_rank(_LSK.ROLE, own.n_ranks))
    return {L: [int(e) for e in me[j].nonzero()[0]] for j, L in enumerate(own.layers)}


def _rowmap() -> dict:
    if not _rowmap_cache:
        if ROWMAP:
            raw = json.load(open(ROWMAP))
            layers = raw.get("layers", raw)
            _rowmap_cache.update({int(k): {"hbm": v["hbm"], "bank": v.get("bank", [])} for k, v in layers.items()})
            src = ROWMAP
        elif RANK:
            raw = json.load(open(RANK))
            # with promotion on, the bank holds the first BANK by usage including the resident ones (an evicted
            # expert stays stageable); otherwise the next BANK after the resident ones
            # K31_BANK_EXCL=1: the bank never holds an expert that has an HBM row (the next BANK after the resident
            # ones even with promotion on; promotions swap: the promoted expert's slot takes the evicted one's record)
            b0 = HBM if (BANK_EXCL or PROMOTE <= 0) else 0
            if BAND_N and b0 != HBM:
                raise RuntimeError("K31: the RTX band needs an exclusive bank (K31_BANK_EXCL=1)")
            b0 += BAND_N
            mine = _own_experts(raw["layers"]) if BANK_OWN else None
            for k, v in raw["layers"].items():
                h = _hbm_of(int(k))                       # K31_HBM_MAP: this layer's resident rows
                nb = _layer_count(BAND_MAP_PATH, int(k), BAND_N) if BAND_N else 0   # K31_BAND_MAP
                g = _layer_count(BANK_MAP_PATH, int(k), BANK)                       # K31_BANK_MAP
                c0 = (h if (BANK_EXCL or PROMOTE <= 0) else 0) + nb
                if BANK_EXCL:
                    if mine is None and h + nb + g > len(v):
                        raise RuntimeError(f"K31: layer {k}: {h} rows + {nb} band + {g} bank records exceed its {len(v)} "
                                           f"ranked experts (K31_HBM_MAP / K31_BAND_MAP / K31_BANK_MAP)")
                    if mine is not None and h + nb > len(v):
                        raise RuntimeError(f"K31: layer {k}: {h} rows + {nb} band records exceed its {len(v)} "
                                           f"ranked experts (K31_HBM_MAP / K31_BAND_MAP)")
                _rowmap_cache[int(k)] = {"hbm": sorted(int(e) for e in v[:h]),
                                         "band": [int(e) for e in v[h:h + nb]],
                                         "bank": sorted(int(e) for e in v[c0:c0 + g]) if mine is None else mine[int(k)]}
            src = f"{RANK} (first {HBM if not HBM_MAP_PATH else HBM_MAP_PATH} by usage resident" + \
                (f", next {BAND_N if not BAND_MAP_PATH else BAND_MAP_PATH} in the RTX band" if BAND_N else "") \
                + (")" if MODE != "staged" else f", next {BANK if not BANK_MAP_PATH else BANK_MAP_PATH} in the bank)"
                   if mine is None else f", all {sum(map(len, mine.values()))} of this station's own in the bank)")
        else:
            raise RuntimeError("K31: set K31_ROWMAP or K31_RANK")
        _LOG(f"rowmap {src}: {len(_rowmap_cache)} layers")
    return _rowmap_cache


# --------------------------------------------------------------------------------------- DeepGemmMegaMoEExperts
def _init(self, vllm_config, *, num_experts, num_local_experts, experts_start_idx, **kw):
    m = PREFIX.search(kw.get("prefix", ""))
    idx = int(m.group(1)) if m else -1
    if m is None or num_experts != E or idx not in _rowmap():
        _orig["init"](self, vllm_config, num_experts=num_experts, num_local_experts=num_local_experts,
                      experts_start_idx=experts_start_idx, **kw)
        self._k31 = None
        return
    if kw.get("top_k") != TOPK or kw.get("hidden_size") != LATENT or kw.get("intermediate_size") != INTER:
        raise RuntimeError(f"K31: layer {idx} is not Kimi K3.1 Pro's latent MoE (top_k {kw.get('top_k')}, hidden "
                           f"{kw.get('hidden_size')}, intermediate {kw.get('intermediate_size')})")
    st = LayerState(idx, _rowmap()[idx]["hbm"], _rowmap()[idx]["bank"])
    st.band = list(_rowmap()[idx].get("band", []))
    # staged: a 1-row stand-in now; _bind replaces the four kernel tensors by shared-slot virtual ranges (vmm.py)
    rows = 1 if MODE == "staged" else st.S
    kw["num_logical_experts"] = E
    from . import rowslice                       # K31_MEGAMOE_ROWS: the symmetric buffer sized for that many rows
    kw = rowslice.megamoe_kw(vllm_config, kw)
    _orig["init"](self, vllm_config, num_experts=rows, num_local_experts=rows, experts_start_idx=0, **kw)
    self._k31 = st
    st.mod = self
    LAYERS[idx] = st
    if len(LAYERS) == 1:
        _LOG(f"layer {idx} ({kw.get('prefix')}): mode {MODE}, {st.S} resident rows"
             + (f" after {st.slots} shared staging rows ({SLOTS} per call), {len(st.bank)} experts in the bank, "
                f"strong ranks < {STRONG}"
                if MODE == "staged" else "") + f", the rest cut")


def _score_picks(st, topk_ids, topk_weights, T: int, picks, valid, psrc=None) -> None:
    """An eager call's picks into the layer's residency scores. Integer scores (K31_SCORE_INT; K31_RES_PLAN allocates
    them so at load, residency.py) take unitk's integer decay and q^2 whether or not the plan runs: a station alone
    (HOME: resmode.set_mode sets residency.PLAN = False) keeps them int64, where a float decay raises (window LC3: both
    engines stopped at their first eager call after leaving the lockstep). Float scores decay by LAM ** T and take w^2."""
    if st.score.is_floating_point():
        st.score.mul_(LAM ** T)
        st.score.index_add_(0, picks.reshape(-1), torch.where(valid, topk_weights.float() ** 2, 0.0).reshape(-1))
    else:
        from . import unitk as _uk
        _uk.score_add_int(st.score, psrc if psrc is not None else topk_ids, topk_weights, T)


def _plan(st: LayerState, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
    """-> (row ids for the call [T, K], stage [SLOTS] bank indices or -1, staged-pick mask, slot of each pick, order)
    Fixed shapes only. Candidates: misses of rank < STRONG with a bank record; at most SLOTS distinct experts."""
    T, K = topk_ids.shape
    dev = topk_ids.device
    valid = topk_ids >= 0
    ids = topk_ids.long().clamp_min(0)
    native = st.row_map[ids]
    bank = st.bank_map[ids]
    w = topk_weights.float()
    order = w.argsort(dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, st.arange[:K].expand(T, K))
    cand = valid & (native < 0) & (bank >= 0) & (rank < st.strong)
    score = torch.zeros(E, dtype=torch.float32, device=dev)
    score.scatter_reduce_(0, ids.reshape(-1), torch.where(cand, w + 1.0, 0.0).reshape(-1), "amax")
    return native, bank, cand, score, valid


def _defer_plan(st, topk_ids, topk_weights):
    """This call's deferred picks: rank in [DEFER_FROM, DEFER_TO), no resident row, a bank record; the DEFER_SLOTS
    strongest distinct experts by summed weight^2. Returns (stage list int32 [16], pseudo-row ids int32 [T, K],
    pseudo-row weights [T, K], number deferred)."""
    T, K = topk_ids.shape
    if T <= 8 and FUSED_DEFER:                         # one Triton launch (defer.py), same result as below
        from . import defer
        stage, pids, pw = defer.plan(topk_ids, topk_weights, st.row_map, st.bank_map, st.defer_from, st.defer_to,
                                     st.defer_slots, DEFER_BASE, _DEF["count"])
        return stage, pids, pw, None
    valid = topk_ids >= 0
    e = topk_ids.long().clamp_min(0)
    native = st.row_map[e]
    bank = st.bank_map[e]
    wf = topk_weights.float()
    order = wf.argsort(dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, st.arange[:K].expand(T, K))
    cand = valid & (native < 0) & (bank >= 0) & (rank >= st.defer_from) & (rank < st.defer_to)
    energy = torch.zeros(E, dtype=torch.float32, device=topk_ids.device)
    energy.index_add_(0, e.reshape(-1), torch.where(cand, wf * wf, 0.0).reshape(-1))
    v, top = energy.topk(SLOTS)
    ok = (v > 0) & (st.arange[:SLOTS] < st.defer_slots)
    slot_of = torch.full((E,), -1, dtype=torch.long, device=topk_ids.device)
    slot_of.scatter_(0, top, torch.where(ok, st.arange[:SLOTS], -1))
    ds = slot_of[e]
    deferred = cand & (ds >= 0)
    stage = torch.where(ok, st.bank_map[top], -1).to(torch.int32)
    pids = torch.where(deferred, DEFER_BASE + ds, -1).to(torch.int32)
    pw = torch.where(deferred, topk_weights, torch.zeros_like(topk_weights))
    return stage, pids, pw, deferred.sum()


class _Padding2:
    """MegaMoE skips rows the forward context marks as padding (VLLM_MOE_SKIP_PADDING): with 2T rows (T real, then T
    pseudo rows carrying the previous layer's deferred picks) the mask is repeated for the pseudo rows."""

    def __init__(self, T):
        self.T, self.ctx, self.p = T, None, None

    def __enter__(self):
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if is_forward_context_available():
            ctx = get_forward_context()
            p = getattr(ctx, "is_padding", None)
            if p is not None:
                self.ctx, self.p = ctx, p
                q = p[:self.T]
                ctx.is_padding = torch.cat([q, q])
        return self

    def __exit__(self, *a):
        if self.ctx is not None:
            self.ctx.is_padding = self.p


def _forward_defer(self, st, hidden_states, topk_weights, topk_ids, ids, shared_experts, main, band_on=False):
    T = topk_ids.shape[0]
    pend = _DEF["pending"]
    _DEF["pending"] = None
    if DEFER_LAND == "layer" and pend is not None and pend["idx"] == st.idx - 1 and pend["T"] == T:
        hs2 = torch.cat([hidden_states, pend["x"]])
        w2 = torch.cat([topk_weights, pend["w"]])
        ids2 = torch.cat([ids.to(topk_ids.dtype), pend["ids"].to(topk_ids.dtype)])
        with _Padding2(T):
            out2 = _orig["forward"](self, hs2, w2, ids2, shared_experts)
        out = out2[:T]
        _DEF["late"] = (pend["idx"], pend["u"], out2[T:])
    else:
        out = _orig["forward"](self, hidden_states, topk_weights, ids.to(topk_ids.dtype), shared_experts)
    if band_on:                           # on time: part of u_now, before any late completion is taken from it
        _band_finish(st, out)
    bmap = st.band_map if band_on else None
    if st.ring_ok and T <= 8 and st.score is not None:     # (the bind-time self-check runs before residency exists)
        from . import defer
        late = st.defer_ok
        src, ring, pids, pw = defer.plan_ring(topk_ids, topk_weights, st.row_map, st.bank_map, st.ring_owner, st.score,
                                              st.defer_from, st.defer_to, st.defer_slots, DEFER_BASE, st.ring_base,
                                              RING, late,
                                              _DEF["count"])
        if st.cut_mean is not None:       # before u_now is saved: the completion adds the late share on what was used
            defer.cut_mean(out, ids, topk_ids, topk_weights, st.cut_mean, pids, band=bmap)
        if _WIN["side"] is None:
            _WIN["side"] = torch.cuda.Stream(device=main.device)
        side = _WIN["side"]
        side.wait_stream(main)
        with torch.cuda.stream(side):                     # the window: the lane's records into ring rows (+ late rows)
            st.ring_stager(st.bank_ptr, src, ring, late)
            ev = torch.cuda.Event()
            ev.record(side)
        _WIN["ev"] = ev
        # src / ring are read by the side stream: keep them referenced until the next layer has joined the window
        _DEF["keep"] = (src, ring)
        if late:
            _DEF["pending"] = {"idx": st.idx, "T": T, "x": hidden_states.clone(), "w": pw, "ids": pids,
                               "u": out.clone(), "stage": src}
    elif st.defer_ok:
        stage, pids, pw, n = _defer_plan(st, topk_ids, topk_weights)
        if st.cut_mean is not None:       # before u_now is saved: the completion adds the late share on what was used
            from . import defer as _dm
            _dm.cut_mean(out, ids, topk_ids, topk_weights, st.cut_mean, pids, band=bmap)
        if n is not None and _DEF["count"] is not None:
            _DEF["count"].add_(n)
        if _WIN["side"] is None:
            _WIN["side"] = torch.cuda.Stream(device=main.device)
        side = _WIN["side"]
        side.wait_stream(main)
        with torch.cuda.stream(side):                     # the window: stage the deferred records
            _DEF["stager"](st.bank_ptr, stage)
            ev = torch.cuda.Event()
            ev.record(side)
        _WIN["ev"] = ev                                   # joined before the next attention's graph break
        # the stage list is read by the side stream: it must stay referenced (not returned to the main stream's
        # allocator pool) until the next layer has joined the window
        _DEF["pending"] = {"idx": st.idx, "T": T, "x": hidden_states.clone(), "w": pw, "ids": pids,
                           "u": out.clone(), "stage": stage}
    elif st.cut_mean is not None:         # a layer that does not defer: every cut pick takes its mean
        from . import defer as _dm
        _dm.cut_mean(out, ids, topk_ids, topk_weights, st.cut_mean, band=bmap)
    return out


def _forward(self, hidden_states, topk_weights, topk_ids, shared_experts=None):
    st = getattr(self, "_k31", None)
    if st is None:
        _ld_join()
        return _orig["forward"](self, hidden_states, topk_weights, topk_ids, shared_experts)
    if st.row_map is None:
        raise RuntimeError(f"K31 layer {st.idx}: experts not bound (load_model hook did not run)")
    if _RES and st.idx == _FIRST_MOE[0]:                 # K31_RES_STREAM: an eager path with no graph replay since the
        _RES[0].join_eager()                             # tick waits for its GPU work here (no-op while capturing)
    if _VS.OWNER_KEEP:                                   # K31_V_OWNER_KEEP (E1, timing only): the peer's picks dropped
        topk_weights, topk_ids = _VS.owner_mask(st.idx, topk_weights, topk_ids)
    psrc = None
    ls = _ls()
    fr = NOPREP and _nop().front_call(st.idx, topk_ids.shape[0])   # K31_NOPREP_FRONT: the plan is made, ids masked
    if ls is not None and not fr:                        # K31_LS: the peer computes the picks of its experts
        if _RESP.PLAN:                                   # K31_RES_PLAN: the unmasked ids score both universes
            from . import unitk as _uk
            psrc = topk_ids
            topk_ids = _uk.mask_out(topk_ids, ls.mine[ls.j[st.idx]])
        else:
            topk_ids = ls.mask(st.idx, topk_ids)
    T0, _K0 = topk_ids.shape
    sub = _SPLIT["sub"]                                  # K31_DECODE_SPLIT: one verify block of a larger decode batch
    if not (MODE != "hbm" and T0 <= ONE_ROWS and (torch.cuda.is_current_stream_capturing() or sub
                                                  or T0 * st.strong <= SLOTS)):
        _ld_join()                                       # every path but the one-round one reads hidden_states first
    if MODE == "hbm":
        rows = st.row_map[topk_ids.clamp_min(0).long()]
        ids = torch.where(topk_ids >= 0, rows, -1).to(topk_ids.dtype)
        return _orig["forward"](self, hidden_states, topk_weights, ids, shared_experts)
    T, K = topk_ids.shape
    capturing = torch.cuda.is_current_stream_capturing()
    if T <= ONE_ROWS and (capturing or sub or T * st.strong <= SLOTS):   # one round: the fused planner (unitk.py)
        from . import unitk
        main = torch.cuda.current_stream()
        hqc = _hq_take(st.idx, T) if HQ else None        # K31_HQ: routed beside its merged kernel
        if WINDOW_TEST and _WIN["ev"] is not None:       # join the previous layer's window before this MegaMoE call
            main.wait_event(_WIN["ev"])
            _WIN["ev"] = None
        band_on = st.band_map is not None and T <= 8 and getattr(st, "band_ok", True)
        band_ev = hint_ev = fsaid = smean = None
        if band_on and BAND_SIDE:                        # the send beside unitk / staging / MegaMoE
            if _BSIDE["stream"] is None:
                _BSIDE["stream"] = _small_stream(main.device)
            bs = _BSIDE["stream"]
            fz = _BAND.get("fused")
            fsaid = _nop().said(st.idx, T) if SEND_AUX and NOPREP and (hqc is not None or _LD["ev"] is not None and
                _LD.get("stream") is not None) and fz is not None and fz.has_front else None
            send_aux = fsaid is not None
            if hqc is not None:                          # behind the front and the stager, on their stream (below); the
                bs = hqc["stream"]                       # latent rows by the merged kernel's word
                if fsaid is not None:                    # (K31_LS_STAMPS: the send stamps its points in the call's row)
                    srow = _LS[0].stamp_row(st.idx) if _LS[0] is not None else None
                    fsaid = (*fsaid, hqc["word"], *(srow if srow is not None else (None, 0)))
            elif send_aux:
                bs = _LD["stream"]
            else:
                bs.wait_stream(main)
            if send_aux and FRONT_EARLY:                 # K31_FRONT_EARLY: the plan from the early word (when the front
                fsaid = _send_wait(fsaid, _nop().said_early(st.idx, T))   # made one), the rows behind the front's
            if send_aux and ROWS_EARLY:                  # K31_BAND_ROWS_EARLY: the rows into their slot as they are made
                fsaid = _send_rows(fsaid)
            if BAND_HINT and fz is not None and fz.has_hint:   # the plan + hint before the latent down's wait
                hs = bs
                fhint = FRONT_HINT and NOPREP and _nop().hinted(st.idx, T)   # the front kernel made them
                if HINT_ASIDE and not fhint:
                    if _BSIDE.get("hint") is None:
                        _BSIDE["hint"] = _small_stream(main.device)
                    hs = _BSIDE["hint"]
                    hs.wait_stream(main)
                hint_ev = torch.cuda.Event() if hqc is None or not fhint else hqc["ev"]
                if fhint:
                    if hqc is None:
                        hint_ev.record(main)
                else:
                    with torch.cuda.stream(hs):
                        fz.hint(topk_ids.int().contiguous(), topk_weights.float().contiguous(), st.row_map, st.band_map,
                                st.band_stats, st.idx, cap=getattr(st, "band_cap", None),
                                served=getattr(st, "band_served", None))
                        hint_ev.record(hs)
            if not send_aux:
                _ld_wait(bs)                             # the send quantizes the latent rows (K31_SHARED_SIDE=3)

            def bsend():
                with torch.cuda.stream(bs):
                    _band_send(st, hidden_states, topk_ids, topk_weights, hinted=hint_ev is not None, front=fsaid, mean=smean)
                    if HINT_ASIDE and hint_ev is not None and hqc is None:
                        bs.wait_event(hint_ev)           # (the send's event covers the hint: the call joins both)
                    ev = torch.cuda.Event()
                    ev.record(bs)
                return ev
            if hqc is None:
                band_ev = bsend()
        elif band_on:                                    # the RTX starts on the band's picks now
            _ld_join()
            _band_send(st, hidden_states, topk_ids, topk_weights)
        nop = _nop().take(st, T) if NOPREP else None     # K31_MEGAMOE_NOPREP: this call began at its router
        pre = None
        if PRESTAGE:                                     # K31_PRESTAGE: this layer's records staged ahead (side stream)
            from . import prestage
            pre = prestage.take(st, T)
        # K31_DUO_WING: this call's requests went to B (the fork saw this path coming); the fold finishes it. Its B
        # experts are B's alone: the plan stages the call's other missing experts from the bank as usual, but never
        # those (the wing's bank map has no entry for them; their picks take neither a row nor the mean here)
        wing = _DUO.get().take(st.idx, T) if _DUO.WING and _DUO.get() is not None else None
        cnt = None                                       # (not with the front kernel: it counts nothing)
        ls = _ls()
        if not fr and ls is not None and getattr(ls, "counts", None) is not None and T <= _LSK.T_MAX:
            jj, cc = ls.j[st.idx], (_SPLIT["call"] if sub else 0)
            if cc < _LSK.CALLS:                          # (row: the slot the call's stamps use; +1 on the forward's
                sl = jj * _LSK.CALLS + cc                    # first call: the exchange advances the counter after it)
                cnt = (ls.counts[sl], ls.seq, _LSK.STAMP_MASK,
                       1 if (jj == 0 and cc == 0 and not ls.begun) else 0, jj + 1,
                       _CNT["step"][sl:sl + 1])
        if nop is not None and not _nop().UNITK and (nop["plan"] is not None or not _nop().FRONT):
            # the plan kernel's rows (it wrote MegaMoE's routing inputs); K31_NOPREP_FRONT: a call the front kernel
            # did not take goes through unitk below, which then writes the index half
            ids, stage = _nop().plan(st, nop, topk_ids, topk_weights, LAM)
        else:
            # (K31_NOPREP_UNITK: this launch also writes MegaMoE's index half for a begun call)
            ids, stage = unitk.plan(topk_ids, topk_weights, st.row_map,
                                    st.bank_map_wing if wing is not None else st.bank_map, st.strong, st.slot_base,
                                    score=st.score, lam=LAM, stats=st.stats, pend=getattr(st, "pend", None),
                                    resmax=st.resmax, pre=pre["pre"] if pre is not None else None,
                                    fill=pre is not None,   # with pre: `stage` = the misses (the late list)
                                    rowcap=_RCAP[0], cap=st.stage_cap if pre is None else None,
                                    row0=_SPLIT["row0"] if sub else 0, rowprior=_RPRI[0], rowres=_RRES[0],
                                    psrc=psrc if getattr(st, "pend", None) is not None else None, cnt=cnt,
                                    mm=_nop().mm(nop) if nop is not None else None)
            if nop is not None:
                _nop().index_done(nop)
        if _LT[0] is not None:                           # K31_LATE: this call's late job, on the late stream
            # (K31_HQ: the routing front ran beside the merged kernel on its aux stream, which main does not wait for by
            # an event: the post waits for the front's own, F1)
            _LT[0].post(st, hidden_states, topk_ids, topk_weights, ids, main, _LD["ev"], _breakable_capture(),
                        call=_SPLIT["call"] if sub else 0, sub=bool(sub),
                        front_ev=hqc["ev"] if hqc is not None else None)
        tail = TAIL1 and BAND_FIN_SIDE and band_on and not DEFER and _BAND.get("fused") is not None and T <= 8 \
            and getattr(st, "msum", None) is not None
        if wing is not None and not tail:
            raise RuntimeError(f"K31_DUO_WING: layer {st.idx}'s call of {T} rows sent its picks to B but has no tail "
                               f"path to fold them")
        if tail:                                         # the mean sum beside the stager and MegaMoE
            if _FIN["stream"] is None:
                _FIN["stream"] = _small_stream(main.device)
            fs = _FIN["stream"]

            def mean_pre(sv=_served(st, band_on)):
                if hqc is not None:
                    fs.wait_event(hqc["ev"])             # K31_HQ: the front's
                else:
                    fs.wait_stream(main)                 # unitk's row ids
                with torch.cuda.stream(fs):
                    if sv is not None and (hint_ev or band_ev) is not None:
                        fs.wait_event(hint_ev or band_ev)   # the served flags (the hint's, else the send's)
                    from . import defer as _dm
                    # K31_DUO_WING: B computes the picks of its map's experts: no mean substitute for them here
                    pids = None
                    if wing is not None:
                        fs.wait_event(wing["ev"])        # request 2's kernel chose the picks (its pick list)
                        pids = _DUO.get().picks(wing)
                    _dm.cut_mean_pre(st.msum[:T], ids, topk_ids, topk_weights, st.cut_mean, pids=pids,
                                     band=st.band_map if sv is None else None, served=sv,
                                     cnt=(cnt[0], cnt[5], cnt[2], 0) if cnt is not None else None)
            fmean = _fin_mean(st, T, ids, topk_ids, topk_weights, band_on, wing, cnt) if st.cut_mean is not None else None
            # K31_FIN_WORD: the send of a call whose finish goes ahead behind MegaMoE alone; it makes the mean sum too. (Not
            # in the last MoE layer: its finish waits for the send, which joins the fork's stream: a graph ends joined.)
            fword = FIN_WORD and hqc is not None and (hqc["late"] is not None or hqc["down"]) and fsaid is not None and fmean is None and \
                st.idx != _LAST_MOE[0] and getattr(_BAND["fused"], "has_send_word", False) and _BAND["fused"].fin_rows and \
                _UPA["ev"] is not None
            if fword and st.cut_mean is not None:
                smean = _send_mean(st, T, ids, topk_ids, topk_weights, band_on)
                fword = smean is not None
            if st.cut_mean is not None and fmean is None and smean is None:
                mean_pre()
            if st.cut_mean is None and wing is not None:
                raise RuntimeError("K31_DUO_WING: a wing call without the mean table (its fold has no fallback)")
        # K31_STAGE_SIDE: the stager on its own stream (after the plan), prep on main beside it, MegaMoE after both
        sside = STAGE_SIDE and nop is None and pre is None and wing is None and not DEFER and shared_experts is None \
            and _mm_split_ok(self, T)
        stage_ev = None
        if sside:
            if _SSIDE["stream"] is None:
                _SSIDE["stream"] = torch.cuda.Stream(device=main.device)
            ss = _SSIDE["stream"]
            ss.wait_stream(main)                         # the plan's stage list (and the previous call's MegaMoE)
            with torch.cuda.stream(ss):
                st.stager(st.bank_ptr, stage)
                stage_ev = torch.cuda.Event()
                stage_ev.record(ss)
        elif hqc is not None and hqc["done"] is not None:    # K31_HQ_CHAIN: behind the front's word
            go = hqc["go"]
            if go is None:
                st.stager(st.bank_ptr, stage, wait=hqc["done"])
            else:                                        # K31_MM_GO: its last block sets a word of its own
                st.stager(st.bank_ptr, stage, wait=(*hqc["done"], *go["said"]), sms=GO_SMS)
            if band_on and BAND_SIDE:                    # (the send: the front's programmatic dependent)
                if fsaid is None:
                    hqc["stream"].wait_stream(main)
                band_ev = bsend()
        elif hqc is not None:                            # beside the merged kernel, behind the front
            with torch.cuda.stream(hqc["stream"]):
                st.stager(st.bank_ptr, stage)
                sev = torch.cuda.Event()
                sev.record(hqc["stream"])
            if band_on and BAND_SIDE:                    # the send: the stager's programmatic dependent (its launch waits
                if fsaid is None:                        # for the front alone), not MegaMoE's predecessor
                    hqc["stream"].wait_stream(main)
                band_ev = bsend()
            main.wait_event(sev)
        else:
            st.stager(st.bank_ptr, stage)
        if pre is not None:
            main.wait_event(pre["copy"])                 # the records staged ahead are in their rows
        if PRESTAGE and st.idx == _LAST_MOE[0]:
            prestage.join_stale()                        # nothing of this forward is left on the side stream
        _ld_join()                                       # prep and MegaMoE read the latent rows
        if DEFER:
            if band_ev is not None:                      # the deferral path finishes the band itself: join first
                main.wait_event(band_ev)
            return _forward_defer(self, st, hidden_states, topk_weights, topk_ids, ids, shared_experts, main, band_on)
        hf = getattr(_ls(), "half", None)
        if hf is not None:                               # K31_SHARED_I8_WAIT: behind the shared half's gate/up
            _LS[0].half = None
            if getattr(hf, "gu_ev", None) is not None:
                main.wait_event(hf.gu_ev)
                hf.gu_ev = None
        go = hqc["go"] if hqc is not None else None      # (K31_MM_GO: its own control block)
        out = _nop().decmoe(self, nop, hidden_states, SHARED, shared_experts, None if go is None else go.get("args")) \
            if DECMOE and nop is not None and (go is None or "args" in go) else None      # K31_DECMOE: our own kernel
        if out is None:
            out = _nop().megamoe(self, nop, hidden_states, shared_experts, ctl=None if go is None else go["ctl"]) \
                if nop is not None else None             # without prep
        if go is not None and out is None:
            raise RuntimeError("K31_MM_GO: a call whose stager does not wait for the merged kernel went to vLLM's launch")
        s_late = hqc is not None and hqc["late"] is not None   # K31_HQ_LATE: the shared half's down behind MegaMoE
        if out is None and stage_ev is not None:         # prep on main beside the stager, then MegaMoE after both
            out = _mm_split(self, hidden_states, topk_weights, ids.to(topk_ids.dtype), stage_ev)
        if out is None:
            out = _orig["forward"](self, hidden_states, topk_weights, ids.to(topk_ids.dtype), shared_experts)
        if _LT[0] is not None and getattr(_LT[0], "post_pend", None) is not None:
            _LT[0].post_launch(main)                     # K31_LATE_ANY with K31_LATE_POST=moe: the post behind MegaMoE
        if wing is not None and not (out.dim() == 2 and out.is_contiguous()):
            raise RuntimeError(f"K31_DUO_WING: layer {st.idx}'s MegaMoE output cannot take the fold")
        if tail and out.dim() == 2 and out.is_contiguous():
            fs = _FIN["stream"]
            # K31_LS_LEAN: this call's partial leaves from its finish (the counter advances here, on the forward's
            # stream, for the forward's first call; the finish's stream waits for the call's early checksum)
            ls = _ls()
            lean = ls.lean_send(st.idx, _SPLIT["call"], _SPLIT["row0"], T) \
                if (ls is not None and _LSK.LEAN and wing is None and getattr(_BAND.get("fused"), "has_ls", False)) \
                else None
            if lean is not None and _UPA["ev"] is not None:   # K31_LS_UP_AHEAD: the finish on the forward's stream
                # K31_FIN_WORD: no wait, MegaMoE is the finish's one predecessor. The send (and the mean sum it made) comes
                # by its word; the merged kernel, which made the checksums of h, is ahead of MegaMoE on this stream
                if not fword:
                    if st.cut_mean is not None and fmean is None:
                        main.wait_stream(fs)             # the cut-mean
                    if band_ev is not None:
                        main.wait_event(band_ev)
                    if lean[1] is not None:
                        main.wait_event(lean[1])         # the trailer carries the call's checksums of h
                    if not s_late:
                        main.wait_event(_UPA["ev"])      # the shared rows: k_up_rows reads them, and waits for nothing
                _band_finish(st, out, msum=st.msum[:T] if st.cut_mean is not None and fmean is None else None,
                             ls=lean[0], ahead=True, mean=fmean, send_word=fword)
                if s_late:                               # K31_HQ_LATE: finish, down, up-projection on one stream, each the
                    hqc["late"](main)                    # next one's programmatic predecessor, which lets it launch once all
                    hqc["late"] = None                   # its own blocks run: the up-projection takes every SM and waits
                                                         # there for the other two
                _UPA["ran"] = True
                _FIN["ev"] = None                        # (nothing to join)
                _FIN["keep"] = (ids, topk_ids, topk_weights)
                _FIN["rstd"] = None
                return out
            if s_late:                                   # (nor does its up-projection wait for the down's word)
                hqc["side"].wait_stream(main)
                hqc["late"](hqc["side"])
                hqc["late"] = None
            if fmean is not None:                        # (the call did not go ahead after all)
                mean_pre()
            fs.wait_stream(main)                         # after MegaMoE
            if st.up_eps is None:
                moe = _MOE.get(st.idx)
                rot = getattr(moe, "routed_output_transform", None) if moe is not None else None
                st.up_eps = float(getattr(getattr(rot, "norm", None), "variance_epsilon", 1e-6))
            with torch.cuda.stream(fs):
                if band_ev is not None:
                    fs.wait_event(band_ev)
                if wing is not None:                     # K31_DUO_WING: B's rows into msum, waiting exactly
                    _DUO.get().fold(wing, st.msum[:T], st.cut_mean, topk_weights)
                if lean is not None and lean[1] is not None:
                    fs.wait_event(lean[1])               # the trailer carries the call's checksums of h
                # (K31_BAND_FIN_ROWS: a lean call's partial is not what the up-projection reads, so nothing reads its
                # RMS statistic: the finish by rows leaves it out of the path to the ring)
                nostat = lean is not None and getattr(_BAND.get("fused"), "fin_rows", False)
                _band_finish(st, out, msum=st.msum[:T] if st.cut_mean is not None else None, rstd=None if nostat else
                             (st.rstd[_JT["r0"]:] if _JT["on"] else st.rstd),      # (joint: the row in its dense chunk)
                             eps=st.up_eps, ls=lean[0] if lean is not None else None)
                fev = torch.cuda.Event()
                _mm_count2(st, ids, fs, fev, main)      # (records fev on fs; K31_MM_COUNT=2 counts after it)
            _FIN["ev"] = fev                             # joined in the routed output transform (_fin_join)
            _FIN["keep"] = (ids, topk_ids, topk_weights)
            _FIN["rstd"] = None if nostat else st.rstd   # its up GEMM reads the statistic (NORM 2)
            return out
        if BAND_FIN_SIDE and (band_on or st.cut_mean is not None) and out.dim() == 2:
            if _FIN["stream"] is None:
                _FIN["stream"] = _small_stream(main.device)
            fs = _FIN["stream"]
            fs.wait_stream(main)                         # after MegaMoE
            with torch.cuda.stream(fs):
                if band_ev is not None:
                    fs.wait_event(band_ev)
                if band_on:
                    _band_finish(st, out)
                if st.cut_mean is not None:
                    from . import defer as _dm
                    _dm.cut_mean(out, ids, topk_ids, topk_weights, st.cut_mean, band=st.band_map if band_on else None,
                                 served=_served(st, band_on), cnt=(cnt[0], cnt[5], cnt[2], 0) if cnt is not None
                                 else None)
                fev = torch.cuda.Event()
                _mm_count2(st, ids, fs, fev, main)      # (records fev on fs; K31_MM_COUNT=2 counts after it)
            _FIN["ev"] = fev                             # joined in the routed output transform (_fin_join)
            _FIN["keep"] = (ids, topk_ids, topk_weights) # referenced until the join (their memory is main's)
            return out
        if band_on:
            if band_ev is not None:
                main.wait_event(band_ev)
            _band_finish(st, out)
        if st.cut_mean is not None:
            from . import defer as _dm
            _dm.cut_mean(out, ids, topk_ids, topk_weights, st.cut_mean, band=st.band_map if band_on else None,
                         served=_served(st, band_on), cnt=(cnt[0], cnt[5], cnt[2], 0) if cnt is not None else None)
        if WINDOW_TEST:                                  # fork: a tiny kernel on a side stream after this MegaMoE call
            if _WIN["side"] is None:
                _WIN["side"] = torch.cuda.Stream(device=main.device)
            side = _WIN["side"]
            side.wait_stream(main)
            with torch.cuda.stream(side):
                _WIN["buf"].add_(1)
                ev = torch.cuda.Event()
                ev.record(side)
            if st.idx == _LAST_MOE[0]:                   # the last MoE layer joins at once (no later layer here)
                main.wait_event(ev)
            else:
                _WIN["ev"] = ev
        return out
    picks = topk_ids.long().clamp_min(0)
    own_plan = not capturing and _flags.on("K31_PROMPT_PATH") and not _flags.on("K31_PROMPT_SELFCHECK")
    if own_plan:                                               # (prompt_path.py plans for itself: about 15 kernels less)
        valid = topk_ids >= 0
    else:
        native, bank, cand, score, valid = _plan(st, topk_ids, topk_weights)
    if st.score is not None:
        _score_picks(st, topk_ids, topk_weights, T, picks, valid, psrc)
        if _RES and _RES[0].accepted and not capturing and st.idx == min(LAYERS) and not _prompt_ticks():
            _RES[0].eager_tokens += T        # prompt rows (all real tokens) earn promotion credit like accepted ones
            _RES[0].eager_total = getattr(_RES[0], "eager_total", 0) + T   # (K31_RES_PROMPT: a forward's prompt rows,
                                                                             # counted alike on both stations)
    nat_ids = None if own_plan else torch.where(valid & (native >= 0), native, -1)
    if capturing:                     # a graph-sized call past T > 16: one round in the layer's slot group
        v, e = score.topk(SLOTS)
        ok = v > 0
        slot_of = torch.full((E,), -1, dtype=torch.long, device=picks.device)
        slot_of.scatter_(0, e, torch.where(ok, st.arange[:SLOTS], -1))
        st.stager(st.bank_ptr, torch.where(ok, st.bank_map[e], -1).to(torch.int32))
        slot = slot_of[picks]
        use = (valid & (native < 0)) if STAGE_ALL else cand       # K31_STAGE_ALL: every pick of a staged expert
        ids = torch.where(use & (slot >= 0), st.slot_base + slot, nat_ids).to(topk_ids.dtype)
        out = _orig["forward"](self, hidden_states, topk_weights, ids, shared_experts)
        if st.cut_mean is not None:
            from . import defer as _dm
            _dm.cut_mean(out, ids, topk_ids, topk_weights, st.cut_mean)
        return out
    if _flags.on("K31_PROMPT_PATH"):  # a prompt chunk: prompt_path.py (every bank pick, ticks inside the forward)
        from . import prompt_path
        from . import defer as _dm
        bulk = _BULK[0]
        bulk = bulk if bulk is not None and bulk.mode and T <= bulk.max_rows else None
        nxt = LAYERS.get(st.idx + 1)                 # K31_PROMPT_SPEC: the layer whose first records are copied ahead
        if nxt is None:                              # (after the last layer: the first, for the next prompt step)
            nxt = LAYERS.get(min(LAYERS))
        y = prompt_path.forward_prompt(self, st, hidden_states, topk_weights, topk_ids, shared_experts,
                                       orig=_orig["forward"], res=_RES if _IN_EXEC[0] else None,
                                       band_eager=_band_eager,
                                       cut_mean=_dm.cut_mean, band_bulk=bulk, first_layer=min(LAYERS),
                                       resv=_RES, next_st=nxt)
        if _flags.on("K31_PROMPT_SELFCHECK") and _SELFCHECK.get(st.idx, 0) < 2:   # the same inputs, older branch
            _SELFCHECK[st.idx] = _SELFCHECK.get(st.idx, 0) + 1
            y_old = _eager_legacy(self, st, hidden_states, topk_weights, topk_ids, shared_experts, picks, native,
                                  cand, score, valid, nat_ids)
            rel = float((y.float() - y_old.float()).norm() / y_old.float().norm().clamp_min(1e-30))
            _LOG(f"prompt path selfcheck layer {st.idx} call {_SELFCHECK[st.idx]} ({T} rows): relative L2 {rel:.2e}")
        return y
    return _eager_legacy(self, st, hidden_states, topk_weights, topk_ids, shared_experts, picks, native, cand, score,
                         valid, nat_ids)


def _eager_legacy(self, st, hidden_states, topk_weights, topk_ids, shared_experts, picks, native, cand, score, valid,
                  nat_ids):
    """The eager branch before prompt_path.py (K31_PROMPT_PATH=0, and the selfcheck's reference)."""
    # eager (a prompt chunk, K31_PROMPT_PATH=0): every candidate is staged, in rounds of all SHARED slot rows (the
    # layers run one after another here, so a layer may use every group), with one MegaMoE call per round and the
    # outputs summed
    n_cand = int((score > 0).sum())
    rounds = max(1, -(-n_cand // STAGE_ROWS))
    top_v, top_e = score.topk(min(E, STAGE_ROWS * rounds))
    if st.stagers is None:
        from .stager import Stager
        st.stagers = [Stager(st.mod, SLOTS * g, st.layout, sms=STAGER_SMS_EAGER) for g in range(GROUPS)]
    ar = torch.arange(STAGE_ROWS, dtype=torch.long, device=picks.device)
    y = None
    served = valid & (native >= 0)
    use = (valid & (native < 0)) if STAGE_ALL else cand           # K31_STAGE_ALL: every pick of a staged expert
    for r in range(rounds):
        v, e = top_v[r * STAGE_ROWS:(r + 1) * STAGE_ROWS], top_e[r * STAGE_ROWS:(r + 1) * STAGE_ROWS]
        ok = v > 0
        slot_of = torch.full((E,), -1, dtype=torch.long, device=picks.device)
        slot_of.scatter_(0, e, torch.where(ok, ar[:e.numel()], -1))
        stage = torch.full((STAGE_ROWS,), -1, dtype=torch.int32, device=picks.device)
        stage[:e.numel()] = torch.where(ok, st.bank_map[e], -1).to(torch.int32)
        for g in range(min(GROUPS, -(-e.numel() // SLOTS))):
            st.stagers[g](st.bank_ptr, stage[SLOTS * g:SLOTS * (g + 1)].contiguous())
        slot = slot_of[picks]
        ids = torch.where(use & (slot >= 0), slot, nat_ids if r == 0 else -1).to(topk_ids.dtype)
        out = _orig["forward"](self, hidden_states, topk_weights, ids, shared_experts if r == 0 else None)
        y = out if y is None else y + out
        served = served | (use & (slot >= 0))
    band_eager = st.band_map is not None and getattr(st, "band_ok", True)
    if band_eager:
        _band_eager(st, hidden_states, topk_ids, topk_weights, y)
    if st.cut_mean is not None:
        from . import defer as _dm
        _dm.cut_mean(y, torch.where(served, 0, -1).to(torch.int32), topk_ids, topk_weights, st.cut_mean,
                     band=st.band_map if band_eager else None)
    return y


# ------------------------------------------------------------------------------------------------- binding
def _write_expert(mod, r: int, t: dict, dev) -> None:
    """One expert's six checkpoint tensors into kernel row r, as vLLM's weight_loader would write them."""
    six = getattr(mod, "_k31_sf6", None) is not None     # K31_SF6: the row's scales are 6-bit codes (sf6rows.py)
    for shard in ("w1", "w2", "w3"):
        packed, scale = t[shard]
        pre = "w2" if shard == "w2" else "w13"
        mod._load_weight(getattr(mod, f"{pre}_weight").data[r], packed.to(dev), shard, False)
        if not six:
            mod._load_weight(getattr(mod, f"{pre}_weight_scale").data[r], scale.to(dev), shard, True)
    if six:
        from . import sf6rows
        sf6rows.write_scales(mod, r, t["w1"][1], t["w3"][1], t["w2"][1], dev)


def _cut_mean_table(idx: int) -> torch.Tensor:
    """Layer idx's expert means [896, 3584]: K31_CUT_MEAN is a .safetensors file (tensor "L{idx}", as published) or a
    directory of the runner's means-L{idx}.pt files."""
    if CUT_MEAN.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(CUT_MEAN, framework="pt", device="cpu") as f:
            return f.get_tensor(f"L{idx}")
    return torch.load(os.path.join(CUT_MEAN, f"means-L{idx}.pt"), map_location="cpu", weights_only=False)["mean"]


_BANK_CHECKED = [False]


def _load_bank(st: LayerState, layout: dict) -> int:
    """The layer's bank records from L{idx}.hi2 into pinned host memory (anonymous mmap registered with CUDA: torch's
    pinned allocator would round each layer up to a power of two). Returns bytes read. Runs of consecutive expert ids
    are cut into pieces of up to BANK_PIECE records, read BANK_READERS at once (O_DIRECT: the mmap and the records are
    4 KiB-aligned; storeio.read_records). The first layer filled, with K31_SELFCHECK: a few records read again plainly
    must match."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    from . import storeio
    R = layout["record_bytes"]
    G = len(st.bank)
    st.bank_buf = mmap.mmap(-1, max(G, 1) * R)
    t = torch.frombuffer(st.bank_buf, dtype=torch.uint8).view(max(G, 1), R)
    arr = t.numpy()
    path = os.path.join(HI2, f"L{st.idx:02d}.hi2")
    storeio.read_records(path, arr, st.bank, R, BANK_READERS, BANK_PIECE)
    if SELFCHECK and G and not _BANK_CHECKED[0]:       # a few records again, one plain read each
        _BANK_CHECKED[0] = True
        import numpy as np
        fd = os.open(path, os.O_RDONLY)
        try:
            for i in sorted({0, G // 3, G // 2, (2 * G) // 3, G - 1}):
                buf = bytearray(R)
                view, pos = memoryview(buf), int(st.bank[i]) * R
                while view:
                    n = os.preadv(fd, [view], pos)
                    if n <= 0:
                        raise IOError(f"short read in L{st.idx:02d}.hi2 at {pos}")
                    view, pos = view[n:], pos + n
                if not np.array_equal(np.frombuffer(buf, dtype=np.uint8), arr[i]):
                    raise RuntimeError(f"K31 bank fill: layer {st.idx}'s record {st.bank[i]} differs from a plain read")
        finally:
            os.close(fd)
        _LOG(f"bank fill: {BANK_READERS} readers, pieces of up to {BANK_PIECE} records, {storeio.mode()}; layer "
             f"{st.idx}'s records checked against plain reads")
    if int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel(), 0x3)) != 0:
        raise RuntimeError(f"K31: could not pin layer {st.idx}'s bank ({t.numel() / 2**30:.1f} GiB)")
    st.bank_cpu = t                                 # residency.py copies hi2 records from it by DMA
    st.bank_t = get_accelerator_view_from_cpu_tensor(t)
    st.bank_ptr = st.bank_t.data_ptr()
    return G * R


def _dequant(packed: torch.Tensor, scale: torch.Tensor, table: torch.Tensor = FP4) -> torch.Tensor:
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    vals = table.to(packed.device)[codes]
    s = torch.exp2(scale.float() - 127)
    return (vals.view(*scale.shape, 32) * s.unsqueeze(-1)).view(vals.shape)


def _mxfp8(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 E4M3 with a power-of-two scale per 32 values along the last dimension (smallest scale that does not
    clip), dequantized: what MegaMoE does to its inputs and to the L1 output it feeds L2."""
    xf = x.float().reshape(-1, 32)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -126)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).reshape(x.shape)


@torch.no_grad()
def _selfcheck(st: LayerState, tensors: dict, cfg, dev, bank_tensors: dict) -> None:
    """Layer st.idx as it will run (the row map, the stager, the kernel) against float32 formulas on the same
    experts' official weights, for 4 tokens: 13 picks on resident experts, and in mode staged the 3 strongest on bank
    experts (reference: their 2-bit code map)."""
    mod = st.mod
    g = torch.Generator(device="cpu").manual_seed(0)
    n = 4
    x = (torch.randn((n, LATENT), generator=g) * 0.5).to(dev, torch.bfloat16)
    res = torch.tensor(sorted(tensors), dtype=torch.long)
    staged_pool = torch.tensor(sorted(bank_tensors), dtype=torch.long) if bank_tensors else None
    ids, ws = [], []
    ns = int(getattr(st, "strong", STRONG))          # this layer's staged ranks (K31_LAYER_BANDS / K31_POLICY)
    for _ in range(n):
        if staged_pool is not None:
            a = staged_pool[torch.randperm(len(staged_pool), generator=g)[:ns]]
            b = res[torch.randperm(len(res), generator=g)[:TOPK - ns]]
            w = torch.cat((torch.rand(ns, generator=g) + 1.0, torch.rand(TOPK - ns, generator=g) * 0.9 + 0.05))
            ids.append(torch.cat((a, b))); ws.append(w)
        else:
            ids.append(res[torch.randperm(len(res), generator=g)[:TOPK]]); ws.append(torch.rand(TOPK, generator=g) + 0.1)
    ids, w = torch.stack(ids), torch.stack(ws)
    w = (w / w.sum(-1, keepdim=True)).float()
    beta, lbeta = float(cfg.activation_situ_beta), float(cfg.activation_situ_linear_beta)
    want = {k: torch.zeros((n, LATENT), dtype=torch.float32, device=dev) for k in ("exact", "pre")}
    xf, xq = x.float(), _mxfp8(x.float())
    for t in range(n):
        for k in range(TOPK):
            e = int(ids[t, k])
            src, table = (tensors[e], FP4) if e in tensors else (bank_tensors[e], FP4_TRICK)
            w1, w2, w3 = (_dequant(src[s][0].to(dev), src[s][1].to(dev), table) for s in ("w1", "w2", "w3"))
            for name, xin in (("exact", xf[t]), ("pre", xq[t])):
                gate, up = xin @ w1.T, xin @ w3.T
                a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * (lbeta * torch.tanh(up / lbeta) if lbeta else up)
                want[name][t] += (w[t, k] * (a @ w2.T)) if name == "exact" else (_mxfp8(w[t, k] * a) @ w2.T)
    cap = st.resmax                              # a resident cap (K31_POLICY hit ranks) gives picks past it the mean:
    st.resmax = TOPK                             # the check compares every pick exactly, so it runs uncapped
    rcap, _RCAP[0] = _RCAP[0], None              # and without per-row staging caps (K31_STAGE_ROWS)
    rres, _RRES[0] = _RRES[0], None              # or per-row resident caps (K31_RES_ROWS)
    scap, st.stage_cap = st.stage_cap, None      # or a cap on the records a call stages (K31_STAGE_CAP / stage_cap)
    try:
        got = mod(x, w.to(dev), ids.to(dev, torch.int32)).float()
    finally:
        st.resmax = cap
        _RCAP[0] = rcap
        _RRES[0] = rres
        st.stage_cap = scap
    rel = {k: ((got - v).norm() / v.norm()).item() for k, v in want.items()}
    _LOG(f"selfcheck layer {st.idx}: kernel vs float32 formulas (4 tokens x 16 picks"
         + (f", {ns} per token staged from 2-bit records" if staged_pool is not None else "")
         + f"), relative difference: exact {rel['exact']:.2e}, with the kernel's MXFP8 steps {rel['pre']:.2e}")
    # measured 11-17 on layer 1 (hbm): exact 3.5e-2, pre 1.1e-2: the kernel applies the routing weight before it
    # quantizes the intermediate; the rest is its fast-math SiTU and scale rounding. A wrong layout gives ~1, one
    # wrong pick of the 16 ~0.25
    if not rel["pre"] < 3e-2:
        raise RuntimeError(f"K31: selfcheck failed on layer {st.idx} ({rel})")


def _bind(runner) -> None:
    if not LAYERS:
        raise RuntimeError("K31: no MoE layer was built through the hook (wrong --moe-backend or model?)")
    from .ckpt import Experts
    dev = runner.device
    cfg = runner.vllm_config.model_config.hf_text_config
    if (cfg.num_experts, cfg.num_experts_per_token, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size) != \
            (E, TOPK, LATENT, INTER):
        raise RuntimeError("K31: the served config is not Kimi K3.1 Pro's MoE")
    if STAGE_ALL and DEFER:
        raise RuntimeError("K31_STAGE_ALL=1 needs K31_DEFER=0 (a deferred pick of a staged expert would count twice)")
    if STAGE_ROWCAPS and MODE == "staged":
        P = _rows_per_request(runner)
        rc = [STAGE_ROWCAPS[min(t % P, len(STAGE_ROWCAPS) - 1)] for t in range(16)]
        _RCAP[0] = torch.tensor(rc, dtype=torch.int32, device=dev)
        _LOG(f"K31_STAGE_ROWS: row p of a {P}-row verify block stages ranks < min(strong, {rc[:P]}[p])")
    if RES_ROWCAPS and MODE == "staged":
        if not all(1 <= v <= TOPK for v in RES_ROWCAPS):
            raise RuntimeError(f"K31_RES_ROWS={RES_ROWCAPS}: ranks 1..{TOPK}")
        P = _rows_per_request(runner)
        rr = [RES_ROWCAPS[min(t % P, len(RES_ROWCAPS) - 1)] for t in range(16)]
        _RRES[0] = torch.tensor(rr, dtype=torch.int32, device=dev)
        _LOG(f"K31_RES_ROWS: row p of a {P}-row verify block keeps its resident picks of rank < min(the layer's "
             f"resident cap, {rr[:P]}[p]); the others take the mean")
    if STAGE_PRIOR and MODE == "staged":
        if not all(0.0 <= v < float("inf") for v in STAGE_PRIOR):
            raise RuntimeError(f"K31_STAGE_PRIOR: row priors {STAGE_PRIOR} must be finite values >= 0")
        P = _rows_per_request(runner)
        rp = [STAGE_PRIOR[min(t % P, len(STAGE_PRIOR) - 1)] for t in range(16)]
        _RPRI[0] = torch.tensor(rp, dtype=torch.float32, device=dev)
        _LOG(f"K31_STAGE_PRIOR: staging slots by largest weight x the row's prior; rows of a {P}-row verify block: "
             f"{', '.join(f'{v:g}' for v in rp[:P])}")
    if STAGE_SP != 4 and not DECODE_SPLIT:
        raise RuntimeError("K31_STAGE_SP=8 needs K31_DECODE_SPLIT=1 (the wider plan takes calls of up to 8 rows)")
    if STAGE_CAP is not None and not 1 <= STAGE_CAP <= SLOTS:
        raise RuntimeError(f"K31_STAGE_CAP={STAGE_CAP} outside 1..{SLOTS}")
    if DECODE_SPLIT:
        # (K31_MEGAMOE_NOPREP: only unsplit, non-joint calls take its path; the others keep vLLM's prep)
        # (K31_LATE with K31_LS: latetier.LsTier sends no job from a split batch's calls)
        off = [n for n, v in (("K31_DEFER", DEFER), ("K31_PRESTAGE", PRESTAGE), ("K31_LATE", LATE and not _LSK.on()),
                              ("K31_WINDOW_TEST", WINDOW_TEST)) if v]
        if MODE != "staged" or off or not 1 <= SPLIT_ROWS <= 8 or not SPLIT_ROWS < SPLIT_MAX <= PEND_ROWS:
            raise RuntimeError(f"K31_DECODE_SPLIT=1 needs K31_MODE=staged, K31_DECODE_SPLIT_ROWS in 1..8, "
                               f"K31_DECODE_SPLIT_MAX in {SPLIT_ROWS + 1}..{PEND_ROWS} and none of: "
                               + (", ".join(off) or "(none set)"))
        P = _rows_per_request(runner)
        _SPLIT["P"] = P
        _SPLIT["rows"] = max(SPLIT_ROWS, min(P, 8))      # one request's verify block is never split (up to 8 rows)
        _SPLIT["block"] = split_block(P, _SPLIT["rows"])
        _LOG(f"K31_DECODE_SPLIT: decode batches of {_SPLIT['rows'] + 1}..{SPLIT_MAX} rows run every MoE layer as "
             f"calls of {_SPLIT['block']} rows ({P} rows per request); e.g. {4 * P} rows -> "
             f"{[b - a for a, b in split_blocks(4 * P, _SPLIT['block'], _SPLIT['rows'])]}")
    if PRESTAGE and (MODE != "staged" or DEFER or NOPREP or LATE):
        raise RuntimeError("K31_PRESTAGE=1 needs K31_MODE=staged and K31_DEFER=0, K31_MEGAMOE_NOPREP=0, K31_LATE=0")
    if PRESTAGE:
        from . import prestage
        prestage.prepare(dev, int(getattr(cfg, "hidden_size", 7168)))
        _LOG(f"K31_PRESTAGE: decode pre-staging on a side stream (candidates of predicted rank < strong + "
             f"{prestage.EXTRA}, at most {SLOTS - prestage.RESERVE} slots ahead, the misses staged at the MoE call)")
    if STAGE_ALL:
        _LOG("K31_STAGE_ALL: every pick of a staged expert uses its staging row (any rank, any row of the call)")
    if os.environ.get("K31_BAND_PRIOR", "").strip():
        _BAND["rows_per_req"] = _rows_per_request(runner)  # K31_BAND_PRIOR: rows of one request's verify block
        if not BAND_N:
            _LOG("K31_BAND_PRIOR: no RTX band in this profile (K31_BAND_N=0): no effect")
    layout = None
    SF6 = os.environ.get("K31_SF6", "0") == "1"
    shared6 = None
    if SF6:
        if MODE != "staged":
            raise RuntimeError("K31_SF6=1 needs K31_MODE=staged")
        from . import sf6rows
        from vllm.utils.deep_gemm import _import_deep_gemm
        sf6rows.check_fork(os.path.dirname(os.path.abspath(_import_deep_gemm().__file__)))
        _LOG("K31_SF6: expert rows with 6-bit scale codes (17,289,216 B per row instead of 17,547,264)")
    from . import k31x
    if k31x.env_flags():                                 # 1.5, K: C1 / C3 are compiled into the K build only
        if not SF6:
            raise RuntimeError("K31_MM_ALLT / K31_MM_FEW_COMBINE need K31_SF6=1 (the K31X block follows sf6's clone table)")
        hdr = k31x.header_check()
        _LOG(f"K (1.5): K31X block in every layer's clone table, flags {k31x.env_flags()} "
             f"(C1 all-token head: {bool(k31x.env_flags() & k31x.ALLT)}, C3 few-CTA combine: "
             f"{bool(k31x.env_flags() & k31x.FEW_COMBINE)}); the K build of the fork's headers ({hdr})")
    if MODE == "staged":
        from .stager import Stager
        layout = json.load(open(os.path.join(HI2, "layout.json")))
        from . import recfmt
        if recfmt.fmt(layout) not in (recfmt.K1, recfmt.K2):
            raise RuntimeError(f"K31: {HI2} is not a hi2-k1 or hi2-k2 record store")
        want = os.environ.get("K31_REC_FMT", "")              # set by profiles whose maps are sized for one format
        if want and want != recfmt.fmt(layout):
            raise RuntimeError(f"K31_REC_FMT={want} (the profile's maps are sized for that record format) but {HI2} is "
                               f"{recfmt.fmt(layout)}: point HI2_DIR at a {want} store (store/convert_store.py)")
        _LOG(f"record store {HI2}: {recfmt.fmt(layout)}, {layout['record_bytes']:,} B per record")
    if EXACT_SRC not in ("native", "store"):
        raise RuntimeError(f"K31_EXACT_SRC={EXACT_SRC}: native (the official checkpoint) or store (hi2 + lo2 records)")
    if EXACT_SRC == "store":
        if MODE != "staged":
            raise RuntimeError("K31_EXACT_SRC=store needs K31_MODE=staged (the rows come from the record store)")
        _miss = [i for i in sorted(LAYERS) if not os.path.exists(os.path.join(HI2, f"L{i:02d}.lo2"))]
        if _miss:
            raise RuntimeError(f"K31_EXACT_SRC=store: {HI2} has no lo2 records for {len(_miss)} MoE layers ({_miss[:6]}"
                               f"...): build them (store/build_store.py) or use the official checkpoint (K31_NATIVE)")
        from .exactsrc import StoreRows
        ck = StoreRows(HI2, layout, blocks=int(os.environ.get("K31_MERGE_BLOCKS", "152")))
        _LOG(f"exact rows from the record store {HI2} (hi2 + lo2 merge, K31_EXACT_SRC=store): the official checkpoint "
             f"is not read")
    else:
        ck = Experts(NATIVE)
    t0, nbytes, bank_bytes = time.time(), 0, 0
    first = min(LAYERS)
    _LAST_MOE[0] = max(LAYERS)
    _FIRST_MOE[0] = first
    if WINDOW_TEST:
        _WIN["buf"] = torch.zeros(1, dtype=torch.int64, device=dev)
    # The rows below are mapped outside torch's allocator (vmm.py), and a failed mapping there cannot make torch give
    # its cached blocks back: return them first. (After the checkpoint's shards are loaded torch's cache can hold
    # much of the device, most of all with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.)
    torch.cuda.empty_cache()
    if os.environ.get("K31_MEM_REPORT", "0") == "1":
        _mem_report("before the rows are bound")
    shared = None
    for idx, st in sorted(LAYERS.items()):
        keep, bank_keep = {}, {}
        if MODE == "staged":                 # the four kernel tensors as [shared slots | own resident rows] ranges
            from .vmm import SharedSlots
            names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
            if SF6:                          # K31_SF6: the scale tensors are 6-bit coded banks (sf6rows.py)
                from . import sf6rows
                names = ("w13_weight", "w2_weight")
            with torch.cuda.device(dev):
                if shared is None:
                    shared = {n: SharedSlots(getattr(st.mod, n), SHARED) for n in names}
                    if SF6:
                        shared6 = [SharedSlots(sf6rows.prototype(getattr(st.mod, n)), SHARED)
                                   for n in ("w13_weight_scale", "w2_weight_scale")]
                for n in names:
                    setattr(st.mod, n, torch.nn.Parameter(shared[n].tensor(st.S), requires_grad=False))
                if SF6:
                    sf6rows.attach(st.mod, shared6[0].tensor(st.S), shared6[1].tensor(st.S))
            st.mod.num_experts = st.mod.num_local_experts = st.slots + st.S
            st.mod.experts_end_idx = st.mod.experts_start_idx + st.slots + st.S
            torch.cuda.empty_cache()
        for b0 in range(0, st.S, Experts.BATCH):
            batch = st.hbm[b0:b0 + Experts.BATCH]
            if EXACT_SRC == "store":                 # merged from the records straight into their rows
                nbytes += ck.write_rows(idx, batch, st.mod, st.slots + b0, dev)
                continue
            tensors = ck.read_layer(idx, batch)
            nbytes += ck.last_bytes
            for r, e in enumerate(batch, start=b0):
                _write_expert(st.mod, st.slots + r, tensors[e], dev)
            if idx == first and SELFCHECK and b0 == 0:   # copies of a few experts for the self-check
                keep = {e: {s: (p.clone(), q.clone()) for s, (p, q) in tensors[e].items()} for e in batch[:24]}
        st.row_map = torch.tensor(st.row, dtype=torch.int32).to(dev)
        bank_idx = list(st.bank_idx)
        if BANK_OWN:                     # a banded expert's record stays out of the device's map (it would be staged)
            for e in st.band:
                bank_idx[e] = -1
        st.bank_map = torch.tensor(bank_idx, dtype=torch.int32).to(dev)
        st.arange = torch.arange(max(SLOTS, TOPK), dtype=torch.long, device=dev)
        if MODE == "staged":
            bank_bytes += _load_bank(st, layout)
            if SF6 and idx == first and st.bank:     # a 6-bit row holds scale bytes E0 .. E0 + 63: look at a few records
                from . import recfmt, sf6
                # (K31_LS: a station's store may hold its own experts only, as sparse files: the peer's records in the
                # bank read as zeros; the owner mask never asks this station for them)
                look = [i for i in range(len(st.bank)) if not os.environ.get("K31_LS") or
                        bool(st.bank_cpu[i, :4096].any())][:4]
                sc = recfmt.scale_view(st.bank_cpu[look].clone(), layout) if look else \
                    torch.full((1,), sf6.E0, dtype=torch.uint8)
                if not look:
                    _LOG(f"K31_SF6: layer {idx}'s bank holds only records missing from this station's store: their "
                         f"scale range was not looked at")
                if int(sc.min()) < sf6.E0 or int(sc.max()) > sf6.E0 + 63:
                    raise RuntimeError(f"K31_SF6=1: records with scale bytes {int(sc.min())}..{int(sc.max())} do not "
                                       f"fit 6-bit rows ({sf6.E0}..{sf6.E0 + 63})")
            st.stager = Stager(st.mod, st.slot_base, layout, sms=STAGER_SMS)
            if PRESTAGE:                                 # the side stream's plan outputs (prestage.fork)
                st.pre_bufs = (torch.empty((16, TOPK), dtype=torch.int32, device=dev),
                               torch.full((SLOTS,), -1, dtype=torch.int32, device=dev))
                if prestage.SMS > 0:                     # K31_PRESTAGE_SMS: a narrower stager for the copies ahead
                    st.pre_stager = Stager(st.mod, st.slot_base, layout, sms=prestage.SMS)
            # no deferral out of the last MoE layer or a block's last layer (its share would cross a stored block)
            st.defer_ok = DEFER and idx != max(LAYERS) and idx not in DEFER_SKIP and \
                (DEFER_BLOCKEND or (idx + 1) % ATTN_RES_BLOCK != 0)
            if CUT_MEAN:
                st.cut_mean = _cut_mean_table(idx).to(dev, torch.bfloat16).contiguous()
            if RES_MAXRANK_MAP:
                st.resmax = int(json.load(open(RES_MAXRANK_MAP))["caps"].get(str(idx), RES_MAXRANK))
            if LAYER_BANDS:
                dfrom, dto = json.load(open(LAYER_BANDS))["bands"].get(str(idx), [STRONG, DEFER_TO])
                st.strong = min(int(dfrom), 4)                   # unitk stages at most ranks 0-3 on time
                st.defer_from, st.defer_to = st.strong, max(st.strong, int(dto))
                if st.defer_to <= st.defer_from:
                    st.defer_ok = False                          # this layer has no late band
            if POLICY:
                _apply_policy(st, idx)
            if DEFER and DEFER_SLOTS_MAP:
                st.defer_slots = int(json.load(open(DEFER_SLOTS_MAP)).get(str(idx), DEFER_SLOTS))
                st.defer_ok = st.defer_ok and st.defer_slots > 0
            if DEFER and _DEF["stager"] is None:          # the deferral rows are shared: one stager serves all layers
                _DEF["stager"] = Stager(st.mod, DEFER_BASE, layout, sms=STAGER_SMS)
                _DEF["count"] = torch.zeros((), dtype=torch.int64, device=dev)
            if DEFER and RING > 0 and idx != max(LAYERS):  # ring rows: every MoE layer fetches (late only if defer_ok)
                from .stager import RingStager
                assert st.S > RING, f"K31 layer {idx}: {st.S} rows cannot hold a ring of {RING}"
                st.ring_ok = True
                st.ring_base = st.slots + st.S - RING
                st.ring_owner = torch.tensor(st.hbm[st.S - RING:], dtype=torch.int32, device=dev)
                st.ring_stager = RingStager(st.mod, DEFER_BASE, st.ring_base, layout, sms=STAGER_SMS)
            st.layout = layout
            if idx == first and SELFCHECK and st.bank and EXACT_SRC == "native":
                some = st.bank[:12]
                t = ck.read_layer(idx, some)
                bank_keep = {e: {s: (p.clone(), q.clone()) for s, (p, q) in t[e].items()} for e in some}
        if idx == first and SELFCHECK and EXACT_SRC == "store":
            # no official weights to compute against: the bound rows against their records instead
            from .exactsrc import check_rows
            torch.cuda.synchronize(dev)
            some = [(st.slots + r, e) for r, e in enumerate(st.hbm[:24])]
            bad = check_rows(st.mod, some, idx, HI2, layout)
            if bad:
                raise RuntimeError(f"K31_EXACT_SRC=store self-check: layer {idx} rows differ from their records: {bad[:4]}")
            _LOG(f"self-check (K31_EXACT_SRC=store): {len(some)} rows of layer {idx} equal their hi2 + lo2 records (codes "
                 f"and scales); the check against official weights needs the checkpoint and is not run")
        elif idx == first and SELFCHECK:
            torch.cuda.synchronize(dev)
            _selfcheck(st, keep, cfg, dev, bank_keep)
        if idx % 10 == 0:
            _LOG(f"layer {idx} bound, {time.time() - t0:.0f} s, {nbytes / 1e9:.0f} GB read"
                 + (f", banks {bank_bytes / 1e9:.0f} GB" if bank_bytes else ""))
    ck.close()
    torch.cuda.synchronize(dev)
    if DG_SMS:                  # MegaMoE (persistent, grid-synchronized) on fewer SMs: side kernels keep the rest
        from vllm.utils.deep_gemm import _import_deep_gemm
        _import_deep_gemm().set_num_sms(DG_SMS)
        _LOG(f"DeepGEMM kernels on {DG_SMS} SMs (side work: merges, staging)")
    if MODE == "staged" and os.environ.get("K31_POOL", "0") == "1":     # the Grace pool (cpupool.py), off by default
        from . import cpupool
        from . import recfmt as _rf                                     # the pool reads hi2-k1 and hi2-k2 records
        cpupool.from_env([(i, s.bank_cpu, len(s.bank)) for i, s in sorted(LAYERS.items())], log=_LOG,
                         fmt=_rf.fmt(layout))
    if BAND_N:
        _bind_band(dev)
    if DECODE_JOINT:
        _bind_joint(dev, layout)
    if MODE == "staged":
        from .residency import Residency
        _RES.append(Residency(LAYERS, NATIVE, PROMOTE, PROMOTE_WORKERS, dev, _write_expert, HI2, layout,
                              bank_promote=BANK_PROMOTE))
        _RES[0].bulk_mode = lambda: _BULK[0] is not None and bool(_BULK[0].mode)   # K31_BULK_RES_PAUSE (residency.py)
        n_lo = sum(os.path.exists(os.path.join(HI2, f"L{i:02d}.lo2")) for i in LAYERS)
        _LOG(f"residency: promotions {'by merge of hi2 + lo2 records' if n_lo == len(LAYERS) else f'by merge in {n_lo} of {len(LAYERS)} layers, else from the official shards'}")
    rows = sum(st.S for st in LAYERS.values())
    if MODE == "staged":                         # one symmetric buffer for every layer's expert count (_get_symm_buffer)
        _SYMM["emax"] = max(st.slots + st.S for st in LAYERS.values())
    _LOG(f"ACTIVE mode {MODE}: {len(LAYERS)} MoE layers, {rows} resident expert rows in HBM "
         f"({rows * (17.29e6 if SF6 else 17.55e6) / 1e9:.0f} GB)"
         + (f", {SHARED} staging rows shared by all layers ({SLOTS} per call), banks {bank_bytes / 1e9:.0f} GB "
            f"pinned (strong ranks < {STRONG}), promotion {PROMOTE:g} and bank refill {BANK_PROMOTE:g} per layer-token "
            f"(half-life {HALFLIFE:g} tokens)"
            + (f"; deferral: misses of rank {DEFER_FROM}..{DEFER_TO - 1} (0-based), up to {DEFER_SLOTS} experts per "
               f"layer-step, staged in a side window"
               + (" and computed after the next layer's attention (lands before its MoE)" if DEFER_LAND == "mlp"
                  else " and computed by the next layer's call (lands one layer late)")
               if DEFER else "")
            if MODE == "staged" else "")
         + f", the rest cut; bound in {time.time() - t0:.0f} s ({nbytes / 1e9:.0f} GB read from "
           f"{HI2 + ' (hi2 + lo2 records)' if EXACT_SRC == 'store' else NATIVE})")
    if LATE:                                     # after the band and the residency (the plan reads their pooled maps)
        from . import latetier
        _LT[0] = latetier.bind(LAYERS, dev, cfg, runner.model, max(LAYERS), DEFER, FUSE_UP, MODE)
    if NOPREP:                                   # eligible layers, and the first one checked against vLLM's kernels
        if SHARED_SIDE_MODE != 3:
            _LOG("noprep: K31_MEGAMOE_NOPREP needs K31_SHARED_SIDE=3 (the hook computes the latent down there): off")
        else:
            _nop().bind(runner.model, dev, _LOG)
    from . import attnres7, routerv2
    if DECMOE:                                   # K31_DECMOE: the decode calls' experts in our own kernel
        from . import decmoe
        one = LAYERS[min(LAYERS)]
        decmoe.bind([st.mod for st in LAYERS.values()], dev, _orig["forward"], range(one.slots, one.slots + one.S))
    if HQ:                                       # K31_HQ: the routers' weights packed for duo/hq.cu
        from . import hq
        hq.bind(runner.model, _LOG)
    if routerv2.ON:                              # K31_ROUTER_V2: the routers' weights packed for k31rt.cu
        routerv2.bind(runner.model, _LOG)
    if attnres7.ON:                              # K31_ATTNRES7: its kernels compiled before any graph capture
        attnres7.warm(runner.model)
    if ROUTER_LEAN:                              # router16 against GateLinear's own GEMM before it serves a call
        from . import router16
        if _GATE_ORIG[0] is None:
            _LOG("K31_ROUTER_LEAN: GateLinear was not patched (module not imported through the hook): off")
        else:
            router16.bind(runner.model, _GATE_ORIG[0], _LOG)


def _bind_joint(dev, layout) -> None:
    """K31_DECODE_JOINT: level 2's per-layer state: a stager per slot group (block j of a batch stages into group
    (L + j) % GROUPS), and for band layers one served-flag buffer and one tag per block and the RMSNorm statistic of
    the batch's rows; the cut picks' mean sums of a batch share one buffer (a layer's finishes read it before the
    next layer's plans write it: both run on the fin stream)."""
    if not DECODE_SPLIT or MODE != "staged" or not SHARED_SIDE:
        raise RuntimeError("K31_DECODE_JOINT needs K31_DECODE_SPLIT=1, K31_MODE=staged and K31_SHARED_SIDE >= 1")
    if DECODE_JOINT not in (1, 2) or not 1 <= JOINT_DENSE_ROWS <= SPLIT_MAX:
        raise RuntimeError(f"K31_DECODE_JOINT={DECODE_JOINT} (1 or 2), K31_DECODE_JOINT_DENSE={JOINT_DENSE_ROWS} "
                           f"(1..{SPLIT_MAX})")
    nb = len(split_blocks(SPLIT_MAX, _SPLIT["block"], _SPLIT["rows"]))
    if DECODE_JOINT >= 2:
        from .stager import Stager
        band = 0
        for _idx, st in sorted(LAYERS.items()):
            st.jstagers = [Stager(st.mod, SLOTS * g, layout, sms=STAGER_SMS) for g in range(GROUPS)]
            if STAGE_MANY:
                from . import stager2
                st.jmany = stager2.StagerMany(st.mod, layout, sms=STAGER_SMS) if stager2.active(layout, st.mod) else None
            if st.band_map is not None:
                st.jserved = torch.zeros((BAND_NSLOT, 16 * 16), dtype=torch.int32, device=dev)
                st.jtags = torch.zeros(BAND_NSLOT, dtype=torch.int64, device=dev)
                st.jrstd = torch.zeros(PEND_ROWS, dtype=torch.float32, device=dev)
                if BAND_J:                               # K31_BAND_J: the joint kernels' words, served flags by row
                    from . import band as _bandmod
                    st.jbuf = _bandmod.joint_buffers(dev)
                    st.jserved_rows = torch.zeros((max(SPLIT_MAX, PEND_ROWS), 16), dtype=torch.int32, device=dev)
                band += 1
        if band and TAIL1:
            _JT["msum"] = torch.zeros(SPLIT_MAX, LATENT, dtype=torch.float32, device=dev)
        if band and BAND_J:
            fz = _BAND.get("fused")
            if fz is None or not getattr(fz, "has_joint", False) or not TAIL1:
                raise RuntimeError("K31_BAND_J needs the fused band library with the joint kernels "
                                   "(K31_BAND_FUSED_LIB=librtxband_fused_j.so) and K31_TAIL1=1")
            _LOG(f"K31_BAND_J: level 2's band calls in one send and one finish launch ({fz.lib_path}; send variant "
                 f"{fz.qsend_v}; call j's bound opens when call j - 1 is done, as today's finishes)")
    e4 = split_blocks(4 * _SPLIT["P"], _SPLIT["block"], _SPLIT["rows"])
    _LOG(f"K31_DECODE_JOINT={DECODE_JOINT}: decode batches of {_SPLIT['rows'] + 1}..{SPLIT_MAX} rows share the dense "
         f"parts of a MoE layer per chunk of <= {JOINT_DENSE_ROWS} rows"
         + (f" and run one MegaMoE call per layer (up to {min(nb, GROUPS)} blocks, {BAND_NSLOT} with the RTX band; "
            f"block j stages into slot group (layer + j) % {GROUPS})" if DECODE_JOINT >= 2 else "")
         + f"; e.g. {4 * _SPLIT['P']} rows -> dense chunks of {[cb - ca for ca, cb, _ in dense_chunks(e4)]} rows"
         + (f"; check of the first {JOINT_CHECK} eager batches per layer" if JOINT_CHECK else ""))


def _rows_per_request(runner) -> int:
    """Rows of one request's verify block in a decode call: 1 + the draft tokens (vLLM's uniform decode query length;
    1 without speculative decoding)."""
    vc = getattr(runner, "vllm_config", None)
    try:
        sc = getattr(vc, "speculative_config", None)
        if sc is not None and getattr(sc, "enable_adaptive_verification", False):
            _LOG("K31_BAND_PRIOR: adaptive verification trims verify blocks; the row priors of calls with more than "
                 "one request are approximate")
        n = getattr(vc, "uniform_decode_query_len", None)
        if n is None:
            n = 1 + int(getattr(sc, "num_speculative_tokens", 0) or 0) if sc is not None else 1
        return max(1, int(n))
    except Exception:                                    # noqa: BLE001
        return 1


def _bind_prior() -> None:
    """K31_BAND_PRIOR (B1): in calls captured into CUDA graphs (decode verify blocks), the fused send and hint order
    the cap by weight x each row's prior chance of being accepted; row t of a call is row t % P of a request's verify
    block (P = 1 + drafts; exact at one request per call, and the band only takes calls of <= 8 rows). Eager calls
    (a prompt's last chunk of <= 8 rows) keep today's plan."""
    from . import band
    fz = _BAND.get("fused")
    if fz is None:
        raise RuntimeError("K31_BAND_PRIOR needs the fused band send (K31_BAND_FUSED=1)")
    P = int(_BAND.get("rows_per_req") or 1)
    rows = band.prior_rows(band.BAND_PRIOR, P, band.MAXT)
    fz.set_prior(rows)
    _BAND["prior_rows"] = rows
    _LOG(f"band cap order (K31_BAND_PRIOR): largest weight x the row's prior in decode graphs; {P} rows per request, "
         f"rows 0-7 of a call: {', '.join(f'{v:g}' for v in rows)} (calls under their cap send what they sent "
         f"without it)")


def _bind_band(dev) -> None:
    """The RTX band: wait for the sidecar's ready file, check its store map against this engine's band sets, map the
    mailbox into this process (ATS) and give every layer its work-list buffer and launch arguments."""
    from . import band
    t0 = time.time()
    while not os.path.exists(BAND + ".ready"):
        if time.time() - t0 > BAND_WAIT_S:
            raise RuntimeError(f"K31 band: no {BAND}.ready after {BAND_WAIT_S:.0f} s (is the sidecar running?)")
        time.sleep(1.0)
    m = np.load(BAND + ".map.npy")
    gb = band.Gb(BAND_LIB, BAND, dev, BAND_TIMEOUT_US)
    if not gb.running():
        raise RuntimeError("K31 band: the service kernel is not running")
    _BAND["gb"] = gb
    if BAND_FUSED:
        # K31_BAND_FUSED_LIB: another build of the fused kernels in the same directory (librtxband_fused_v2.so:
        # band finish loads all of a thread's result rows before it adds them, one host round trip instead of ~5)
        _BAND["fused"] = band.Fused(os.path.join(os.path.dirname(BAND_LIB),
                                                 os.environ.get("K31_BAND_FUSED_LIB", "librtxband_fused.so")), gb)
        if FRONT_EARLY and not (_BAND["fused"].has_front and
                                hasattr(_BAND["fused"].lib, "rtxband_fused_front_wait_bytes")):
            raise RuntimeError("K31_FRONT_EARLY=1: the fused band library has no send that reads the front's own word "
                               "after the early one (FrontWait.rword; rebuild it: ./build.sh)")
        if FRONT_EARLY:
            _LOG("K31_FRONT_EARLY: the band's send plans from the routing front's early word (its picks after step 3a), "
                 "the cut picks' rows after the tag behind the front's own word")
        if ROWS_EARLY and not hasattr(_BAND["fused"].lib, "rtxband_fused_front_rflags_offset"):
            raise RuntimeError("K31_BAND_ROWS_EARLY=1: the fused band library has no send that stores the rows early "
                               "(FrontWait.rflags; rebuild it: ./build.sh)")
        if ROWS_EARLY:
            _LOG("K31_BAND_ROWS_EARLY: the band's send stores its rows and announces them (DOOR_ROWS) as soon as they are "
                 "made, the work list at the tag; the RTX copies the rows before the tag (the sidecar takes the same switch)")
    if band.BAND_PRIOR:
        _bind_prior()
    _BAND["stats"] = torch.zeros((max(LAYERS) + 1, 3), dtype=torch.int32, device=dev)
    if BAND_BULK:
        if not os.path.exists(BAND + ".bulk"):
            raise RuntimeError(f"K31_BAND_BULK=1: no {BAND}.bulk (the sidecar needs K31_BAND_BULK=1 too)")
        _BULK[0] = band.Bulk(os.path.join(os.path.dirname(BAND_LIB), "libbandbulk.so"),
                             os.path.join(os.path.dirname(BAND_LIB), "libbandhost.so"), BAND + ".bulk", dev)
        _LOG(f"band bulk requests: {BAND}.bulk, up to {_BULK[0].max_rows} rows, for prompt steps of more than "
             f"{BAND_BULK_MIN} rows")
    _BAND["eager_call"] = torch.zeros(band.CALL_INTS, dtype=torch.int32, device=dev)
    _BAND["eager_args"] = gb.args(_BAND["eager_call"], BAND_EAGER_TIMEOUT_US)
    n = 0
    for idx, st in sorted(LAYERS.items()):
        have = set(np.nonzero(m[idx] >= 0)[0].tolist())
        if have != set(st.band):
            raise RuntimeError(f"K31 band: layer {idx}: the sidecar's store holds {len(have)} experts, this engine "
                               f"expects {len(st.band)} others (same K31_RANK, K31_HBM, K31_BAND_N on both sides?)")
        st.band_map = torch.tensor(m[idx], dtype=torch.int32, device=dev)
        # K31_BAND_SERVED=1 (librtxband_fused_v3.so): the fused send writes which picks it serves; the cut-mean then
        # gives the mean to band picks past the cap (1.7-2.6% of picks were plain skips)
        # (v5 = v4 + the plan / hint kernel of K31_BAND_HINT; _j = v4's kernels + K31_BAND_J's joint send / finish)
        if (BAND_SERVED and not any(v in _FUSED_LIB for v in ("v3", "v4", "v5", "_j"))) or \
                (TAIL1 and not any(v in _FUSED_LIB for v in ("v4", "v5", "_j"))):
            raise RuntimeError("K31_BAND_SERVED=1 needs K31_BAND_FUSED_LIB=librtxband_fused_v3/v4/v5.so (older builds "
                               "never write the flags: the mean would be added to picks the band serves); K31_TAIL1=1 "
                               "needs librtxband_fused_v4/v5/j.so")
        st.band_served = torch.zeros(16 * 16, dtype=torch.int32, device=dev) if BAND_SERVED else None
        st.msum = torch.zeros(8, 3584, dtype=torch.float32, device=dev) if TAIL1 else None
        st.rstd = torch.zeros(16, dtype=torch.float32, device=dev) if TAIL1 else None
        st.band_call = torch.zeros(band.CALL_INTS, dtype=torch.int32, device=dev)
        st.band_args = gb.args(st.band_call)
        st.band_stats = _BAND["stats"][idx]
        n += len(have)
    nper = sorted(len(st.band) for st in LAYERS.values())
    _LOG(f"RTX band: {n} records over {len(LAYERS)} layers "
         f"({nper[0] if nper[0] == nper[-1] else f'{nper[0]}-{nper[-1]}'} per layer) behind {BAND}, finish bound "
         f"{BAND_TIMEOUT_US:g} us; first call seq {int(gb.st[0]) + 1}")


def _apply_policy(st, idx: int) -> None:
    """K31_POLICY: this layer's compiled policy into its LayerState (policy.py); a policy the kernels cannot run, or one
    that needs a switch that is off (deferral, mean tables), stops the bind with the reason."""
    from . import policy
    if "params" not in _POLICY:
        _POLICY["params"] = policy.load(POLICY)
        _LOG(f"policy {POLICY}:\n" + policy.describe(_POLICY["params"]))
    p = _POLICY["params"][idx]
    st.policy = p
    st.resmax = p.resmax
    st.strong = p.strong
    st.band_ok = p.band
    st.band_cap = p.band_cap
    if getattr(p, "stage_cap", None) is not None:
        st.stage_cap = p.stage_cap
    if p.defer is not None:
        if not DEFER:
            raise RuntimeError(f"K31 policy: layer {idx} defers ranks {p.defer} but K31_DEFER is off")
        st.defer_from, st.defer_to = p.defer
    else:
        st.defer_ok = False
    if getattr(p, "late", None) is not None and not LATE:
        raise RuntimeError(f"K31 policy: layer {idx} sends ranks {p.late} late but K31_LATE is off")
    if p.mean and st.cut_mean is None:
        raise RuntimeError(f"K31 policy: layer {idx} uses the mean substitute but K31_CUT_MEAN gives no tables")
    if not p.mean:
        st.cut_mean = None


def _front_band(st, T: int):
    """K31_FRONT_HINT: the front kernel's band arguments for a call of T rows of the layer (None: the hint keeps its own
    kernel, or there is no band: _forward's conditions for the hint)."""
    fz = _BAND.get("fused")
    if not (FRONT_HINT and BAND_SIDE) or fz is None or not fz.has_hint or st.band_map is None or T > 8 or \
            not getattr(st, "band_ok", True):
        return None
    return fz.front_args(st.band_map, st.band_stats, cap=getattr(st, "band_cap", None),
                         served=getattr(st, "band_served", None))


def _front_word(ls, st, T: int):
    """K31_BAND_SEND_AUX: the front kernel's done word for a lean lockstep call of T rows (its address, the forward
    counter's, the tag), or None. The counter must have advanced before the front (begin(), K31_LS_SHARED_HALF), so the
    sequence is new at every call."""
    if not SEND_AUX or ls is None or not _LSK.SHARED_HALF or not ls.lean_call(T, 0) or _SPLIT["call"] or \
            _front_band(st, T) is None:
        return None
    if _FWORD[0] is None:
        _FWORD[0] = torch.zeros(1024, dtype=torch.int64, device=st.row_map.device)
    j = ls.j[st.idx]
    return _FWORD[0].data_ptr() + 8 * 16 * (j % 64), ls.seq.data_ptr(), j + 1


def _bind_words(ls) -> None:
    """K31_BAND_SEND_AUX and K31_HQ, before any graph is captured: the words that a call's kernels poll, the merged kernel's
    sums. Made at their first use, inside a capture, their zeroing becomes a kernel of that graph: in L16 (12-11) it ran on the
    forward's stream behind the first layer's merged kernel and wiped the word that the layer's routing front had just written
    on its own, so the stager waited out its 100 ms in every forward."""
    dev = ls.seq.device
    if _FWORD[0] is None:
        _FWORD[0] = torch.zeros(1024, dtype=torch.int64, device=dev)
    if HQ:
        from . import hq
        ls.hq_word = torch.zeros(1024, dtype=torch.int64, device=dev)
        ls.hq_done_w = torch.zeros(1024, dtype=torch.int64, device=dev)
        hq.scratch(dev)


def _bind_go(ls) -> None:
    """K31_MM_GO, before any graph is captured: each layer's second control block (sf6rows.go_block), for the calls whose MegaMoE
    waits for the routing front's word, the merged kernel's and, where it comes to a staged expert, the stager's."""
    from vllm.utils.deep_gemm import _import_deep_gemm
    from . import sf6rows
    sf6rows.check_go(os.path.dirname(os.path.abspath(_import_deep_gemm().__file__)))
    if _FWORD[0] is None or ls.hq_word is None:
        _bind_words(ls)
    n = 0
    _GO["words"] = torch.zeros(1024, dtype=torch.int64, device=ls.seq.device)   # [layer % 64][16]: [0] the stager's word, [8] its count
    for idx, st in LAYERS.items():
        had = getattr(st.mod, "_k31_sf6_ctl", None)
        if had is None:
            continue
        j = ls.j[idx]
        off = 8 * 16 * (j % 64)
        said = _GO["words"].data_ptr() + off
        buf = sf6rows.go_block(had[0], _FWORD[0].data_ptr() + off, ls.hq_word.data_ptr() + off, said, ls.seq.data_ptr(), j + 1,
                               SHARED, GO_SMS)
        rows = st.mod._kernel_kwargs["cumulative_local_expert_recv_stats"].numel()
        st.go = {"keep": buf, "ctl": buf[:rows], "said": (said, said + 64, j + 1, GO_PAIRS)}
        n += 1
    _LOG(f"K31_MM_GO: MegaMoE by words in {n} layers (staged experts last; {GO_SMS} stager blocks"
         f"{' in pairs' if GO_PAIRS else ''})")


def _hq_call(moe, h, side, box):
    """K31_HQ: the merged kernel and what hangs on it for a lean decode call -> (its latent rows, the routing weights,
    ids), or None: nothing launched, the call runs as before. box gets the shared half's rows and event."""
    ls, st = _LS[0], getattr(moe.experts, "_k31", None)
    T = h.shape[0]
    if ls is None or st is None or not NOPREP or not _nop().FRONT or not 1 <= T <= 8 or MODE != "staged" or DEFER or \
            _SPLIT["sub"] or _SPLIT["call"] or _JT["on"] or not _ls_half(moe, h) or _VS.ROUTE or _VS.ROUTE_REC or \
            _VS.SHARED_OFF or not (_RCAP[0] is None and _RPRI[0] is None and _RRES[0] is None):
        return None
    wr, i8 = getattr(moe.gate, "_k31_hq", None), getattr(moe.routed_expert_down_proj, "_k31_i8", None)
    hf = ls.hq_half(moe.shared_experts)
    if wr is None or hf is None or i8 is None or i8[1] != 3584 or i8[0].K != 7168 or i8[0].spw != 4:
        return None
    if st.band_map is not None and getattr(st, "band_ok", True) and _front_band(st, T) is None:
        return None                                      # (a call with a band whose plan the front does not make)
    if not _nop().begin(moe, h, True, SLOTS):
        return None
    if not _nop().front_ready(moe):
        _nop().drop()
        return None
    from . import hq
    main = torch.cuda.current_stream()
    if _HQC.get("aux") is None:                          # (K31_SIDE_PRIO: the front, the stager and the send at priority -1)
        _HQC["aux"] = _small_stream(main.device)
    aux = _HQC["aux"]
    x = h.contiguous()
    ev0, ev1, fev = hq.marked(st.idx), torch.cuda.Event(), torch.cuda.Event()
    if ev0 is None:
        ev0 = torch.cuda.Event()
        ev0.record(main)                                 # h is ready
    xq, xsf = _nop()._CALL["views"][:2]
    ka = ls.hq_args(st.idx)
    acc, y, act = hq.launch(x, wr, i8[0], hf, xq, xsf, early=HQ_CHAIN or HQ_LATE and UP_AHEAD, **ka)
    ev1.record(main)
    box["out"], box["half"], box["hq"], box["ev"] = None, True, True, torch.cuda.Event()   # (out: the down's rows)
    if HQ_DOWN:                                          # the down next, its one predecessor the merged kernel
        box["out"], _ = ls.half_down(hf, st.idx, act, late=2)
        box["ev"].record(main)
    aux.wait_event(ev0)
    done = _front_word(ls, st, T)
    with torch.cuda.stream(aux):                         # the routing front beside it
        r = _nop().front(moe, None, mine=ls.mine[ls.j[st.idx]], psrc=_RESP.PLAN, band=_front_band(st, T),
                         done=done, acc=(acc, hq.layout()), stamps=ls.stamp_row(st.idx), early=_early_of(done))
        if r is None:
            raise RuntimeError("K31_HQ: the routing front did not take a call it was ready for")
        fev.record(aux)
    _nop().x_done()

    def down(on):                                        # the half's down, which sends its rows, on a stream
        ahead = late and on is not side                  # (K31_HQ_LATE: on the forward's, see there)
        with torch.cuda.stream(on):
            box["out"], done = ls.half_down(hf, st.idx, act, late=ahead)
            if ahead:
                box["s_done"] = done
            else:
                box["ev"].record(on)
    late = HQ_LATE and UP_AHEAD
    if not late and not HQ_DOWN:
        side.wait_event(ev1)
        down(side)
    ls.hq_done(st.idx, x, ev1)
    _HQC.update(idx=st.idx, T=T, ev=fev, stream=aux, word=ka["words"][0], keep=(x, act, y), side=side,
                late=down if late else None, down=HQ_DOWN, done=done if HQ_CHAIN else None,
                go=getattr(st, "go", None) if MM_GO and done is not None else None)
    _LD["ev"] = _LD["stream"] = None
    return y, r[0], r[1]


def _hq_take(idx: int, T: int):
    """The experts' forward of a call _hq_call launched (its _HQC), else None."""
    if _HQC["idx"] != idx or _HQC["T"] != T:
        return None
    _HQC["idx"] = -1
    return _HQC


def _served(st, band_on: bool):
    """The send's per-pick served flags for the cut-mean (K31_BAND_SERVED, fused send only), else None."""
    if not (band_on and BAND_SERVED and _BAND.get("fused") is not None):
        return None
    return getattr(st, "band_served", None)


def _fin_mean(st, T: int, rows, ids, w, band_on: bool, wing, cnt):
    """K31_FIN_MEAN: the operands of the finish's own mean sum for a lockstep call that will be finished ahead
    (K31_LS_UP_AHEAD; a call that then is not runs cut_mean_pre late), or None."""
    fz = _BAND.get("fused")
    if not FIN_MEAN or wing is not None or cnt is not None or _UPA["ev"] is None or _LS[0] is None or not _LSK.LEAN or \
            not _LS[0].lean_call(T, _SPLIT["call"]) or not fz.has_ls or not fz.fin_rows or not fz.has_fin_mean:
        return None
    sv = _served(st, band_on)
    bm = st.band_map if sv is None and band_on else None
    if not all(t.dtype == torch.int32 and t.is_contiguous() and tuple(t.shape) == (T, 16) for t in (rows, ids)) or \
            w.dtype != torch.float32 or not w.is_contiguous() or st.cut_mean.dtype != torch.bfloat16 or \
            tuple(st.cut_mean.shape) != (896, 3584) or not st.cut_mean.is_contiguous() or \
            (sv is not None and sv.dtype != torch.int32) or (bm is not None and bm.dtype != torch.int32):
        return None
    return rows, ids, w, sv, bm, st.cut_mean


def _send_mean(st, T: int, rows, ids, w, band_on: bool):
    """K31_FIN_WORD: the operands of the send's mean sum of the cut picks (cut_mean_pre's), or None."""
    if _served(st, band_on) is None or any(t.dtype != torch.int32 or not t.is_contiguous() or tuple(t.shape) != (T, 16)
                                           for t in (rows, ids)) or \
            w.dtype != torch.float32 or not w.is_contiguous() or st.cut_mean.dtype != torch.bfloat16 or \
            tuple(st.cut_mean.shape) != (896, 3584) or not st.cut_mean.is_contiguous() or \
            st.msum.dtype != torch.float32 or not st.msum[:T].is_contiguous() or st.msum.shape[1] != 3584:
        return None
    return rows, st.cut_mean, st.msum


def _band_send(st, x, topk_ids, topk_weights, hinted: bool = False, served=False, front=None, mean=None) -> None:
    """Before the call's staging and MegaMoE: its band work list and MXFP8 rows into the mailbox. hinted: the plan /
    hint kernel has already written the served flags and stats (K31_BAND_HINT). served: another buffer for the
    call's served flags than the layer's (K31_DECODE_JOINT=2: one per block; None = no flags). front: the routing
    front's word (noprep.said) that orders the send behind it (K31_BAND_SEND_AUX). mean (with front): _send_mean's."""
    from . import band
    gb = _BAND["gb"]
    fz = _BAND.get("fused")
    if fz is not None:
        sv = getattr(st, "band_served", None) if served is False else served
        fz.qsend((topk_ids if topk_ids.dtype == torch.int32 else topk_ids.int()).contiguous(),
                 (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous(),
                 st.row_map, st.band_map, x.contiguous(), None if hinted else st.band_stats, st.idx,
                 cap=getattr(st, "band_cap", None), served=None if hinted else sv,
                 front=band._FrontWait(*front) if front is not None else None, mean=mean)
        return
    band.plan(topk_ids, topk_weights, st.row_map, st.band_map, st.band_call, st.band_stats)
    band.quant(x.contiguous(), gb.xq, gb.xs)
    gb.send(st.band_args)


def _ls_half(moe, h) -> bool:
    """K31_LS_SHARED_HALF: whether this MoE call computes one shared expert of two (a lean call whose receiver will be
    the staged up-projection: the conditions moe_shared_side's lean branch checks, decided before the side stream
    forks; both stations decide alike)."""
    ls = _ls()
    if ls is None or not _LSK.SHARED_HALF or moe.experts._k31 is None or (_LT[0] is not None and not _LT[0].fused):
        return False
    rot = getattr(moe, "routed_output_transform", None)
    i8 = getattr(getattr(rot, "up_proj", None), "_k31_i8", None) if rot is not None else None
    return i8 is not None and getattr(rot, "norm", None) is not None and ls.lean_call(h.shape[0], _SPLIT["call"])


def _band_finish(st, out, msum=None, rstd=None, eps=0.0, ls=None, ahead=False, mean=None, send_word=False) -> None:
    """After MegaMoE: the band's result rows (if they came in time) into the routed latent sum out [T, 3584]; with
    msum / rstd (K31_TAIL1, v4): the cut picks' mean sum too, and the RMSNorm statistic of the result. ls
    (K31_LS_LEAN): the finished rows also go into the lockstep's send slot and the finish rings its doorbell."""
    gb = _BAND["gb"]
    fz = _BAND.get("fused")
    if fz is not None and out.is_contiguous() and out.dtype == torch.bfloat16:
        fz.finish(out, msum=msum, rstd=rstd, eps=eps, ls=ls, ahead=ahead, mean=mean, send_word=send_word)
        return
    if ls is not None:
        raise RuntimeError("K31_LS_LEAN: a lean call without the fused finish")
    assert msum is None and rstd is None
    T = out.shape[0]
    gb.dst[:T].zero_()
    gb.finish(st.band_args)
    out.add_(gb.dst[:T])


def _band_eager(st, x, topk_ids, topk_weights, y) -> None:
    """A prompt chunk: the band's picks in calls of 8 rows and 16 experts each, one after another, into y."""
    from . import band
    gb = _BAND["gb"]
    call, a = _BAND["eager_call"], _BAND["eager_args"]
    T = x.shape[0]
    for r0 in range(0, T, band.MAXT):
        r1 = min(T, r0 + band.MAXT)
        xc = x[r0:r1].contiguous()
        band.quant(xc, gb.xq, gb.xs)
        for base in range(0, 16 * band.MAXT, band.MAXE):
            tmp = st.band_stats if base == 0 else torch.zeros(3, dtype=torch.int32, device=x.device)
            band.plan(topk_ids[r0:r1].contiguous(), topk_weights[r0:r1].contiguous(), st.row_map, st.band_map,
                      call, tmp, base)
            if base:                      # picks the first call counted as past its 16 experts, served by this one
                st.band_stats[0] += tmp[0]
                st.band_stats[1] -= tmp[0]
            if int(call[0]) == 0:
                break
            gb.dst[:r1 - r0].zero_()
            gb.send(a)
            gb.finish(a)
            y[r0:r1].add_(gb.dst[:r1 - r0])


# ------------------------------------------------------------------------------------------------- install
# One MegaMoE symmetric buffer for every layer. vLLM keys its cached buffer by the module's expert count; with per-layer
# rows (K31_HBM_MAP) each distinct count would get its own 156-320 MiB buffer (R1, 11-18: ~60 of them, out of memory
# at the first 512-row forward). The buffer for the largest count is allocated once and every other count gets a
# DeepGEMM SymmBuffer view on the same memory (`base=`). Safe across counts: the kernel's persistent state (grid and
# barrier counters, per-expert send / receive counts, ring signals) is the fixed-layout MegaMoESignals struct at the
# buffer's start, and each launch zeroes the counters it used before it exits ("clean blocks" in
# sm100_fp8_fp4_mega_moe.cuh); the count-dependent regions after it are written before they are read in every launch.
_SYMM: dict = {"emax": 0, "views": {}}


def _get_symm_buffer(self):
    E, emax = int(self.num_experts), int(_SYMM["emax"])
    if emax <= 0 or E >= emax or self.weight_format.uses_nvfp4_api:
        return _orig["symm"](self)
    key = (E, self.max_num_tokens, self.top_k, self.hidden_size, self.intermediate_size, self.num_shared_experts,
           self.weight_format.mma_type, self.activation.name, torch.accelerator.current_device_index())
    sb = _SYMM["views"].get(key)
    if sb is None:
        self.num_experts = emax
        try:
            base = _orig["symm"](self)                     # vLLM's cached buffer for the largest count
        finally:
            self.num_experts = E
        from vllm.utils.deep_gemm import _import_deep_gemm
        mega = importlib.import_module(_import_deep_gemm().__name__ + ".mega")
        sb = mega.SymmBuffer(base.group, E, self.max_num_tokens, self.top_k, self.hidden_size,
                             self.intermediate_size, self.num_shared_experts,
                             mma_type=self.weight_format.mma_type, activation=self.activation.name, base=base)
        _SYMM["views"][key] = sb
        if len(_SYMM["views"]) == 1:
            _LOG(f"MegaMoE symmetric buffer: one {base.buffer.nbytes / 2**20:.0f} MiB buffer (sized for {emax} experts) "
                 f"shared by every layer's expert count")
    return sb


def _patch_moe(module) -> None:
    cls = module.DeepGemmMegaMoEExperts
    if getattr(cls, "_k31", False):
        return
    _orig["init"], _orig["forward"] = cls.__init__, cls.forward
    from . import rowslice                       # K31_MEGAMOE_ROWS: calls of more rows in row slices (else unchanged)
    _orig["forward"] = rowslice.megamoe_forward(_orig["forward"])
    cls.__init__, cls.forward = _init, _forward
    if hasattr(cls, "get_symm_buffer"):
        _orig["symm"] = cls.get_symm_buffer
        cls.get_symm_buffer = _get_symm_buffer
    cls._k31 = True


MEM_REPORT = os.environ.get("K31_MEM_REPORT", "0") == "1"
_MEMR = [False]                     # K31_MEM_REPLAYS: reported for this switch-on
# K31_MEM_PEAK=<rows> at start-up: hooks for the memory peaks of steps of >= <rows> tokens (mempeak.py; the threshold
# is then a runtime flag)
MEM_PEAK = os.environ.get("K31_MEM_PEAK", "0") not in ("", "0")


def _mem_report(tag: str) -> None:
    free, total = torch.cuda.mem_get_info()
    alloc, res = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    used = total - free
    g = 2 ** 30
    _LOG(f"memory {tag}: used {used / g:.2f} GiB of {total / g:.2f} (free {free / g:.2f}); torch allocated "
         f"{alloc / g:.2f}, reserved {res / g:.2f} (cached {(res - alloc) / g:.2f}); outside torch {(used - res) / g:.2f}")
    if os.environ.get("K31_MEM_SNAPSHOT", "0") == "1":   # where the cached part sits (memgraphs.py)
        try:                                             # a measurement must not stop a start
            from . import memgraphs
            memgraphs.report(tag)
        except Exception as ex:                          # noqa: BLE001
            _LOG(f"memory snapshot {tag}: failed ({type(ex).__name__}: {ex})")


def _bind_vstub(runner) -> None:
    """K31_V_* (vstub.py, timing only): the replayed picks (a4), the proposer's wrapper (a6), checks; one log line.
    Runs in the server's worker only (not in every Python process of the container, which all load the hook)."""
    _VS.guard()                                  # refused on port 8113 / a host other than 127.0.0.1 (k31.sh refuses first)
    dev = torch.device("cuda", torch.cuda.current_device())
    if (_VS.ROUTE or _VS.ROUTE_REC) and (MODE != "staged" or NOPREP or SHARED_SIDE_MODE != 3):
        raise RuntimeError("K31_V_ROUTE / K31_V_ROUTE_REC need K31_MODE=staged and K31_SHARED_SIDE=3 without "
                           "K31_MEGAMOE_NOPREP")
    if _VS.ROUTE and _VS.ROUTE_REC:
        raise RuntimeError("K31_V_ROUTE and K31_V_ROUTE_REC exclude each other")
    if _VS.ROUTE:
        _VS.load_route(_VS.ROUTE, set(LAYERS), dev)
    if _VS.ROUTE_REC:
        _VS.rec_bind(sorted(LAYERS), dev, _rows_per_request(runner))
    if _VS.OWNER_KEEP:
        n = _VS.owner_bind(sorted(LAYERS), dev)
        _LOG(f"K31_V_OWNER_KEEP={_VS.OWNER_KEEP:g} (timing only): decode-size MoE calls keep the picks of {n} of "
             f"{896 * len(LAYERS)} experts (a fixed hash of layer and expert); the others are dropped before the plan")
    if _VS.SHARED_HALF:
        _VS.shared_half_bind(dev)
        _LOG("K31_V_SHARED_HALF (timing only): the shared experts as one of two (gate / up: the layer's CUTLASS FP8 "
             "on half its rows; down: W8A16 [7168 x 3072]" + (" on Marlin" if _VS._SH["sets"][0][1] is None else "")
             + ", random values)")
    if _VS.XWAIT:
        n = _VS.wrap_xwait_attn(runner.model)
        _LOG(f"K31_V_XWAIT={','.join(map(str, _VS.XWAIT))} ns (timing only): a spin after the attention of {n} KDA "
             f"layers and before the latent norm of every MoE layer (one warp on the global timer)")
    if _VS.FP8_EXCH:
        n = _VS.wrap_fp8_exch(runner.model)
        _LOG(f"K31_V_FP8_EXCH (test only, numerics): outputs rounded through the wire format ({_VS.EXCH_FMT}, groups "
             f"of {_VS.EXCH_GROUP}{', decode-size calls only' if _VS.EXCH_DECODE else ''}): {n['attn']} attention "
             f"output projections, {n['moe']} MoE blocks" + (", the routed latent sum of every MoE layer (moe_shared_side)"
                                                            if "lat" in _VS.FP8_EXCH else ""))
        if "lat" in _VS.FP8_EXCH and not SHARED_SIDE:
            raise RuntimeError("K31_V_FP8_EXCH=lat needs K31_SHARED_SIDE (moe_shared_side is where it acts)")
        if ("attn" in _VS.FP8_EXCH and not n["attn"]) or ("moe" in _VS.FP8_EXCH and not n["moe"]):
            raise RuntimeError(f"K31_V_FP8_EXCH={','.join(sorted(_VS.FP8_EXCH))}: found {n}")
    if _VS.DRAFTS:
        spec = getattr(runner, "speculator", None)
        if spec is None:
            raise RuntimeError("K31_V_DRAFTS: the runner has no speculator (no drafts configured)")
        _VS.wrap_proposer(spec)
    if _VS.SHARED_OFF and not SHARED_SIDE:
        raise RuntimeError("K31_V_SHARED_OFF needs K31_SHARED_SIDE (the shared experts' fork is where it acts)")
    if _VS.ATTN65 and (_VS._IN["n"], _VS._IN["o"]) != (69, 93):   # K3.1: 69 KDA layers, 93 attention layers
        raise RuntimeError(f"K31_V_ATTN65: {_VS._IN['n']} in_proj and {_VS._IN['o']} o_proj layers took the switch, not "
                           f"69 and 93 (K31_DENSE_FMT must give in_proj_qkvgfab mxfp4dg and self_attn.o_proj w8i)")
    if _VS.ATTN65 and _VS._IN["n"]:              # which way DeepGEMM takes the 65% in_proj GEMM, decided here (eager)
        lin = next(m for m in runner.model.modules() if getattr(m, "_k31_v65", None) == "in")
        _VS._probe(lin, torch.zeros((5, lin._k31_dg4[0].shape[1] * 2), dtype=torch.bfloat16, device=dev))
    _LOG(f"TEST SERVER ({', '.join(_VS.names())})" + (f": timing only, this server's outputs are wrong; in_proj "
         f"layers {_VS._IN['n']}, o_proj layers {_VS._IN['o']}" if _VS.WRONG else ": outputs as without it"))


def config_guard() -> None:
    """The lockstep's and the modes' refusals the settings alone decide (_patch_runner's step before it connects to the
    peer; k31_engine/startguard.py runs it without a GPU)."""
    if _DMODE.ON and not _LSK.on():
        raise RuntimeError("K31_DUO_MODES=1 needs K31_LS (the two modes are the lockstep and one station alone)")
    from . import lsadmit as _lsa
    if _lsa.ON != _DMODE.ON:
        raise RuntimeError("K31_DUO_MODES=1 and K31_LS_ADMIT=1 go together (the modes' watch is in the scheduler's "
                           "hooks, the admission's forward counter in the modes)")
    if _LSK.on():
        _VS.guard_duo()
        if not SHARED_SIDE:
            raise RuntimeError("K31_LS needs K31_SHARED_SIDE (moe_shared_side is where the exchange runs)")
        if _DUO.SHARED:
            raise RuntimeError("K31_LS and K31_DUO_SHARED are two different duos: one of them")
        if DECODE_JOINT and not _DMODE.ON and not LS_JOINT:   # (K31_DUO_MODES: HOME runs it; LOCK one request)
            raise RuntimeError("K31_LS: the joint decode path needs K31_LS_JOINT=1 (its exchange), or "
                               "K31_DECODE_JOINT=0 (several requests' blocks then go one by one, each exchanged)")
        if _VS.ANY:
            raise RuntimeError("K31_LS with timing-only switches (vstub.py): one of them")
    elif _VSP.ON:
        raise RuntimeError("K31_LS_VSPLIT needs K31_LS (the lockstep's step counter tags its messages)")


def _patch_runner(module) -> None:
    cls = module.GPUModelRunner
    if getattr(cls, "_k31", False):
        return
    if DRAFT_FULL_KV:
        orig_spec = cls.get_kv_cache_spec

        def get_kv_cache_spec(self):
            from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec, replace_as
            specs = orig_spec(self)
            names = set(getattr(getattr(self, "speculator", None), "draft_attn_layer_names", ()) or ()) & specs.keys()
            n = 0
            for name in names:
                if isinstance(specs[name], SlidingWindowSpec):
                    specs[name] = replace_as(specs[name], FullAttentionSpec, drop=("extra_retained_tokens",))
                    n += 1
            _LOG(f"K31_DRAFT_FULL_KV: {n} of the drafter's {len(names)} attention layers given to the KV manager as "
                 f"full attention (fine-grained prefix-cache hits stay on)")
            return specs
        cls.get_kv_cache_spec = get_kv_cache_spec
    orig = cls.load_model

    def load_model(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        from . import inprojfile                 # K31_INPROJ_DIR: every layer of its folder used, or the start stops
        inprojfile.finish(_LOG)
        _bind(self)
        if DSA_FUSED:                            # per-instance forwards on the target's DSA layers (dsa_fused.py)
            from . import dsa_fused
            dsa_fused.bind(self.model, _LOG)
        from . import prows                      # K31_PROMPT_ROWS_SPLIT: a prompt piece's attention by rows (after
        if prows.KINDS:                          # dsa_fused's forwards: the split path wraps them)
            if not _LSK.on():
                raise RuntimeError("K31_PROMPT_ROWS_SPLIT needs the lockstep (K31_LS): its rows cross to the other "
                                   "station")
            prows.bind(self.model, _ls, _LOG)
        if FORCE_DRAFTS:                         # the module the live runner class comes from (vLLM's GPU runner v2)
            import importlib
            _patch_combine(importlib.import_module(type(self).__module__))
        spec = getattr(self, "speculator", None)
        if (DRAFT_W8 or DRAFT_W8_HEAD or MARKOV_I8) and spec is not None and \
                isinstance(getattr(spec, "model", None), torch.nn.Module):
            _draft_w8(spec.model)
        if DRAFT_TOPP or DRAFT_ARGMAX:
            if DRAFT_TOPP and DRAFT_ARGMAX:
                raise RuntimeError("K31: K31_DRAFT_TOPP=1 and K31_DRAFT_ARGMAX=1 exclude each other; set one")
            from . import drafttopp
            drafttopp.bind(self, argmax=DRAFT_ARGMAX, forced=FORCE_DRAFTS, log=_LOG)
        if os.environ.get("K31_MARKOV_FUSE", "0") == "1" and spec is not None:   # round 7, item 3 (markovfuse.py)
            from . import markovfuse
            try:
                markovfuse.bind(spec, _LOG)          # before any capture: the check syncs
            except Exception as e:                   # noqa: BLE001 (vLLM's loop serves)
                markovfuse._S.update(ok=False, why=f"{type(e).__name__}: {e}")
                _LOG(f"K31_MARKOV_FUSE: off (bind failed: {type(e).__name__}: {str(e)[:200]})")
        if any(os.environ.get(k, "0") == "1" for k in ("K31_DRAFT_QKFUSE", "K31_DRAFT_ACT", "K31_SITU_WIDE")):
            from . import draftattn                  # docs/draft-attention.md: small kernels of the drafter's layers
            draftattn.bind(self)
        if os.environ.get("K31_DRAFT_ATTN", "0") == "1":   # docs/draft-lin.md, "The attention"
            from . import draftatt
            draftatt.bind(self)
        if os.environ.get("K31_DRAFT_LIN", "0") == "1":    # docs/draft-lin.md (after the int8 copies and draftattn)
            from . import draftlin
            draftlin.bind(self)
        if os.environ.get("K31_DRAFT_CAND", "0") not in ("", "0"):   # docs/draft-candidates.md (after the top-p's bind)
            from . import draftcand
            draftcand.bind(self)
        if os.environ.get("K31_ACC_LEDGER", ""):    # round 7, item 5: the acceptance ledger (ledger.py)
            from . import ledger
            smp = getattr(self, "sampler", None)
            if ledger.install(_LOG) and smp is not None and hasattr(smp, "add_request") and \
                    not getattr(smp.add_request, "_k31_ledger", False):
                orig_add = smp.add_request

                def add_request(req_index, sampling_params, *a, _orig=orig_add, **kw):
                    out = _orig(req_index, sampling_params, *a, **kw)
                    ledger.note_request(int(req_index), sampling_params)
                    return out
                add_request._k31_ledger = True
                smp.add_request = add_request
        from . import residency as _rsd
        if _rsd.RES_STREAM_DRAFT and spec is not None and not getattr(spec.propose, "_k31_nojoin", False):
            # K31_RES_STREAM=2: the drafter's replays do not wait for the residency's tick (it reads no expert row
            # or map); the target's next forward does
            orig_propose = spec.propose

            def propose(*a, _orig=orig_propose, **kw):
                _rsd._NOJOIN[0] = True
                try:
                    return _orig(*a, **kw)
                finally:
                    _rsd._NOJOIN[0] = False
            propose._k31_nojoin = True
            spec.propose = propose
            _LOG("K31_RES_STREAM=2: the residency's merges and extracts run beside the head, the sampler and the "
                 "drafter; only the target's next forward waits for them")
        for name, m in self.model.named_modules():   # the target's BF16 LM head, for force.py's hidden-state references
            if type(m).__name__ == "ParallelLMHead" and "draft" not in name and "mtp" not in name:
                LM_HEAD[0] = m.weight
                _LOG(f"LM head for exact-KL references: {name} {tuple(m.weight.shape)} {m.weight.dtype}")
                if HEAD_W8:
                    _head_w8(m)
                if _VS.HEAD_HALF:                    # K31_V_HEAD_HALF (timing only)
                    _VS.wrap_head(m, _DRAFT_HEAD)
                break
        if os.environ.get("K31_H2D_KERNEL", "0") == "1":    # docs/small-copies.md: small uploads past the copy engine
            from . import h2dk
            h2dk.bind(self)
        if os.environ.get("K31_VERIFY1", "0") not in ("", "0"):   # docs/verifier.md (before ctxearly wraps the same call)
            from . import verify1
            verify1.bind(self)
        if os.environ.get("K31_PREP_SIDE", "0") == "1":     # docs/between-streams.md: plain steps' input preparation, and
            from . import prepside                          # the drafter's context projection, off the critical path
            prepside.bind(self)
        if os.environ.get("K31_DRAFT_CTX_EARLY", "0") not in ("", "0"):
            from . import ctxearly
            ctxearly.bind(self)
        if os.environ.get("K31_DRAFT_FEW", "0") not in ("", "0"):   # docs/between-many.md (around every other wrapper of
            from . import draftfew                          # the step's sampling and drafting)
            draftfew.bind(self)
        if os.environ.get("K31_COPY", "0") not in ("", "0"):      # docs/copy-drafts.md: copy drafts (the drafter's propose,
            from . import copydraft                         # wrapped last: the copies replace its drafts)
            copydraft.bind(self)
        if os.environ.get("K31_CRUMBS", "0") == "1":        # which kernel the GPU was at when a step failed
            from . import crumbs
            crumbs.bind(self)
        if _VS.ANY:
            _bind_vstub(self)
        if _DUO.SHARED:                          # K31_DUO_SHARED (test only): connect to B before any graph captures
            _VS.guard_duo()
            if not SHARED_SIDE:
                raise RuntimeError("K31_DUO_SHARED needs K31_SHARED_SIDE (the shared experts' fork is where it acts)")
            _DUO.setup(torch.device("cuda", torch.cuda.current_device()))
            if _DUO.WING:                        # B's experts start as none of this station's rows or band records;
                # the residency may move some in later (promotions, band feed): request 2 then leaves those to A
                d, bad, staged = _DUO.get(), [], 0
                for idx, st in LAYERS.items():
                    pm = d.pmap.get(idx)
                    if pm is None:
                        continue
                    peer = set(torch.nonzero(pm >= 0).flatten().tolist())
                    if peer & (set(st.hbm) | set(getattr(st, "band", []) or [])):
                        bad.append(idx)
                    # wing calls stage from the bank as the layer's policy says, B's experts excepted (B computes
                    # them; the prompt path's calls keep the full bank map); the residency keeps the copy in step
                    st.bank_map_wing = torch.where(pm.to(st.bank_map.device) >= 0, -1, st.bank_map).to(torch.int32)
                    staged += int(getattr(st, "strong", 0) > 0)
                if _RES:
                    _RES[0].set_wing({idx: (d.pmap[idx] >= 0).cpu().numpy() for idx in d.pmap})
                if bad:
                    raise RuntimeError(f"K31_DUO_WING: B's map overlaps this station's resident rows or RTX band in "
                                       f"layers {bad[:8]}: use the wing's rank file (duo/wing.py --engine-out)")
                _LOG(f"K31_DUO_WING: {len(d.pmap)} layers with B's experts; {staged} of them stage their other missing "
                     f"experts from the bank in wing calls (B's experts never); residency promotion {PROMOTE:g}, "
                     f"bank refill {BANK_PROMOTE:g} (request 2 leaves B the map's experts A does not hold)")
        config_guard()                           # (the settings' refusals; k31_engine/startguard.py runs them too)
        if _LSK.on() and not _DMODE.ON and os.environ.get("K31_LS_HARNESS", "0") != "1":   # (1.9.1 hardening, the
            # failover audit: the watch is every give-up's net; K31_LS_HARNESS=1: a measurement window's harness is)
            _LOG("WARNING K31_LS without K31_DUO_MODES=1 and K31_LS_ADMIT=1 (duo.env sets both): a station that gives "
                 "up waiting for its peer goes on alone with its own part, and nothing stops the two stations from "
                 "serving results that differ (the late tier refuses to start this way)")
        if _LSK.on():                            # K31_LS: connect to the peer before any graph captures
            _LS[0] = _LSK.LockStep(sorted(LAYERS), torch.device("cuda", torch.cuda.current_device()))
            if _LT[0] is not None and hasattr(_LT[0], "attach"):   # K31_LATE: the lockstep's form (latetier.LsTier)
                _LT[0].attach(_LS[0], _ls)
            if HQ or SEND_AUX:
                _bind_words(_LS[0])
            if MM_GO:
                _bind_go(_LS[0])
            if _LSK.KDA_HEADS:
                from . import kdaheads
                kdaheads.bind(_LS[0])
            if _LSK.STAMPS and MODE != "hbm":   # round 9 stage 0: each call's own picks by tier on the stamped forwards
                from . import unitk as _uk       # (unitk and the cut-mean write it; the lockstep's snapshots carry it)
                _LS[0].counts = torch.zeros((len(LAYERS) * _LSK.CALLS, len(_uk.CNT_COLS) + 1), dtype=torch.int64,
                                            device=torch.device("cuda", torch.cuda.current_device()))
                _CNT["step"] = torch.zeros(len(LAYERS) * _LSK.CALLS, dtype=torch.int64, device=_LS[0].counts.device)
                _LOG(f"K31_LS stage 0 counts: {len(LAYERS) * _LSK.CALLS} rows of {_uk.CNT_COLS} + the sequence, on "
                     f"forwards with step & {_LSK.STAMP_MASK} == 0")
            if _RES:                             # the residency never brings the peer's experts in
                import numpy as _np
                _RES[0].skip = _np.ascontiguousarray(_LS[0].own.table != _LS[0].me)
                _LOG(f"K31_LS: this station's residency skips the peer's {int(_RES[0].skip.sum())} experts "
                     f"(promotions, band feed, bank refills)")
                if _RESP.PLAN:                   # K31_RES_PLAN: one replicated plan of both universes' exact tier
                    from . import unitk as _uk
                    if not _uk.SCORE_INT or not os.environ.get("K31_ACCEPTED", "0") == "1":
                        raise RuntimeError("K31_RES_PLAN needs K31_SCORE_INT=1 and K31_ACCEPTED=1 (integer scores "
                                           "from the accepted picks)")
                    if (NOPREP and not (_nop().UNITK or _nop().FRONT)) or DEFER:
                        raise RuntimeError("K31_RES_PLAN: K31_MEGAMOE_NOPREP's own planner (without K31_NOPREP_FRONT "
                                           "or K31_NOPREP_UNITK) and K31_DEFER's ring read or write the scores as "
                                           "floats: not with the plan")
                    _RES[0].bind_plan(_LS[0].own, _LS[0].me, _LS[0].owner_cks)
                    _RES[0].plan_set = getattr(_LS[0], "set_plan", None)
                    if _RES[0].plan_set is None:
                        _LOG("K31_RES_PLAN: this lockstep has no set_plan: the plan hash is kept but not compared")
            if _VSP.ON:                          # K31_LS_VSPLIT: the sampling step's head by vocabulary halves
                i8 = None
                if HEAD_W8 or _VSP.DRAFT:            # the int8 copy of the head (K31_DRAFT_W8_HEAD, K31_W8I_DRAFT)
                    from . import w8i
                    lm = getattr(self.model, "language_model", self.model)
                    i8 = (getattr(lm.lm_head, "_k31_w8h", None) or (None,))[0]
                    if not isinstance(i8, w8i.I8W):
                        raise RuntimeError("K31_LS_VSPLIT with K31_HEAD_W8 or K31_LS_VSPLIT_DRAFT reads the head's int8 "
                                           "copy: needs K31_DRAFT_W8_HEAD=1 K31_W8I_DRAFT=1")
                _VSPL[0] = _VSP.VSplit(_LS[0], self, i8=i8 if HEAD_W8 else None)
                if _VSP.DRAFT:
                    _VSPL[0].bind_draft(spec.model, i8)
                if _VSP.MLP0:                        # K31_LS_MLP0: the dense layer's MLP by halves (docs/mlp0.md)
                    from . import mlp0
                    mlp0.bind(self.model, _VSPL[0])
                if _VSP.DRAFT_MLP:                   # K31_LS_DRAFT_MLP: the drafter's MLPs likewise
                    from . import mlp0
                    mlp0.bind_draft(spec.model, _VSPL[0])
        if os.environ.get("K31_LEAN_ENDS", "0") == "1":      # docs/lean-ends.md (after vsplit wraps runner.sample)
            from . import leanends
            leanends.bind(self)
        if os.environ.get("K31_COMMIT_SPLIT", "0") not in ("", "0"):  # docs/between-many.md: the KDA commit beside the forward
            from . import commitsplit
            commitsplit.bind(self)
        if any(os.environ.get(k, "0") == "1" for k in ("K31_DRAFT_W8_ONLY", "K31_EMBED_HOST", "K31_HEAD_W8_ONLY")):
            from . import hbmfree                # after everything that copies weights (docs/between-many.md, "Memory")
            hbmfree.bind(self)
        if _RESP.PLAN and not _LSK.on():         # K31_RES_PLAN without a peer: only as a one-station test
            if os.environ.get("K31_RES_PLAN_SOLO", "0") != "1" or not _RES:
                raise RuntimeError("K31_RES_PLAN needs K31_LS (both stations plan; K31_RES_PLAN_SOLO=1: a one-station "
                                   "test of the plan's engine path)")
            from . import unitk as _uk
            if not _uk.SCORE_INT or os.environ.get("K31_ACCEPTED", "0") != "1" or DEFER or \
                    (NOPREP and not (_nop().UNITK or _nop().FRONT)):
                raise RuntimeError("K31_RES_PLAN needs K31_SCORE_INT=1 and K31_ACCEPTED=1, not K31_DEFER, nor "
                                   "K31_MEGAMOE_NOPREP without K31_NOPREP_FRONT or K31_NOPREP_UNITK")
            # K31_RES_PLAN_SOLO=1 (test only): this station is universe A of a local owner table (split K31_LS_SPLIT,
            # K31_LS_RANKS) and serves every pick itself; it realizes A's plan and only plans the peers', as a lockstep
            # station would (peers' experts are never promoted here: their picks take the band, the bank or the mean).
            # Its rank file must list A's experts first in the shared order (rank-pass1-own-A.json)
            own = _LSK.build_owners(sorted(LAYERS))
            import numpy as _np
            _RES[0].skip = _np.ascontiguousarray(own.table != 0)
            _RES[0].bind_plan(own, 0, own.checksum())
            _LOG(f"K31_RES_PLAN_SOLO: a one-station test of the plan (universe A of {own.n_ranks}-rank owner table "
                 f"{own.checksum():016x}; peers' {int(_RES[0].skip.sum())} experts planned, never promoted here)")
        if MEM_PEAK:                             # K31_MEM_PEAK: per-step memory peaks of prompt chunks (mempeak.py)
            from . import mempeak
            mempeak.install(self.model)
        if MEM_REPORT:
            _mem_report("after load_model")
        return out

    cls.load_model = load_model
    # Graph capture waits for the residency's reader threads (a guard: the residency does not tick before vLLM's
    # start-up is over, _patch_worker). vLLM's kernel warm-up runs real execute_model steps right before
    # capture_model; promotions they started (1.2) were still reading on a slow drive, and a reader thread's CUDA calls
    # (event waits, copies on its stream) during a global-mode capture invalidate it (cudaErrorStreamCaptureInvalidated).
    orig_capture = getattr(cls, "capture_model", None)
    if orig_capture is not None:
        def capture_model(self, *a, **kw):
            from .residency import CAPTURE_DRAIN_S
            from . import dsa_fused
            if dsa_fused.UPSTREAM:                    # K31_DSA_UPSTREAM: its indexers, the KV cache bound, before capture
                spec = getattr(self, "speculative_config", None)
                dsa_fused.prepare(self.scheduler_config.max_num_seqs,
                                  getattr(spec, "num_speculative_tokens", 0) if spec is not None else 0, _LOG)
            held = _RES[0].hold if _RES else True
            if _RES and CAPTURE_DRAIN_S > 0:
                n, dt = _RES[0].drain()
                if n:
                    _LOG(f"graph capture: waited {1e3 * dt:.0f} ms for {n} reads from the model drive in flight")
            try:
                if _DMODE.ON and _LS[0] is not None:           # K31_DUO_MODES: HOME's graphs, then LOCK's
                    return _DMODE.DUO.capture(self, orig_capture, a, kw)
                return orig_capture(self, *a, **kw)
            finally:
                if _RES:
                    _RES[0].hold = held
        cls.capture_model = capture_model
    # K31_MEM_REPORT=1: GB300 memory at start-up milestones (after load_model, after the KV cache, after graph
    # capture): free (cudaMemGetInfo), torch allocated / reserved, and the rest (CUDA context, modules, graph pools,
    # allocations outside torch's caching allocator such as cuBLAS / DeepGEMM workspaces and registered buffers)
    if MEM_REPORT:
        for name in ("initialize_kv_cache", "capture_model"):
            f = getattr(cls, name, None)
            if f is None or getattr(f, "_k31_mem", False):
                continue

            def wrap(self, *a, _f=f, _n=name, **kw):
                out = _f(self, *a, **kw)
                _mem_report(f"after {_n}")
                return out
            wrap._k31_mem = True
            setattr(cls, name, wrap)
    # residency between steps (never waits for the GPU): after execute_model, which runs once per step in every mode
    # (with speculative decoding the V2 runner does the whole step there and rarely calls sample_tokens)
    orig_exec = cls.execute_model

    every = max(1, int(os.environ.get("K31_TICK_EVERY", "1")))   # tick every n-th step (credit keeps the rate)
    pend = [0]

    rewarm = os.environ.get("K31_REWARM", "0") == "1" and RING > 0 and DEFER
    eager = [False]
    _PEND = [None]                                               # K31_RES_PROMPT_PRICE (plast.PromptEnds)

    def _prompt_step(so) -> bool:
        """A request of this step brings more rows than a verify block: the end of a prompt, if it is short."""
        nst = getattr(so, "num_scheduled_tokens", None)
        try:
            per = list(nst.values()) if isinstance(nst, dict) else [int(v) for v in nst]
        except TypeError:
            return False
        return bool(per) and max(per) > _SPLIT["P"]

    def execute_model(self, *args, **kwargs):
        _LAST_STEP[0] = time.time()                              # K31_BAND_IDLE_S: before this step's set_mode
        if COMMIT_SIDE:                                         # K31_COMMIT_SIDE: the last step's postprocess is done
            from . import commitside                             # before this step reads or writes any of its state
            commitside.join()
        so = args[0] if args else kwargs.get("scheduler_output")
        ntok = getattr(so, "total_num_scheduled_tokens", 1) or 1
        # K31_RES_PLAN: the residency ticks once per forward (a step that scheduled tokens), the count the lockstep's
        # forward counter keeps on both stations alike; the `or 1` above makes an empty step count as a token
        forward = (getattr(so, "total_num_scheduled_tokens", 1) or 0) > 0
        if rewarm and _RES and eager[0] and ntok <= 16 and not _RES[0].hold:   # the first decode step after prompts
            t0 = time.time()
            n = _RES[0].rewarm()
            eager[0] = False
            if _RES[0].n_rewarm <= 3 or _RES[0].n_rewarm % 50 == 0:
                _LOG(f"re-warm {_RES[0].n_rewarm}: {n} ring records fetched ({1e3 * (time.time() - t0):.0f} ms host)")
        if ntok > 16:
            eager[0] = True
        _flags.refresh()                                         # runtime flags (flags.py) for this step
        if _DMODE.ON and forward:                                # K31_DUO_MODES: lockstep or home for this forward
            _DMODE.DUO.before_forward(so)
        if _LS[0] is not None:                                   # K31_LS: steps for its log (the counter that tags
            _LS[0].step(getattr(so, "total_num_scheduled_tokens", 1))   # the messages advances in the forward)
            if _LS[0].serving and _STEPS[0] % 2000 == 0:
                _LOG(_LS[0].line())
        if _VS.ROUTE_REC:
            _VS.maybe_dump(ntok)                                 # K31_V_ROUTE_DUMP / _DUMP_DIR (test only)
        if _DUO.SHARED and _DUO.get() is not None:
            _DUO.get().maybe_dump()                              # K31_DUO_DUMP (test only)
        if _BULK[0] is not None:                                 # park the band's service kernel for prompt steps
            _BULK[0].set_mode((ntok > BAND_BULK_MIN or ntok > 16 and _prompt_step(so)) and _flags.on("K31_BAND_BULK", "1"))
        if MEM_PEAK:
            from . import mempeak
            mempeak.step_begin(ntok)
        prof = None
        if _flags.on("K31_PROMPT_PROF"):                         # a prompt step's phases on the GPU's clock (pprof.py)
            from . import pprof as prof
            prof.step_begin(ntok)
        if DECODE_SPLIT:                                         # a decode-only step: no request brings more rows
            nst = getattr(so, "num_scheduled_tokens", None)      # than a verify block (eager calls split only then)
            try:
                per = list(nst.values()) if isinstance(nst, dict) else [int(v) for v in nst]
            except TypeError:
                per = []
            _SPLIT["decode"] = bool(per) and ntok <= SPLIT_MAX and max(per) <= _SPLIT["P"]
        if _ROWS[0]:                                             # K31_PROMPT_ROWS_SPLIT: this forward's decisions
            _ROWS[0].new_forward()                               # are made afresh (prows.py)
        if _RES and _RESP.PRICE_FILE and forward:                # K31_RES_PROMPT_PRICE: whether this forward leaves
            if _PEND[0] is None:                                 # fewer than K31_RES_PROMPT_ROWS rows of its prompt
                from . import plast                              # (the plan's last decision of a prompt keeps the
                _PEND[0] = plast.PromptEnds(_RESP.PROMPT_PLAN[0])   # rounds; plast.py), from the scheduler's output
                _RES[0].pend_src = _PEND[0]                      # (its counts in the residency's line)
            _RES[0].prompt_last = _PEND[0].update(so)
        _IN_EXEC[0] = True                                       # the prompt path may tick the residency (serving
        try:                                                     # steps only: never the start-up's profile run,
            out = orig_exec(self, *args, **kwargs)               # whose promotions would land during graph capture)
        finally:
            _IN_EXEC[0] = False
            _SPLIT["decode"] = False
            _LAST_STEP[0] = time.time()
        if _DMODE.ON and forward:
            _DMODE.DUO.after_forward(so)
        if MEM_PEAK:
            mempeak.step_end()
        if prof is not None:
            prof.step_end()
        # K31_PROMPT_EMPTY_CACHE=1 (runtime flag; off by default): after a prompt step torch's cached blocks go back
        # to the device, so the next step's peak holds only what that step needs (blocks cached for other step
        # shapes are not reused by it: 3-5 GiB stay reserved beside the peak allocation otherwise). Measurement
        # switch: the timer's line of the next step then shows the device's free memory at a peak without history.
        if ntok > 16 and _flags.on("K31_PROMPT_EMPTY_CACHE"):
            torch.cuda.empty_cache()
        # K31_MEM_REPLAYS=1 (runtime flag, with K31_MEM_SNAPSHOT=1 at start-up): once per switch-on, the replays per
        # captured graph so far and torch's memory snapshot now (memgraphs.py)
        if _flags.on("K31_MEM_REPLAYS") != _MEMR[0]:
            _MEMR[0] = not _MEMR[0]
            if _MEMR[0] and os.environ.get("K31_MEM_SNAPSHOT", "0") == "1":
                try:
                    from . import memgraphs
                    memgraphs.replays()
                    _mem_report("now")
                except Exception as ex:                          # noqa: BLE001
                    _LOG(f"memory snapshot: failed ({type(ex).__name__}: {ex})")
        _STEPS[0] += 1
        if JOINT_STAT and _STEPS[0] % 2000 == 0 and _JT.get("stat") is not None:
            n = [int(v) for v in _JT["stat"].tolist()]
            _LOG(f"decode joint stat after {_STEPS[0]} steps: {n[0]} joint calls of {n[1] / max(1, n[0]):.2f} blocks; "
                 f"records staged {n[2]} ({n[2] / max(1, n[1]):.2f} per block), {n[3]} of them "
                 f"({100.0 * n[3] / max(1, n[2]):.1f}%) staged by another block of the call too; MegaMoE rows read "
                 f"block by block {n[4]} ({n[4] / max(1, n[1]):.1f} per block), distinct per call {n[5]} "
                 f"({100.0 * n[5] / max(1, n[4]):.1f}%)")
        if _LT[0] is not None:
            _LT[0].tick()                                        # K31_LATE: its counters every K31_LATE_LOG_S
        if _RES and _RESP.PLAN:                                          # K31_RES_PLAN: one tick per forward
            if forward:
                _RES[0].tick(ntok)
        elif _RES:
            pend[0] += ntok                                              # promotion credit is per token
            if _STEPS[0] % every == 0:
                _RES[0].tick(pend[0])
                pend[0] = 0
        return out

    cls.execute_model = execute_model
    if os.environ.get("K31_ACCEPTED", "0") == "1" and hasattr(cls, "sample"):
        # residency scores and credit from accepted rows: after the step's (rejection) sampling, commit the rows whose
        # input was a real token (row t of request r with t - start[r] < num_sampled[r])
        orig_sample = cls.sample

        def sample(self, hidden_states, input_batch, grammar_output):
            out = orig_sample(self, hidden_states, input_batch, grammar_output)
            if _RES and input_batch.num_reqs > 0 and torch.is_tensor(out[1]) and out[1].is_cuda:
                from . import commitside as _cs
                if _cs.SCORE:                        # K31_SCORE_SIDE: off the sampler's chain
                    _cs.score(lambda: _RES[0].commit(input_batch.query_start_loc, out[1], input_batch.num_reqs),
                              input_batch, out)
                else:
                    _RES[0].commit(input_batch.query_start_loc, out[1], input_batch.num_reqs)
            return out

        cls.sample = sample
        _LOG("residency scores and promotion credit from accepted rows (K31_ACCEPTED)")
    cls._k31 = True


def _patch_mlopart(module) -> None:
    """DeepGEMM's locality partitioning starts an MPS daemon inside the container at the first MegaMoE call (seen in
    every test server's shutdown log, 11-17); it changes how kernels share the GPU and buys nothing at one rank and
    T <= 64. K31_MLOPART=1 keeps it."""
    if os.environ.get("K31_MLOPART", "0") != "1":
        module.is_available = lambda device_uuid: False


def _join_window(cls, name) -> None:
    """Join the pending side-stream window before an attention op that breaks vLLM's CUDA graph capture (KDA core,
    MLA attention): the fork after a MegaMoE call and this join then sit in the same graph segment."""
    orig = getattr(cls, name)

    def wrapped(self, *args, **kwargs):
        ev = _WIN["ev"]
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
            _WIN["ev"] = None
        return orig(self, *args, **kwargs)
    setattr(cls, name, wrapped)


def _patch_kda(module) -> None:
    if WINDOW:
        _join_window(module.KimiK3DeltaAttention, "_forward")
    from . import kdacore           # K31_KDA_CORE=1: the decode forwards' KDA core as one kernel (docs/kda-core.md)
    if kdacore.ON:
        if WINDOW:                  # (its side-stream window is joined inside the _forward the core replaces)
            raise RuntimeError("K31_KDA_CORE=1 does not run with K31_DEFER / K31_WINDOW_TEST")
        kh = None
        if _LSK.KDA_HEADS:          # K31_LS_KDA_HEADS=1: the KDA decode by heads (docs/kda-heads.md)
            from . import kdaheads as kh
            kh.patch(module)
        kdacore.patch(module, kh)
    elif _LSK.KDA_HEADS:
        raise RuntimeError("K31_LS_KDA_HEADS=1 needs K31_KDA_CORE=1")
    if kdacore.ON or os.environ.get("K31_COMMIT_CUDA", "0") == "1":
        from . import kdarows       # K31_KDA_ROWS (default 1): the core's and the commit's variant by the step's rows
        kdarows.patch(sys.modules.get("vllm.models.kimi_k3.nvidia.kda_metadata")
                      or importlib.import_module("vllm.models.kimi_k3.nvidia.kda_metadata"))
    from . import prows             # K31_PROMPT_ROWS_SPLIT: a split prompt piece's KDA layers (outermost forward)
    prows.patch_kda(module)


def _patch_mla(module) -> None:
    if WINDOW:
        _join_window(module.MultiHeadLatentAttention, "_attention")


def _patch_dsa(module) -> None:
    if WINDOW:                      # an MLA layer's first graph break is its DSA indexer's sparse_attn_indexer op
        _join_window(module.KimiK3DSAIndexer, "score")
    if GATE_SIDE and not getattr(module.KimiK3DSAAttention, "_k31_gate", False):
        _gate_side(module)
    from . import rowslice          # K31_DSA_ROW_SLICE (runtime flag): a prompt chunk's sparse attention in row slices
    rowslice.install_dsa()


def _gate_join() -> None:
    ev = _GATE["ev"]
    if ev is not None:
        torch.cuda.current_stream().wait_event(ev)
        _GATE["ev"] = None


def score_joins() -> None:
    """The joins the wrapped KimiK3DSAIndexer.score makes before its graph break (the side-stream window's, and the
    output gate's unless it joins late): for dsa_fused's K31_DSA_UPSTREAM path, which runs in score's place."""
    ev = _WIN.get("ev")
    if ev is not None:
        torch.cuda.current_stream().wait_event(ev)
        _WIN["ev"] = None
    if GATE_SIDE and not _GATE.get("late", False):
        _gate_join()


def _gate_side(module) -> None:
    """K31_GATE_SIDE: fork g_proj at the top of the DSA attention, join before the indexer's score."""
    cls = module.KimiK3DSAAttention
    orig_fwd = cls.forward

    def gp_forward(gp, x):
        pre = gp._k31_pre
        if pre is not None and pre.shape[0] == x.shape[0]:
            gp._k31_pre = None
            _gate_join()                     # mode 1: a no-op (score joined); mode 2: the join, after the attention
            return pre, None
        return gp._k31_orig_fwd(x)

    def qb_forward(qb, attn, x):
        out = qb._k31_orig_fwd(x)
        hx = getattr(attn, "_k31_gate_x", None)
        if hx is not None:                   # K31_GATE_SIDE=2: q_b is queued; g_proj forks behind it
            attn._k31_gate_x = None
            main = torch.cuda.current_stream()
            side = _SIDE["stream"]
            side.wait_stream(main)
            with torch.cuda.stream(side):
                gate = attn.g_proj._k31_orig_fwd(hx)[0]
                ev = torch.cuda.Event()
                ev.record(side)
            _GATE["ev"] = ev
            attn.g_proj._k31_pre = gate
        return out

    def forward(self, positions, hidden_states):
        gp = getattr(self, "g_proj", None)
        if gp is None or getattr(self, "_packed", None) is not None or hidden_states.dim() != 2 or \
                hidden_states.shape[0] > 16:
            return orig_fwd(self, positions, hidden_states)
        if not hasattr(gp, "_k31_orig_fwd"):
            gp._k31_orig_fwd = gp.forward
            gp._k31_pre = None
            gp.forward = lambda x, _gp=gp: gp_forward(_gp, x)
        main = torch.cuda.current_stream()
        if _SIDE["stream"] is None:
            _SIDE["stream"] = torch.cuda.Stream(device=main.device)
        side = _SIDE["stream"]
        _gate_join()
        qb = getattr(self, "q_b_proj", None)
        if GATE_SIDE_MODE == 2 and qb is not None and not _breakable_capture():
            if not hasattr(qb, "_k31_orig_fwd"):
                qb._k31_orig_fwd = qb.forward
                qb.forward = lambda x, _qb=qb, _a=self: qb_forward(_qb, _a, x)
            self._k31_gate_x = hidden_states         # q_b's wrapper forks g_proj on it
            _GATE["late"] = True
            try:
                return orig_fwd(self, positions, hidden_states)
            finally:
                self._k31_gate_x = None
                _GATE["late"] = False
                gp._k31_pre = None
                _gate_join()
        side.wait_stream(main)                       # hidden_states is ready
        with torch.cuda.stream(side):
            gate = gp._k31_orig_fwd(hidden_states)[0]
            ev = torch.cuda.Event()
            ev.record(side)
        _GATE["ev"] = ev
        gp._k31_pre = gate
        try:
            return orig_fwd(self, positions, hidden_states)
        finally:
            gp._k31_pre = None
            _gate_join()
    cls.forward = forward
    orig_score = module.KimiK3DSAIndexer.score

    def score(self, *args, **kwargs):
        if not _GATE["late"]:                        # mode 1: the fork's join sits in the same graph segment as the fork
            _gate_join()
        return orig_score(self, *args, **kwargs)
    module.KimiK3DSAIndexer.score = score
    cls._k31_gate = True
    _LOG("DSA output gate: g_proj on a side stream beside the attention front (K31_GATE_SIDE)")


def _late_delta(L, u_now, u_late):
    """Layer L's late share in hidden space: up_L(norm_L(u_now + u_late) - norm_L(u_now))."""
    tr = _MOE[L].routed_output_transform
    if FUSED_DEFER:
        from . import defer
        diff = defer.diff(u_now, u_late, tr.norm.weight, tr.norm.variance_epsilon)
    else:
        g = tr.norm.weight.float()
        eps = tr.norm.variance_epsilon

        def rmsn(v):
            return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * g
        un = u_now.float()
        diff = (rmsn(un + u_late.float()) - rmsn(un)).to(u_now.dtype)
    delta, _ = tr.up_proj(diff)
    return delta


def _duo_join(box, main) -> None:
    """The join of a call's shared rows on the main stream: the side stream's event (its requests, or the local chain),
    and, when B computes them (K31_DUO_SHARED), the wait for B's rows here, where they are read (stamped first: main
    reached the join)."""
    main.wait_event(box["ev"])
    c = box.get("duo")
    if c is not None:
        d = _DUO.get()
        with torch.cuda.stream(main):
            d.stamp_join(c)
            d.wait_shared(c)


def _late_ok(moe, many: bool = False) -> bool:
    """K31_SHARED_LATE: is the late join bit-equal for this layer? Only where the routed output transform adds its
    residual in the int8 up-projection's epilogue (K31_I8_ACC, the w8i up-projection, no bias; not K31_FUSE_UP, whose
    fused kernel adds in float32, nor K31_LATE's transform): there the early form computes bf16(y + bf16(up)), the late
    one bf16(up) and then y.add_(up). Decided once per layer, said once. many: a decode batch of 9-24 rows
    (K31_LS_MANY_UP, K31_LS_MANY_HALF), which the late tier never sends from: K31_LATE's transform is not in its way
    (K31_LATE_MANY=1, the default)."""
    ok = getattr(moe, "_k31_late_ok", None)
    if ok is None:
        tr = getattr(moe, "routed_output_transform", None)
        up = getattr(tr, "up_proj", None) if tr is not None else None
        has_i8 = up is not None and getattr(up, "_k31_i8", None) is not None
        ok = bool(I8_ACC and not FUSE_UP and has_i8 and getattr(up, "bias", None) is None)
        moe._k31_late_ok = ok
        if not _LATE_SAID[0] or not ok:
            _LATE_SAID[0] = True
            why = ("int8 up-projection with its epilogue add" + (
                   f"; with K31_LATE {'in decode batches of 9-24 rows only (K31_LATE_MANY)' if LATE_MANY else 'nowhere (K31_LATE_MANY=0)'}"
                   if LATE else "")) if ok else \
                f"the transform adds another way: I8_ACC {I8_ACC}, FUSE_UP {FUSE_UP}, LATE {LATE}, int8 up {has_i8}"
            _LOG(f"K31_SHARED_LATE: {'the shared output joins after the up-projection' if ok else 'kept the early join'}"
                 f" ({why})")
    return ok and (not LATE or (many and LATE_MANY))


_LATE_SAID = [False]


def _wing_ok(moe, h) -> bool:
    """K31_DUO_WING: does this call go through _forward's one-call path with the finish on its side stream (TAIL1),
    where the fold adds B's rows before the band finish? (Its other paths have no fold: the wing is not asked.)"""
    st = getattr(getattr(moe, "experts", None), "_k31", None)
    T = h.shape[0]
    return st is not None and MODE == "staged" and TAIL1 and BAND_FIN_SIDE and not DEFER and not NOPREP \
        and not _SPLIT["sub"] and not _JT["on"] and T <= 8 and T <= ONE_ROWS \
        and (torch.cuda.is_current_stream_capturing() or T * st.strong <= SLOTS) and st.band_map is not None \
        and getattr(st, "band_ok", True) and _BAND.get("fused") is not None and getattr(st, "msum", None) is not None \
        and st.cut_mean is not None and _LT[0] is None and not PRESTAGE \
        and getattr(st, "bank_map_wing", None) is not None


def _fin_join() -> None:
    ev = _FIN.get("ev")
    if ev is not None:
        torch.cuda.current_stream().wait_event(ev)
        _FIN["ev"] = None
        _FIN["keep"] = None


def _fin_take() -> None:
    """K31_LATE's routed output transform: join the finish branch and drop the statistic (it runs vLLM's own steps)."""
    _FIN.pop("rstd", None)
    _fin_join()


def _patch_model(module) -> None:
    """KimiMoE.forward: register the module by layer; after it, complete the previous layer's late share exactly,
    delta = up_L(norm_L(u_now + u_late) - norm_L(u_now)) (difference in fp32, then layer L's up-projection), and add
    it to this layer's MoE output (it lands one layer late)."""
    from . import attnres7                           # K31_ATTNRES7=1: the decode AttnRes on the image's cluster kernel
    if attnres7.ON:
        attnres7.patch(module)
    if PRESTAGE and not getattr(module.KimiDecoderLayer, "_k31_prestage", False):
        from . import prestage
        dlp = module.KimiDecoderLayer
        orig_pre = dlp._pre_attn_norm
        orig_post_ps = dlp._post_attn_norm
        ar_fn, fgt_fn = module.attn_res, module.fused_grouped_topk

        def _pre_attn_norm_ps(self, hidden_states, residual, prefix_sum):
            """K31_PRESTAGE: the layer's inputs are final here; fork the side stream's prediction and staging."""
            out = orig_pre(self, hidden_states, residual, prefix_sum)
            mlp = getattr(self, "mlp", None)
            st = getattr(getattr(mlp, "experts", None), "_k31", None)
            if st is not None and getattr(self, "use_attn_res", False) and getattr(mlp, "gate", None) is not None \
                    and not _breakable_capture():        # a fork and its join must stay in one graph segment
                hs, ps, res = out
                prestage.fork(self, st, mlp, ps, res, hs.shape[0], ar_fn, fgt_fn, SLOTS, rowcap=_RCAP[0])
            return out

        def _post_attn_norm_ps(self, hidden_states, residual, prefix_sum):
            """K31_PRESTAGE: the side stream has read the prefix sum this call adds the attention output to in place."""
            st = getattr(getattr(getattr(self, "mlp", None), "experts", None), "_k31", None)
            if st is not None:
                prestage.wait_read(st.idx)
            return orig_post_ps(self, hidden_states, residual, prefix_sum)
        dlp._pre_attn_norm = _pre_attn_norm_ps
        dlp._post_attn_norm = _post_attn_norm_ps
        dlp._k31_prestage = True
        _LOG("K31_PRESTAGE: decoder layers fork the pre-gate after _pre_attn_norm")
    if MM_COUNT2 and not getattr(module.KimiLinearModel, "_k31_mmc", False):
        mdl = module.KimiLinearModel
        orig_mf = mdl.forward

        def model_forward(self, *a, **kw):
            out = orig_mf(self, *a, **kw)
            _mm_count_join()                             # K31_MM_COUNT=2: no count left unjoined past the forward
            return out
        mdl.forward = model_forward
        mdl._k31_mmc = True
    if (FUSE_UP or BAND_FIN_SIDE or LATE or I8_ACC) and not getattr(module.KimiRoutedOutputTransform, "_k31", False):
        rot = module.KimiRoutedOutputTransform
        orig_rot = rot.forward

        def rot_forward(self, hidden_states, residual=None):
            if _LT[0] is not None:                       # K31_LATE: a call whose layer sent a late job keeps u and y
                out = _LT[0].rot(self, hidden_states, residual, _fin_take)
                if out is not None:
                    return out
            rstd = _FIN.pop("rstd", None)                # K31_TAIL1: the finish wrote the statistic of these rows
            _fin_join()
            w8 = getattr(self.up_proj, "_k31_w8", None) if (FUSE_UP or rstd is not None) else None
            if w8 is not None and w8[1] is None:         # a Marlin weight (K31_W8_MARLIN): not the split-K layout
                w8 = None
            norm = self.norm
            if w8 is not None and residual is not None and norm is not None and hidden_states.dim() == 2 and \
                    hidden_states.shape[0] <= 16 and hidden_states.dtype == torch.bfloat16 and \
                    residual.dtype == torch.bfloat16 and residual.is_contiguous() and \
                    getattr(self.up_proj, "bias", None) is None and getattr(norm, "weight", None) is not None:
                from . import w8a16
                return w8a16.linear_norm_res(hidden_states.contiguous(), w8[0], w8[1], norm.weight.data,
                                             norm.variance_epsilon, residual, rstd=rstd)
            i8 = getattr(self.up_proj, "_k31_i8", None) if I8_ACC else None
            if i8 is not None and residual is not None and hidden_states.dim() == 2 and \
                    residual.dtype == torch.bfloat16 and residual.is_contiguous() and \
                    tuple(residual.shape) == (hidden_states.shape[0], i8[1]) and \
                    getattr(self.up_proj, "bias", None) is None and i8[0].gemv_ok(hidden_states.shape[0]):
                h = norm(hidden_states) if norm is not None else hidden_states     # vLLM's RMSNorm, as orig_rot
                if i8[0].addto(h, residual):             # K31_I8_ACC: residual += up(h) in the GEMV's epilogue
                    return residual
                return residual.add_(i8[0](h))
            return orig_rot(self, hidden_states, residual)
        rot.forward = rot_forward
        rot._k31 = True
        if FUSE_UP or BAND_FIN_SIDE:
            _LOG("routed output transform: RMSNorm + W8A16 up-projection + residual add fused (K31_FUSE_UP)")
        if I8_ACC:
            _LOG("routed output transform: an int8 up-projection adds the shared output in its epilogue (K31_I8_ACC)")
    if LATE and not getattr(module.KimiDecoderLayer, "_k31_late", False):
        dlate = module.KimiDecoderLayer
        orig_pan = dlate._post_attn_norm

        def _post_attn_norm_late(self, hidden_states, residual, prefix_sum):
            """K31_LATE: the previous layer's late share (landed beside this layer's attention) goes into the attention
            output, or into the stored block state the previous layer ended, before this layer's MoE input mix."""
            lt = _LT[0]
            if lt is not None and (lt.pend is not None or getattr(lt, "pend2", None) or getattr(lt, "posted", None) or
                                   getattr(lt, "land_pend", None) or getattr(lt, "used", None)):
                hidden_states = lt.join(self.layer_idx, hidden_states, residual)   # (used: the last layer joins the
            return orig_pan(self, hidden_states, residual, prefix_sum)              #  late streams a forward forked)
        dlate._post_attn_norm = _post_attn_norm_late
        if os.environ.get("K31_LATE_OPERAND", "0") not in ("", "0"):
            orig_pre_l = dlate._pre_attn_norm

            def _pre_attn_norm_late(self, hidden_states, residual, prefix_sum):
                """K31_LATE_OPERAND: this layer's AttnRes operands (the running sum the MoE input mix adds the attention
                output to in place, the stored blocks), for a late landing behind its in_proj (latetier.attn_hook)"""
                out = orig_pre_l(self, hidden_states, residual, prefix_sum)
                lt = _LT[0]
                if lt is not None and hasattr(lt, "note_ops"):
                    lt.note_ops(self.layer_idx, out[1], out[2], bool(getattr(self, "is_block_write_layer", False)))
                return out
            dlate._pre_attn_norm = _pre_attn_norm_late
        dlate._k31_late = True
        mdl_l = module.KimiLinearModel
        if not getattr(mdl_l, "_k31_late_end", False):
            orig_mf_l = mdl_l.forward

            def model_forward_late(self, *a, **kw):
                """K31_LATE: the forward's epilogue, after every callback that can fork a late stream: a late stream
                still forked here (the last MoE layer's join normally joined them all) is joined on the forward's
                stream, counted and logged once (a capture must end with none open; a review's backstop, 12-17)"""
                out = orig_mf_l(self, *a, **kw)
                lt = _LT[0]
                if lt is not None and getattr(lt, "used", None):
                    lt.n_backstop = getattr(lt, "n_backstop", 0) + 1
                    if lt.n_backstop == 1:
                        _LOG(f"K31_LATE: the forward ended with {len(lt.used)} late stream(s) still forked: joined "
                             f"at its end (the backstop; the last MoE layer's join should have)")
                    lt._join_used(torch.cuda.current_stream())
                return out
            mdl_l.forward = model_forward_late
            mdl_l._k31_late_end = True
    if not DEFER and not SHARED_SIDE and not DECODE_SPLIT:
        return
    cls = module.KimiMoE
    orig = cls.forward

    fgt = module.fused_grouped_topk

    def _router_down_nojoin(moe, h, fork_shared=None, duo_early=None):
        """vLLM's _maybe_overlap_router_and_down_proj for a decode-size MegaMoE call, without its join: the latent
        down-projection on vLLM's aux stream, the router GEMV and grouped top-k on this one; the aux stream's event is
        left in _LD for _forward to join where the latent rows are read (the band send's branch, prep / MegaMoE)."""
        main = torch.cuda.current_stream()
        # (a block of a split batch takes its own events: the module's pair would be recorded once per block)
        ev0, ev1 = (torch.cuda.Event(), torch.cuda.Event()) if (_SPLIT["sub"] or _JT["on"]) \
            else moe._down_proj_events
        ev0.record(main)                             # h is ready
        # router GEMV and top-k first, as vLLM orders them: the graph launches its parallel branches in capture order,
        # and a latent down captured first takes the SMs and delays the router (arm C / D 11-18: router + top-k
        # 11.5 -> 21.3 us, which cancelled the deferred join's 11 us)
        nop = False
        if _VS.ROUTE:                                # K31_V_ROUTE (timing only): replayed picks, no router, no top-k
            if fork_shared is not None:
                fork_shared()
            w, ids = _VS.route(moe, h.shape[0])
            r = (w, ids)
        else:
            logits, _ = moe.gate(h)
            if duo_early is not None:                # K31_DUO_SHARED: request 1 as soon as h is final (captured after
                duo_early(ev0)                       # the router GEMV, so the router launches first)
            if fork_shared is not None:              # K31_SHARED_EARLY: the shared experts start here, before top-k
                fork_shared()
            # (calls split per verify block or joint ones keep prep: the latent down covers the whole chunk there)
            nop = NOPREP and _nop().begin(moe, h, MODE == "staged" and not DEFER and not _SPLIT["sub"]
                                          and not _JT["on"], SLOTS)
            if nop and _nop().FRONT:                  # K31_NOPREP_FRONT: and the lockstep's owner mask, in one kernel
                ls, st_ = _ls(), moe.experts._k31
                r = _nop().front(moe, logits, mine=ls.mine[ls.j[st_.idx]] if ls is not None else None,
                                 psrc=ls is not None and _RESP.PLAN, band=_front_band(st_, h.shape[0]),
                                 done=_front_word(ls, st_, h.shape[0]), early=_early_of(_front_word(ls, st_, h.shape[0]))) \
                    if _RCAP[0] is None and _RPRI[0] is None and _RRES[0] is None else None
            else:
                r = _nop().route(moe, h, logits, LAM) if nop else None   # top-k + unitk + MegaMoE's routing inputs
        if r is not None:
            w, ids = r
        elif _JT.get("front"):                       # K31_JOINT_FRONT: the batch's picks come from one kernel (below)
            w, ids = logits, None
        else:
            w, ids = fgt(hidden_states=h, gating_output=logits, topk=moe.experts.top_k,
                         renormalize=moe.moe_renormalize, e_score_correction_bias=moe.gate.e_score_correction_bias.data,
                         num_expert_group=moe.num_expert_group, topk_group=moe.topk_group,
                         scoring_func=moe.moe_router_activation_func, routed_scaling_factor=moe.routed_scaling_factor)
            if _VS.ROUTE_REC:                        # K31_V_ROUTE_REC (test only): the picks a4 replays
                _VS.record(moe, w, ids)
        with torch.cuda.stream(moe._down_proj_stream):
            moe._down_proj_stream.wait_event(ev0)
            routed_h = _nop().latent_down(moe, h) if nop else None   # the same rows + MegaMoE's MXFP8 copy
            if _JT.get("views") is not None:         # K31_MANY_NOPREP: the same for a decode batch
                routed_h = _nop().latent_many(moe, h, _JT["views"])
            if routed_h is None:
                routed_h, _ = moe.routed_expert_down_proj(h)
            if _VS.ROUTE_REC:                        # K31_V_ROUTE_REC (test only): MegaMoE's input rows too
                _VS.record_x(moe, routed_h)
            ev1.record(moe._down_proj_stream)
        _LD["ev"], _LD["stream"] = ev1, moe._down_proj_stream
        return routed_h, w, ids

    def moe_front(self, h):
        """The dense front of KimiMoE.forward's MegaMoE branch for the rows h: router gate + top-k, the latent
        down-projection (pending on the aux stream in _LD on the deferred-join path) and the shared experts forked
        onto the side stream. -> (latent rows, weights, ids, {"out": shared output, "ev": its event})."""
        main = torch.cuda.current_stream()
        if _SIDE["stream"] is None:
            _SIDE["stream"] = torch.cuda.Stream(device=main.device)
        side = _SIDE["stream"]
        box = {}

        duo = _DUO.get() if _DUO.SHARED else None
        dcall = {}

        def duo_early(ev0):                          # K31_DUO_SHARED: request 1 when h is final (not after top-k)
            if duo is None or _VS.SHARED_OFF:
                return
            side.wait_event(ev0)
            with torch.cuda.stream(side):
                dcall["c"] = duo.begin(self, h, _DUO.WING and not SHARED_EARLY and _wing_ok(self, h))
                dcall["sent"] = True

        def fork(routed=None):                       # the shared experts on the side stream, from h
            if _VS.SHARED_OFF:                       # K31_V_SHARED_OFF (timing only): no shared experts, no branch
                box["out"], box["ev"] = None, None
                return
            side.wait_stream(main)
            with torch.cuda.stream(side):
                out = None
                if duo is not None:                  # K31_DUO_SHARED / _WING: on B
                    c = dcall.get("c") if dcall.get("sent") else \
                        duo.begin(self, h, routed is not None and _DUO.WING and _wing_ok(self, h))
                    if c is not None and c["wing"]:
                        if routed is None:
                            raise RuntimeError("K31_DUO_WING: a wing call without its picks")
                        st_ = self.experts._k31          # request 2 (picks, latent rows), not what A holds now
                        duo.peer(c, routed[0], routed[1], routed[2], routed[3], st_.row_map, st_.band_map)
                    if c is not None:
                        out = duo.answer(c)
                        box["duo"] = c
                if out is None and _VS.SHARED_HALF and h.shape[0] <= _VS.MAXROWS:   # E1: one shared expert of two
                    out = _VS.shared_half(self.shared_experts, h, self.experts._k31.idx)
                if out is None and _ls_half(self, h):    # K31_LS_SHARED_HALF: this station's shared expert, its rows
                    out = _ls().shared_half(self.shared_experts, self.experts._k31.idx, _SPLIT["call"], h)   # sent
                    box["half"] = True
                elif out is None and _JT.get("halves"):  # K31_LS_MANY_HALF: the same for a decode batch
                    out = _ls().shared_half_many(self.shared_experts, self.experts._k31.idx, h)
                    box["half"] = True
                box["out"] = out if out is not None else self.shared_experts(h)
                if _VS.ROUTE_REC:                    # K31_V_ROUTE_REC (test only): the shared chain's input and output
                    if box.get("duo") is not None:   # (B's rows: waited for here first, not only at the join)
                        duo.wait_shared(box["duo"])
                    _VS.record_shared(self, h, box["out"])
                box["ev"] = torch.cuda.Event()
                box["ev"].record(side)
        ld_ev = None
        # (a dense chunk of a joint decode batch may hold more than 16 rows: K31_DECODE_JOINT_DENSE)
        if SHARED_SIDE_MODE == 3 and h.shape[0] <= (max(16, JOINT_DENSE_ROWS) if _JT["on"] else 16) \
                and getattr(self, "_down_proj_stream", None) is not None \
                and self.routed_expert_down_proj is not None and getattr(self, "use_mega_moe", False) \
                and not _breakable_capture():
            hq = _hq_call(self, h, side, box) if HQ and duo is None else None   # K31_HQ: all of it
            if hq is not None:
                routed_h, router_output, topk_ids = hq
            else:
                if SHARED_FIRST and duo is None:     # K31_SHARED_FIRST: the shared experts at h, ahead of the router
                    fork(None)
                routed_h, router_output, topk_ids = _router_down_nojoin(
                    self, h, fork if SHARED_EARLY and "out" not in box else None, duo_early if duo is not None else None)
            _LD_SEEN["nojoin"] += 1
            ld_ev = _LD.get("ev")                    # the latent rows' event (K31_DUO_WING's second request waits)
        elif SHARED_SIDE_MODE >= 2:                  # after the router GEMV, the latent down and top-k
            routed_h, router_output, topk_ids = self._maybe_overlap_router_and_down_proj(h)
            if SHARED_SIDE_MODE == 3:
                _LD_SEEN["vllm"] += 1
                if _LD_SEEN["vllm"] in (1, 1000):
                    _LOG(f"latent down: vLLM's joined path for a call of {h.shape[0]} rows (aux stream "
                         f"{getattr(self, '_down_proj_stream', None) is not None}, breakable capture "
                         f"{_breakable_capture()}; deferred-join calls so far {_LD_SEEN['nojoin']})")
        if SHARED_SIDE_MODE == 3 and _LD_SEEN["nojoin"] in (1, 92, 10000):
            _LOG(f"latent down: deferred join (K31_SHARED_SIDE=3), {_LD_SEEN['nojoin']} calls, capturing "
                 f"{torch.cuda.is_current_stream_capturing()}")
        if "out" not in box and duo is None and SHARED_SIDE_MODE >= 2 and h.shape[0] >= 1024 and \
                _flags.on("K31_PROMPT_SHARED_LATE") and _flags.on("K31_PROMPT_PATH") and not _breakable_capture():
            # K31_PROMPT_SHARED_LATE (runtime flag): a prompt chunk's shared experts once its rounds of experts are queued
            # (prompt_path.forward_prompt), beside the waits for the RTX and for the other station, not beside the rounds
            from . import prompt_path
            box["out"], box["ev"], box["late"] = None, None, fork
            prompt_path.LATE[0] = fork
        if "out" not in box:                         # h is ready; the fork after the router, latent down and top-k
            fork((routed_h, router_output, topk_ids, ld_ev) if _DUO.WING else None)
        if SHARED_SIDE_MODE < 2:
            routed_h, router_output, topk_ids = self._maybe_overlap_router_and_down_proj(h)
        return routed_h, router_output, topk_ids, box

    def moe_prompt_graph(self, h):
        """K31_PROMPT_GRAPHS (pgraphs.py): an MoE layer of a prompt chunk while vLLM captures it. Everything but the routed
        experts goes into the graph's segments; they, and the lockstep's exchange, run eagerly between them. The shared
        experts' segment lies between the exchange's two halves: they compute while the partials cross."""
        st = self.experts._k31
        T = h.shape[0]
        routed_h, w, ids = self._maybe_overlap_router_and_down_proj(h)
        box = {}

        def experts(h, x, w, ids):                       # (as moe_shared_side, for a prompt chunk)
            from . import pprof
            ls = _ls()
            if ls is not None:
                ls.begin(st.idx, 0, T)
                ls.cksum_early(st.idx, h, row0=0, call=0)
            _UPA["ev"], _UPA["ran"] = None, False
            y, recv = self.experts(x, w, ids), None
            _fin_join()
            if ls is not None:
                if pprof.on():
                    pprof.mark(st.idx, 5)
                y, recv = ls.exchange(st.idx, y, h, row0=0, call=0, split=True)
            box["y"], box["recv"] = y, recv

        def land(out):
            from . import pprof
            if box["recv"] is not None:
                rc = box["recv"]()
                if rc:
                    raise RuntimeError(f"K31_LS: exchange launch failed ({rc})")
                if pprof.on():
                    pprof.mark(st.idx, 6)
            out.copy_(box["y"])
            box.clear()
        _PG.eager(experts, h, routed_h, w, ids)
        shared = self.shared_experts(h)
        out = torch.empty((T, routed_h.shape[1]), dtype=torch.bfloat16, device=h.device)
        _PG.eager(land, out)
        return self.routed_output_transform(out, residual=shared)

    def moe_shared_side(self, hidden_states):
        """KimiMoE.forward's MegaMoE branch with the shared experts forked onto a side stream."""
        num_tokens, hidden_size = hidden_states.shape
        h = hidden_states.view(-1, hidden_size)
        if _PG.SIZES and _PG.capturing(num_tokens):      # K31_PROMPT_GRAPHS: a prompt chunk, being captured
            return moe_prompt_graph(self, h).view(num_tokens, hidden_size)
        main = torch.cuda.current_stream()
        ls = _ls()
        if ls is not None and self.experts._k31 is not None:   # K31_LS_SHARED_HALF: the forward's counter first
            ls.begin(self.experts._k31.idx, _SPLIT["call"], num_tokens)
        routed_h, router_output, topk_ids, box = moe_front(self, h)
        if ls is not None and self.experts._k31 is not None and not box.get("hq"):   # K31_LS: h's checksum beside MegaMoE (side stream)
            ls.cksum_early(self.experts._k31.idx, h, row0=_SPLIT["row0"], call=_SPLIT["call"])
        rot = self.routed_output_transform
        i8 = getattr(getattr(rot, "up_proj", None), "_k31_i8", None) if rot is not None else None
        # whether a lean call's receiver will be the staged up-projection (k_up_rows)
        up_rows = box["ev"] is not None and box.get("duo") is None and i8 is not None and \
            getattr(rot, "norm", None) is not None and (_LT[0] is None or _LT[0].fused)
        # K31_LS_UP_AHEAD: only a layer's first call. The finish's word holds step x 256 + layer, the same for every call
        # of a prompt step's layer: a later call's k_up_rows would find the first call's and read its own partial too
        # early (L13b: the stations apart from the first prompt step on)
        _UPA["ev"], _UPA["ran"] = box["ev"] if UP_AHEAD and up_rows and ls is not None and \
            _SPLIT["call"] == 0 else None, False
        final = self.experts(routed_h, router_output, topk_ids)
        if box.get("late") is not None:                     # (K31_PROMPT_SHARED_LATE: a call that took another path)
            from . import prompt_path
            if prompt_path.LATE[0] is box["late"]:
                prompt_path.LATE[0] = None
                box["late"]()
        if ls is not None:                                  # K31_LS: this layer's two partials, both ways at once
            _fin_join()
            if ls.lean_take(self.experts._k31.idx, _SPLIT["call"]):
                # K31_LS_LEAN: the finish sent this call's partial; the staged up-projection is its receiver
                if up_rows:
                    kw = {}
                    if _UPA["ran"]:                         # K31_LS_UP_AHEAD: every wait is behind the finish; nothing
                        kw["own_done"] = int(_BAND["gb"].st.data_ptr()) + 8 * OWN_DONE_WORD   # goes between the two
                        if box.get("s_done"):               # (K31_HQ_LATE: but the shared rows, by their own word)
                            kw["s_done"] = box["s_done"]
                    else:
                        main.wait_event(box["ev"])          # the shared output is complete (k_up_rows reads it first)
                    _FIN.pop("rstd", None)
                    # K31_LATE (latetier.LsTier): a call that sent a late job has its receiver keep y_r
                    lt = _LT[0] if _LT[0] is not None and _LT[0].arm(self.experts._k31.idx, num_tokens) else None
                    y = ls.exchange_lean(self.experts._k31.idx, final, h, box["out"], rot.norm.weight, i8[0],
                                             rot.norm.variance_epsilon, row0=_SPLIT["row0"], call=_SPLIT["call"],
                                             xs=box.get("half", False), **kw)
                    if lt is not None:                      # its late rows both ways, its landing (late stream)
                        lt.after_receiver(self.experts._k31.idx, final, rot, i8, bool(kw.get("own_done")) and ls.up_flow,
                                          main)
                    return y.view(num_tokens, hidden_size)
                if box.get("half"):                         # (the peer's half from its slot, summed with ours)
                    main.wait_event(box["ev"])
                    box["out"] = ls.recv_shared(self.experts._k31.idx, _SPLIT["call"], box["out"])
                final = ls.exchange_lean(self.experts._k31.idx, final, h, row0=_SPLIT["row0"],
                                             call=_SPLIT["call"])     # (the transform below, as the chunked path)
            else:
                if box.get("half"):                         # not sent lean (its finish declined): the peer's half
                    main.wait_event(box["ev"])                  # from its slot, summed with ours; the routed partial
                    box["out"] = ls.recv_shared(self.experts._k31.idx, _SPLIT["call"], box["out"])   # chunked
                if _LSK.UPST and num_tokens <= _LSK.MAXT3 and box["ev"] is not None and box.get("duo") is None and \
                        i8 is not None and getattr(rot, "norm", None) is not None and _LT[0] is None:
                    main.wait_event(box["ev"])              # the shared output is complete
                    y = ls.exchange_up(self.experts._k31.idx, final, h, box["out"], rot.norm.weight,
                                           i8[0], rot.norm.variance_epsilon, row0=_SPLIT["row0"], call=_SPLIT["call"])
                    if y is not None:                       # (K31_LS_UPST: sum, norm, up-projection and add in one)
                        return y.view(num_tokens, hidden_size)
                from . import pprof
                prof = pprof.on()                           # (K31_PROMPT_PROF: a prompt step's exchanges)
                if prof:
                    pprof.mark(self.experts._k31.idx, 5)
                final = ls.exchange(self.experts._k31.idx, final, h, row0=_SPLIT["row0"],   # (a split's call:
                                        call=_SPLIT["call"])                                # its first row, index)
                if prof:
                    pprof.mark(self.experts._k31.idx, 6)
        if "lat" in _VS.FP8_EXCH:                           # (numerics stand-in) X2's partial through the 8-bit wire
            _fin_join()
            final = _VS.fp8_round(final)
        if _VS.XWAIT and num_tokens <= _VS.MAXROWS:         # E1 (timing only): the routed partial's exchange, after the
            _fin_join()                                   # finish (its own partial is done), before the latent norm
            _VS.xwait(1)
        if box["ev"] is not None and ((box.get("duo") is not None and _DUO.JOIN == "late") or
                                      (SHARED_LATE and box.get("duo") is None and _late_ok(self))):
            # K31_DUO_SHARED: B's shared rows are only read by the add after the up-projection: wait for them there
            # (the transform's own add, residual.add_(up), on the same operands: the same bits); K31_SHARED_LATE: the
            # local shared chain the same way
            final = self.routed_output_transform(final, residual=None)
            _duo_join(box, main)                     # main ready to add (the up-projection done): B's rows' wait
            final = box["out"].add_(final)
            return final.view(num_tokens, hidden_size)
        if box["ev"] is not None:
            _duo_join(box, main)                     # the join: the shared output is complete
        final = self.routed_output_transform(final, residual=box["out"])
        return final.view(num_tokens, hidden_size)

    def joint_ok(self, st) -> bool:
        return bool(DECODE_JOINT) and SHARED_SIDE and getattr(self, "use_mega_moe", False) and \
            self.shared_experts is not None and self.routed_output_transform is not None

    def _joint_front_ok(self, T, blocks) -> bool:
        """K31_JOINT_FRONT takes this batch: the one-kernel front's conditions (up to five blocks of up to eight rows),
        the deferred-join path for every chunk (the only place that leaves its picks to joint_forward), and none of the
        options the kernel does not know."""
        return len(blocks) <= BAND_NSLOT and max(b - a for a, b in blocks) <= 8 and NOPREP and SHARED_SIDE_MODE == 3 and MODE == "staged" and not DEFER and not _VS.ROUTE and \
            not _VS.ROUTE_REC and not _DUO.WING and _RCAP[0] is None and _RPRI[0] is None and _RRES[0] is None and \
            not _breakable_capture() and getattr(self, "_down_proj_stream", None) is not None and \
            self.routed_expert_down_proj is not None and _nop().joint_ok(self, T)

    def _many_up(self, ls, st, chunks, fronts, routed, h, main):
        """K31_LS_MANY_UP: the end of a decode batch's MoE layer in one kernel (lockstep.exchange_up_many), or None: one
        dense chunk, an int8 up-projection that would add in its epilogue, its shared output there."""
        from . import upmany
        if not upmany.ON or len(chunks) != 1 or not _late_ok(self, many=True):
            return None
        box, rot = fronts[0][3], self.routed_output_transform
        norm = getattr(rot, "norm", None)
        if box["ev"] is None or box.get("duo") is not None or norm is None:
            return None
        main.wait_event(box["ev"])                       # the shared experts' output is complete
        return ls.exchange_up_many(st.idx, routed, h, box["out"], norm.weight.data, rot.up_proj._k31_i8[0],
                                   norm.variance_epsilon, half=box.get("half", False))

    def joint_forward(self, st, hidden_states, level=None):
        """K31_DECODE_JOINT: a decode batch of several verify blocks through one MoE layer (see the flag's note)."""
        T, hidden_size = hidden_states.shape
        h = hidden_states.view(-1, hidden_size)
        blocks = split_blocks(T, _SPLIT["block"], _SPLIT["rows"])
        chunks = dense_chunks(blocks, JOINT_DENSE_ROWS)
        lv = _joint_level(st, blocks)
        lv = lv if level is None else min(lv, level)
        if (T, lv) not in _JT["seen"]:
            _JT["seen"].add((T, lv))
            _LOG(f"decode joint: a batch of {T} rows at level {lv}: MoE calls of {[b - a for a, b in blocks]} rows"
                 f"{' as one MegaMoE call' if lv == 2 else ''}, dense chunks of {[cb - ca for ca, cb, _ in chunks]} "
                 f"rows (first seen in layer {st.idx}, capturing {torch.cuda.is_current_stream_capturing()})")
        _JT["level"][lv] = _JT["level"].get(lv, 0) + 1
        main = torch.cuda.current_stream()
        outs = []
        _JT["on"] = True
        try:
            if lv >= 2:
                fronts, lds = [], []
                _JT["front"] = JOINT_FRONT and _joint_front_ok(self, T, blocks)
                # K31_LS_MANY_HALF: one dense chunk, the band's joint finish as its sender, the receive in one kernel
                _JT["halves"] = len(chunks) == 1 and BAND_J and _ls() is not None and _ls().many_half(T) and \
                    _late_ok(self, many=True) and st.band_map is not None and getattr(st, "msum", None) is not None
                if _JT["halves"]:
                    _ls().begin_many(st.idx, T)
                _JT["views"] = _nop().many_views(self, T) if _JT["front"] and len(chunks) == 1 else None    # K31_MANY_NOPREP
                for ca, cb, _blks in chunks:
                    fronts.append(moe_front(self, h[ca:cb]))
                    if _LD["ev"] is not None:        # this chunk's latent down, pending on the aux stream
                        lds.append(_LD["ev"])
                        _LD["ev"] = None
                ls = _ls()
                psrcs = plan = None
                if _JT["front"]:                         # K31_JOINT_FRONT: picks, owner mask, plans, in one kernel
                    blk = [(a, b, f[1][a - ca:b - ca]) for (ca, _cb, bs), f in zip(chunks, fronts) for a, b in bs]
                    plan = _nop().front_joint(self, [b_[:2] for b_ in blk], [b_[2] for b_ in blk],
                                              [SLOTS * ((st.idx % GROUPS + j) % GROUPS) for j in range(len(blk))], T,
                                              mine=ls.mine[ls.j[st.idx]] if ls is not None else None,
                                              psrc=ls is not None and _RESP.PLAN, views=_JT["views"])
                    fronts = [(f[0], plan[0][ca:cb], plan[1][ca:cb], *f[3:]) for (ca, cb, _b), f in zip(chunks, fronts)]
                if ls is not None:                       # K31_LS_JOINT: this station's experts of every row
                    from . import unitk as _uk
                    ls.cksum_early(st.idx, h, row0=0, call=0)
                    if plan is None:
                        psrcs = [f[2] for f in fronts] if _RESP.PLAN else None
                        own = ls.mine[ls.j[st.idx]]
                        fronts = [(f[0], f[1], _uk.mask_out(f[2], own), *f[3:]) for f in fronts]
                routed = _joint_moe(self.experts, st, chunks, fronts, lds, psrcs, ls=ls, plan=plan)
                rstd = _JT.pop("rstd", None)
                if ls is not None:                       # (the finishes' statistic is of this station's part alone)
                    _fin_join()
                    up = _many_up(self, ls, st, chunks, fronts, routed, h, main)
                    if up is not None:                   # K31_LS_MANY_UP: the receive, the transform and the add in one
                        return up.view(T, hidden_size)
                    for f in fronts:                     # (K31_LS_MANY_HALF without it: the peer's half)
                        if f[3].get("half"):
                            main.wait_event(f[3]["ev"])
                            f[3]["out"] = ls.recv_shared_many(st.idx, f[3]["out"])
                    routed = ls.exchange(st.idx, routed, h, row0=0, call=0)
                    rstd = None
                for (ca, cb, _blks), f in zip(chunks, fronts):
                    late = f[3]["ev"] is not None and SHARED_LATE and f[3].get("duo") is None and _late_ok(self)
                    if f[3]["ev"] is not None and not late:
                        _duo_join(f[3], main)        # the join: this chunk's shared output is complete
                    if rstd is not None:
                        _FIN["rstd"] = rstd[ca:cb]   # the finishes wrote the statistic of these rows (K31_TAIL1)
                    if late:                         # K31_SHARED_LATE: the join after the up-projection (the same bits)
                        up = self.routed_output_transform(routed[ca:cb], residual=None)
                        _duo_join(f[3], main)
                        outs.append(f[3]["out"].add_(up))
                    else:
                        outs.append(self.routed_output_transform(routed[ca:cb], residual=f[3]["out"]))
            else:
                for ca, cb, blks in chunks:
                    routed_h, w, ids, box = moe_front(self, h[ca:cb])
                    ys = []
                    _SPLIT["sub"] = True
                    try:
                        for a, b in blks:
                            _SPLIT["row0"], _JT["r0"] = a, a - ca
                            with _PadRows(a, b):
                                y = self.experts(routed_h[a - ca:b - ca], w[a - ca:b - ca], ids[a - ca:b - ca])
                            if _FIN.get("ev") is not None:   # the block's finish branch, as the split joins it
                                main.wait_event(_FIN["ev"])  # before its routed output transform
                                _FIN["ev"] = None
                                _FIN["keep"] = None
                            ys.append(y)
                    finally:
                        _SPLIT["sub"], _SPLIT["row0"], _JT["r0"] = False, 0, 0
                    if len({int(y.data_ptr()) for y in ys}) != len(ys):
                        raise RuntimeError("K31_DECODE_JOINT: MegaMoE returned one buffer for two calls of a layer")
                    final = ys[0] if len(ys) == 1 else torch.cat(ys)
                    if box["ev"] is not None and SHARED_LATE and box.get("duo") is None and _late_ok(self):
                        up = self.routed_output_transform(final, residual=None)   # K31_SHARED_LATE (the same bits)
                        _duo_join(box, main)
                        outs.append(box["out"].add_(up))
                    else:
                        if box["ev"] is not None:
                            _duo_join(box, main)     # the join: this chunk's shared output is complete
                        outs.append(self.routed_output_transform(final, residual=box["out"]))
        finally:
            _JT["on"], _JT["r0"], _JT["front"], _JT["halves"], _JT["views"] = False, 0, False, False, None
        out = outs[0] if len(outs) == 1 else torch.cat(outs)
        return out.view(T, hidden_size)

    def joint_check(self, st, hidden_states):
        """K31_DECODE_JOINT_CHECK: the split twice, then level 1 and the configured level on the same rows."""
        _JT["checks"][st.idx] = _JT["checks"].get(st.idx, 0) + 1
        split = lambda: _split_call(lambda rows: one_forward(self, st, rows), hidden_states, st.idx)   # noqa: E731
        r1 = split().clone()
        r2 = split().clone()
        y1 = joint_forward(self, st, hidden_states, level=1).clone()
        y = joint_forward(self, st, hidden_states)
        torch.cuda.synchronize()

        def cmp(u, v):
            if torch.equal(u, v):
                return "bit-equal"
            d = (u.float() - v.float())
            return f"DIFFERS (max abs {float(d.abs().max()):.3e}, relative L2 " \
                   f"{float(d.norm() / v.float().norm().clamp_min(1e-30)):.3e}, " \
                   f"{int((u != v).any(dim=-1).sum())} of {u.shape[0]} rows)"
        _LOG(f"decode joint check layer {st.idx} ({hidden_states.shape[0]} rows, call {_JT['checks'][st.idx]}): "
             f"split twice {cmp(r2, r1)}; level 1 vs split {cmp(y1, r1)}; level "
             f"{_joint_level(st, split_blocks(hidden_states.shape[0], _SPLIT['block'], _SPLIT['rows']))} vs level 1 "
             f"{cmp(y, y1)}")
        return y

    def forward(self, hidden_states):
        st = getattr(getattr(self, "experts", None), "_k31", None)
        if st is not None:
            _MOE[st.idx] = self
        if st is not None and _split_wanted(hidden_states):      # K31_DECODE_SPLIT: one call per verify block
            jok = joint_ok(self, st)
            if jok and _ls() is not None:                        # the lockstep: joint only where level 2 exchanges
                jok = LS_JOINT and _joint_level(st, split_blocks(hidden_states.shape[0], _SPLIT["block"],
                                                                 _SPLIT["rows"])) >= 2
            if jok:                                              # K31_DECODE_JOINT: with the shared work done once
                if JOINT_CHECK > _JT["checks"].get(st.idx, 0) and not torch.cuda.is_current_stream_capturing():
                    return joint_check(self, st, hidden_states)
                return joint_forward(self, st, hidden_states)
            return _split_call(lambda rows: one_forward(self, st, rows), hidden_states, st.idx)
        return one_forward(self, st, hidden_states)

    def one_forward(self, st, hidden_states):
        if SHARED_SIDE and st is not None and getattr(self, "use_mega_moe", False) and \
                self.shared_experts is not None and self.routed_output_transform is not None:
            out = moe_shared_side(self, hidden_states)
        else:
            out = orig(self, hidden_states)
        if not DEFER:
            return out
        late = _DEF["late"]
        if st is not None and late is not None and late[0] == st.idx - 1:
            _DEF["late"] = None
            L, u_now, u_late = late
            d = _late_delta(L, u_now, u_late).view_as(out)
            if (L + 1) % ATTN_RES_BLOCK == 0 and _AR["res"] is not None:
                # L ended block b = (L + 1) / 12, which this layer stored: complete the stored state in place (every
                # later layer and the output read it through their mixes); this layer's own inputs read it before
                _AR["res"][:, (L + 1) // ATTN_RES_BLOCK, :].add_(d)
            else:
                out = out + d
        return out
    cls.forward = forward
    dl0 = module.KimiDecoderLayer
    orig_fwd = dl0.forward

    def layer_forward(self, positions, hidden_states, residual, prefix_sum=None, **kwargs):
        _AR["res"] = residual if residual is not None and residual.dim() == 3 else None
        return orig_fwd(self, positions, hidden_states, residual, prefix_sum, **kwargs)
    dl0.forward = layer_forward
    if DEFER_LAND != "mlp":
        return
    dl = module.KimiDecoderLayer
    orig_post = dl._post_attn_norm

    def _post_attn_norm(self, hidden_states, residual, prefix_sum):
        """Half-layer landing: the previous layer's deferred experts, computed now by a small MegaMoE call on the
        pseudo rows (the window has been joined at this layer's attention), land in this layer's attention delta, so
        its MoE input mix already reads them."""
        pend = _DEF["pending"]
        mlp = getattr(self, "mlp", None)
        ex = getattr(mlp, "experts", None)
        st = getattr(ex, "_k31", None)
        if pend is not None and st is not None and pend["idx"] == st.idx - 1 \
                and pend["T"] == hidden_states.shape[0]:
            _DEF["pending"] = None
            u_late = _orig["forward"](ex, pend["x"], pend["w"], pend["ids"].to(torch.int32), None)
            d = _late_delta(pend["idx"], pend["u"], u_late).view_as(hidden_states)
            L = pend["idx"]
            if (L + 1) % ATTN_RES_BLOCK == 0 and residual is not None and residual.dim() == 3:
                residual[:, (L + 1) // ATTN_RES_BLOCK, :].add_(d)     # the stored block state this layer wrote
            else:
                hidden_states = hidden_states + d
        return orig_post(self, hidden_states, residual, prefix_sum)
    dl._post_attn_norm = _post_attn_norm


def _patch_fp8_online(module) -> None:
    if os.environ.get("K31_DENSE_FP6", "0") == "1" or os.environ.get("K31_DENSE_FMT"):   # Humming dense (fp6.py)
        from . import fp6
        fp6.install(_LOG)


def _head_w8(head) -> bool:
    """An FP8 W8A16 copy of an LM head (BF16 [V, H]) and the class-level apply that uses it for calls of <= 16 rows:
    every call with K31_HEAD_W8, else only inside the drafter's compute_draft_logits (_DRAFT_HEAD). The BF16 weight
    stays (force.py's KL references and longer calls read it)."""
    from . import w8a16
    if head is None:
        return False
    if getattr(head, "_k31_w8h", None) is not None:
        return True
    hw = getattr(head, "weight", None)
    if hw is None or hw.dtype != torch.bfloat16 or hw.dim() != 2 or hw.shape[1] % w8a16.GK:
        return False
    from . import w8i
    i8 = W8I_DRAFT and w8i.supported(*hw.shape)
    if not i8 and not w8a16.faster_than_bf16(*hw.shape):
        _LOG(f"LM head {tuple(hw.shape)}: kept BF16 (W8A16 not measured faster)")
        return False
    if i8:                                           # K31_W8I_DRAFT: the int8 GEMV (199 us at 4 rows, 5.9 TB/s)
        q, sc = w8i.I8W(hw.data), None
        nb = q.nbytes
    else:
        q, sc = w8a16.quantize(hw.data)
        nb = q.numel() + 2 * sc.numel()
        q, sc = w8a16.maybe_marlin(q, sc)            # K31_W8_MARLIN: Marlin's layout where it measured faster
    head._k31_w8h = (q, sc, hw.shape[0])
    hcls = type(head.quant_method)
    if not getattr(hcls, "_k31_w8h", False):
        orig_h = hcls.apply

        def head_apply(self, layer, x, bias=None, _orig=orig_h):
            w8 = getattr(layer, "_k31_w8h", None)
            if w8 is not None and getattr(layer, "_k31_w8_only", False):     # (hbmfree.py: the BF16 weight is gone)
                y = w8[0](x.reshape(-1, x.shape[-1]), gemv=x.shape[:-1].numel() <= 64).view(*x.shape[:-1], -1)
                return y if bias is None else y + bias
            if (HEAD_W8 or _DRAFT_HEAD[0] or getattr(layer, "_k31_w8h_all", False)) and w8 is not None and \
                    x.dim() == 2 and x.shape[0] <= 16 and x.dtype == torch.bfloat16:
                from . import w8a16 as _w
                y = _w.linear(x.contiguous(), w8[0], w8[1])
                return y if bias is None else y + bias
            return _orig(self, layer, x, bias)
        hcls.apply = head_apply
        hcls._k31_w8h = True
    torch.cuda.empty_cache()
    _LOG(f"LM head {tuple(hw.shape)}: {'int8' if i8 else 'FP8 W8A16'} copy ({nb / 1e9:.2f} GB"
         f"{', Marlin' if sc is None and not i8 else ''}) for "
         f"{'every call' if HEAD_W8 else 'the drafter'}")
    return True


def _draft_w8(model) -> None:
    """K31_DRAFT_W8: FP8 W8A16 copies of the drafter's matching BF16 linears, and their apply on w8a16 (<= 16 rows)."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from . import w8a16
    n, nbytes = 0, 0
    classes = set()
    kept = []
    for name, sub in (model.named_modules() if DRAFT_W8 else ()):
        if not isinstance(sub, LinearBase) or "kv_b_proj" in name or \
                not ("*" in DRAFT_W8_LAYERS or any(p in name for p in DRAFT_W8_LAYERS)):
            continue
        w = getattr(sub, "weight", None)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[1] % w8a16.GK or \
                not isinstance(sub.quant_method, UnquantizedLinearMethod):
            continue
        from . import w8i
        if W8I_DRAFT and w8i.supported(*w.shape):    # K31_W8I_DRAFT: the int8 GEMV (faster than BF16 on every shape)
            q, sc = w8i.I8W(w.data), None
            nbytes += q.nbytes
        else:
            if not w8a16.faster_than_bf16(*w.shape):  # only where the benchmark measured W8A16 faster than BF16
                kept.append(f"{name.split('.')[-1]} {tuple(w.shape)}")
                continue
            q, sc = w8a16.quantize(w.data)
            nbytes += q.numel() + 2 * sc.numel()
            q, sc = w8a16.maybe_marlin(q, sc)        # K31_W8_MARLIN: Marlin's layout where it measured faster
        sub._k31_w8d = (q, sc, w.shape[0])
        classes.add(type(sub.quant_method))
        n += 1
    for cls in classes:                     # UnquantizedLinearMethod and any subclass with its own apply
        if getattr(cls, "_k31_w8d", False):
            continue
        orig_apply = cls.apply

        def apply(self, layer, x, bias=None, _orig=orig_apply):
            w8 = getattr(layer, "_k31_w8d", None)
            if w8 is not None and getattr(layer, "_k31_w8_only", False):     # (hbmfree.py: the BF16 weight is gone)
                y = w8[0](x.reshape(-1, x.shape[-1]), gemv=x.shape[:-1].numel() <= 64).view(*x.shape[:-1], -1)
                return y if bias is None else y + bias
            if w8 is not None and x.dim() == 2 and x.shape[0] <= 16 and x.dtype == torch.bfloat16:
                from . import w8a16 as _w
                y = _w.linear(x.contiguous(), w8[0], w8[1])
                return y if bias is None else y + bias
            return _orig(self, layer, x, bias)
        cls.apply = apply
        cls._k31_w8d = True
    if DRAFT_W8_HEAD and hasattr(model, "compute_draft_logits"):
        head = getattr(model, "lm_head", None)
        if _head_w8(head):
            hw = head.weight
            orig_cdl = model.compute_draft_logits

            def compute_draft_logits(hidden_states, _orig=orig_cdl):
                _DRAFT_HEAD[0] = True                 # only the drafter's call takes the FP8 copy of the shared head
                try:
                    return _orig(hidden_states)
                finally:
                    _DRAFT_HEAD[0] = False
            model.compute_draft_logits = compute_draft_logits
            _LOG(f"drafter head: base logits from an FP8 W8A16 copy of the shared lm_head {tuple(hw.shape)}")
    if MARKOV_I8:
        w2 = getattr(getattr(getattr(model, "model", None), "markov_head", None), "markov_w2", None)
        if not W8I_DRAFT or not _head_w8(w2):
            _LOG("K31_MARKOV_I8: off (no BF16 markov_w2, or not K31_W8I_DRAFT)")
        else:
            w2._k31_w8h_all = True
            _LOG(f"K31_MARKOV_I8: the Markov bias from an int8 copy of markov_w2 {tuple(w2.weight.shape)}")
    torch.cuda.empty_cache()
    _LOG(f"drafter W8A16: {n} linears ({nbytes / 1e9:.2f} GB of FP8 copies) matching {DRAFT_W8_LAYERS}, classes "
         f"{sorted(c.__name__ for c in classes)}; kept BF16 (not measured faster): {sorted(set(kept))}")


def _patch_gate(module) -> None:
    from . import routerv2
    if not (ROUTER_GEMV or ROUTER_LEAN or routerv2.ON):
        return
    cls = module.GateLinear
    if getattr(cls, "_k31", False):
        return
    orig = cls.forward
    _GATE_ORIG[0] = orig

    def forward(self, x):
        w = getattr(self, "weight", None)
        if routerv2.ON and self.out_dtype == torch.float32 and getattr(self, "bias", None) is None:
            y = routerv2.route(self, x)              # K31_ROUTER_V2 (None: not this call)
            if y is not None:
                return (y, None) if getattr(self, "return_bias", True) else y
        if ROUTER_LEAN and w is not None and self.out_dtype == torch.float32 and getattr(self, "bias", None) is None:
            from . import router16
            y = router16.route(x, w)
            if y is not None:
                return (y, None) if getattr(self, "return_bias", True) else y
        if ROUTER_GEMV and x.dim() == 2 and x.shape[0] <= 16 and x.dtype == torch.bfloat16 and w is not None and \
                w.dtype == torch.bfloat16 and getattr(self, "is_unquantized", False) and \
                self.out_dtype == torch.float32 and w.shape[1] % 128 == 0 and getattr(self, "bias", None) is None:
            from . import w8a16
            y = w8a16.linear16(x.contiguous(), w)
            return (y, None) if getattr(self, "return_bias", True) else y
        return orig(self, x)
    cls.forward = forward
    cls._k31 = True
    _LOG("router gate: decode-size calls by " + ("k31rt.cu (K31_ROUTER_V2)" if routerv2.ON else
                                                 "router16 (K31_ROUTER_LEAN, once checked at load)" if ROUTER_LEAN
                                                 else "w8a16.linear16 (split-K, float32 logits)"))


# K31_WARM_SIZES=T1,T2,... (start-up; rows; unset = off; docs/prefill.md "The end of a prompt"): after vLLM's own warm-up
# and graph capture, one dummy prompt forward of each size, on this station alone (the lockstep does not serve yet and the
# residency holds), so that the kernels a piece of that size needs are loaded before the first request. MegaMoE's kernel
# is a template of its tile height, which follows a call's rows (8 to 240), and of the layer's expert count: the builds
# stay in the kernel cache across starts, but each process loads a build at its first use (window PF15R, station B: the
# first 6,080-row piece 1,380 ms against 1,147-1,157 for the next three; window PC1a: 4,032 rows 1,132 against 753-881).
# vLLM's own warm-up only runs the largest size. A dummy forward builds no attention metadata, so the attention's own
# kernels still load at their first use.
WARM_SIZES = [int(x) for x in os.environ.get("K31_WARM_SIZES", "").split(",") if x.strip()]


def _warm_sizes(worker) -> None:
    """K31_WARM_SIZES: the dummy prompt forwards (see above); a failure stops the warm-up and is logged, not raised."""
    if not WARM_SIZES:
        return
    runner = worker.model_runner
    cap = int(worker.vllm_config.scheduler_config.max_num_batched_tokens)
    t0, done = time.time(), []
    for T in WARM_SIZES:
        if not 1 <= T <= cap:
            _LOG(f"K31_WARM_SIZES: {T} rows is outside 1..{cap} (the scheduler's largest step): skipped")
            continue
        try:
            t = time.time()
            runner._dummy_run(T, skip_eplb=True, remove_lora=False,        # (as vLLM's own warm-up calls it)
                              randomize_inputs=getattr(worker, "randomize_dummy_inputs", False))
            torch.cuda.synchronize()
            done.append(f"{T} rows {time.time() - t:.2f} s")
        except Exception as ex:                                      # noqa: BLE001  (a warm-up never stops a start)
            _LOG(f"K31_WARM_SIZES: the dummy forward of {T} rows failed ({type(ex).__name__}: {ex}); the rest skipped")
            break
    _LOG(f"K31_WARM_SIZES: {len(done)} dummy prompt forwards in {time.time() - t0:.1f} s ({', '.join(done)})")


def _shelf_fill() -> None:
    """K31_SHELF=1 (shelf.py): the lo2 shelf, filled once vLLM's start-up is over (the KV cache, the drafter's pinned keys
    and values and the CUDA graphs are in place, so the host's available memory is what serving will have)."""
    from . import shelf
    if not shelf.ON:
        return
    if MODE != "staged" or not LAYERS:
        _LOG("K31_SHELF: the lo2 shelf needs the staged mode (K31_MODE=staged): left off")
        return
    layout = next(iter(LAYERS.values())).layout
    shelf.start(LAYERS, layout, HI2, selfcheck=SELFCHECK)


def _band_idle_start() -> None:
    """K31_BAND_IDLE_S: the thread that parks the RTX band's service kernel while no step runs (from the end of
    start-up on: the warm-up steps and graph capture never meet a kernel parked this way)."""
    if BAND_IDLE_S <= 0 or _BULK[0] is None or _BAND.get("idle_thread") is not None:
        return
    import threading

    def idle() -> bool:
        return not _IN_EXEC[0] and time.time() - _LAST_STEP[0] >= BAND_IDLE_S

    def loop() -> None:
        look = min(max(BAND_IDLE_S / 4, 0.25), 5.0)
        while True:
            time.sleep(look)
            b = _BULK[0]
            try:
                if b is not None and idle() and b.park_if(idle):
                    if b.idle_parks <= 3 or b.idle_parks % 100 == 0:
                        _LOG(f"band idle: no step for {BAND_IDLE_S:g} s, the RTX's service kernel parked "
                             f"(idle park {b.idle_parks}); the next decode step restarts it")
            except Exception as ex:                              # noqa: BLE001  (the next step's set_mode reports)
                _LOG(f"band idle: park failed ({type(ex).__name__}: {ex})")

    _LAST_STEP[0] = time.time()
    t = threading.Thread(target=loop, name="k31-band-idle", daemon=True)
    _BAND["idle_thread"] = t
    t.start()
    _LOG(f"band idle: the RTX's service kernel parks after {BAND_IDLE_S:g} s without a step (K31_BAND_IDLE_S)")


def _patch_worker(module) -> None:
    """The residency starts ticking when the worker's start-up (profile run, kernel warm-up steps, graph capture; or
    the eager path) is over: residency.start_serving, also when start-up fails part-way."""
    cls = getattr(module, "Worker", None)
    f = getattr(cls, "compile_or_warm_up_model", None)
    if f is None or getattr(f, "_k31", False):
        return

    def compile_or_warm_up_model(self, *a, **kw):
        try:
            out = f(self, *a, **kw)
            _warm_sizes(self)                                        # K31_WARM_SIZES (local, before serving)
            _shelf_fill()                                            # K31_SHELF (shelf.py), before serving
            return out
        finally:
            if _RES:
                _RES[0].start_serving()
                _LOG("residency: start-up over, promotions from here on follow real requests")
            if _LS[0] is not None:               # K31_LS: exchanges from here on (start-up's eager steps stay local)
                _LS[0].start_serving()
                if _DMODE.ON:                    # K31_DUO_MODES: HOME until the front starts an epoch
                    _DMODE.DUO.start(self.model_runner, _LS[0], _RES[0] if _RES else None, _VSPL[0])
            if os.environ.get("K31_ACC_LEDGER", ""):  # the ledger's flusher may make CUDA calls from here on
                from . import ledger
                ledger.serving()
            _band_idle_start()                       # K31_BAND_IDLE_S: idle parks from here on
    compile_or_warm_up_model._k31 = True
    cls.compile_or_warm_up_model = compile_or_warm_up_model


def _patch_scheduler(module) -> None:
    """K31_LS_GATE (measurements): whole groups of requests admitted together (lsgate.py). K31_LS_ADMIT: the lockstep's
    requests by the front's numbered commands, prompt and decode steps apart (lsadmit.py)."""
    from . import drafts, lsadmit, lsgate
    if drafts.ON:                                        # K31_DRAFTS_BY (innermost: it sees the requests a step may take)
        drafts.patch(module)
    lsgate.patch(module, _LOG)
    if lsadmit.ON:
        lsadmit.patch(module, _LOG)


PATCHES = {TARGET: _patch_moe, "vllm.v1.worker.gpu_worker": _patch_worker,
           "vllm.third_party.deep_gemm.utils.mlopart": _patch_mlopart,
           "vllm.model_executor.layers.fused_moe.router.gate_linear": _patch_gate,
           "vllm.model_executor.layers.quantization.online.fp8": _patch_fp8_online,
           "vllm.models.kimi_k3.nvidia.model": _patch_model,
           "vllm.models.kimi_k3.nvidia.kda": _patch_kda, "vllm.models.kimi_k3.nvidia.mla": _patch_mla,
           "vllm.models.kimi_k3.nvidia.dsa": _patch_dsa,
           "vllm.v1.worker.gpu.sample.prompt_logprob": lambda m: __import__(
               "k31_engine.force", fromlist=["patch_prompt_kl"]).patch_prompt_kl(m),
           **({"vllm.v1.worker.gpu.spec_decode.dspark.speculator": lambda m: __import__(
               "k31_engine.drafttopp", fromlist=["patch"]).patch(m)} if DRAFT_TOPP or DRAFT_ARGMAX else {}),
           # K31_PROMPT_FIRST_CHUNK (sched.py): a request's first prompt chunks capped, in the scheduler's split rule;
           # K31_PROMPT_TAIL / K31_PROMPT_JOIN (sched.py): the end of a prompt shaped there
           **({"vllm.v1.core.sched.scheduler": lambda m: __import__(
               "k31_engine.sched", fromlist=["patch"]).patch(m)}
              if any(int(x) > 0 for x in str(os.environ.get("K31_PROMPT_FIRST_CHUNK", "0") or "0").split(",")
                     if x.strip()) or os.environ.get("K31_PROMPT_TAIL", "") == "split"
              or int(os.environ.get("K31_PROMPT_JOIN", "0") or 0) > 0 else {}),
           **{r: _patch_runner for r in RUNNERS}}
# K31_LS_GATE / the request group tags (lsgate.py), after K31_PROMPT_FIRST_CHUNK's patch of the same module, if any
_prev_sg = PATCHES.get("vllm.v1.core.sched.scheduler")
PATCHES["vllm.v1.core.sched.scheduler"] = _patch_scheduler if _prev_sg is None else \
    (lambda m, _a=_prev_sg, _b=_patch_scheduler: (_a(m), _b(m)))
# K31_PROMPT_GRAPHS=8192,4096 (pgraphs.py): prompt chunks of these sizes from CUDA graphs; K31_PIECEWISE=0: no small ones
if _PG.SIZES or _PG.SMALL or _PG.TABLE:
    PATCHES["vllm.v1.worker.gpu.cudagraph_utils"] = _PG.patch_manager
# K31_LS_ADMIT: requests that the front's abort commands ended get their last message (lsadmit.py)
if os.environ.get("K31_LS_ADMIT", "0") == "1":
    PATCHES["vllm.v1.engine.core"] = lambda m: __import__("k31_engine.lsadmit", fromlist=["patch_core"]).patch_core(m)
# K31_LS_KDA_HEADS=1 (kdaheads.py): KDA state blocks that fill during decode stay out of the prefix cache
if _LSK.KDA_HEADS:
    _mgr = "vllm.v1.core.single_type_kv_cache_manager"
    _prev_kh = PATCHES.get(_mgr)
    _fn_kh = lambda m: __import__("k31_engine.kdaheads", fromlist=["patch_manager"]).patch_manager(m)   # noqa: E731
    PATCHES[_mgr] = _fn_kh if _prev_kh is None else (lambda m, _a=_prev_kh, _b=_fn_kh: (_a(m), _b(m)))
# K31_PROMPT_FOLD=1 (fold.py): a prompt's last 1-64 tokens read with its last piece, the KDA state at its last 64-token
# boundary saved from inside it: the scheduler's split rule (its innermost wrapper) and schedule (its outermost), the
# KDA groups' managers, the model runner and vLLM's checkpoint metadata
if os.environ.get("K31_PROMPT_FOLD", "0") == "1":
    from . import fold as _fold
    _sc = "vllm.v1.core.sched.scheduler"
    PATCHES[_sc] = lambda m, _a=PATCHES.get(_sc): (_fold.patch_split(m), _a(m) if _a is not None else None,
                                                    _fold.patch_schedule(m))
    for _name, _fn in (("vllm.v1.core.single_type_kv_cache_manager", _fold.patch_manager),
                       ("vllm.model_executor.layers.mamba.checkpoint", _fold.patch_checkpoint),
                       ("vllm.v1.worker.gpu.model_runner", _fold.patch_runner)):
        _prev = PATCHES.get(_name)
        PATCHES[_name] = _fn if _prev is None else (lambda m, _a=_prev, _b=_fn: (_a(m), _b(m)))
# K31_COMMIT_SIDE=1 (commitside.py; round 7, item 3): a decode step's postprocess_state (RecoverSSM's KDA state commit,
# the align postprocess) beside the drafter
if os.environ.get("K31_COMMIT_SIDE", "0") == "1":
    _prev_cs = PATCHES.get("vllm.v1.worker.gpu.model_states.mamba_hybrid")
    _fn_cs = lambda m: __import__("k31_engine.commitside", fromlist=["patch"]).patch(m)   # noqa: E731
    PATCHES["vllm.v1.worker.gpu.model_states.mamba_hybrid"] = _fn_cs if _prev_cs is None else \
        (lambda m, _a=_prev_cs, _b=_fn_cs: (_a(m), _b(m)))
# K31_MARKOV_FUSE=1 (markovfuse.py; round 7, item 3): each draft step's Markov bias + add as one launch (after the
# draft top-p's patch of the same module, if any)
if os.environ.get("K31_MARKOV_FUSE", "0") == "1":
    _prev_mf = PATCHES.get("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
    _fn_mf = lambda m: __import__("k31_engine.markovfuse", fromlist=["patch"]).patch(m)   # noqa: E731
    PATCHES["vllm.v1.worker.gpu.spec_decode.dspark.speculator"] = _fn_mf if _prev_mf is None else \
        (lambda m, _a=_prev_mf, _b=_fn_mf: (_a(m), _b(m)))
# K31_COMMIT_F32=1 (commitf32.py; round 7, item 3): the FP32 KDA state commit through the image's CuTe KdaCommitF32
if os.environ.get("K31_COMMIT_F32", "0") == "1":
    _prev_cf = PATCHES.get("vllm.models.kimi_k3.nvidia.ops.recoverssm")
    _fn_cf = lambda m: __import__("k31_engine.commitf32", fromlist=["patch"]).patch(m)   # noqa: E731
    PATCHES["vllm.models.kimi_k3.nvidia.ops.recoverssm"] = _fn_cf if _prev_cf is None else \
        (lambda m, _a=_prev_cf, _b=_fn_cf: (_a(m), _b(m)))
# K31_COMMIT_CAP=P (commitcap.py; docs/between-forwards.md item 1): the Triton KDA state commit on at most P programs
# per value block and request, looping over the layer-head tiles, so the drafter runs beside it (bit-equal)
if int(os.environ.get("K31_COMMIT_CAP", "0") or 0) > 0:
    _prev_cc = PATCHES.get("vllm.models.kimi_k3.nvidia.ops.recoverssm")
    _fn_cc = lambda m: __import__("k31_engine.commitcap", fromlist=["patch"]).patch(m)   # noqa: E731
    PATCHES["vllm.models.kimi_k3.nvidia.ops.recoverssm"] = _fn_cc if _prev_cc is None else \
        (lambda m, _a=_prev_cc, _b=_fn_cc: (_a(m), _b(m)))
# K31_COMMIT_CUDA=1 (kdacommit.py; docs/kda-commit.md): the KDA state commit and its convolution compaction as one CUDA
# kernel at memory speed, in the place of the two Triton kernels (K31_COMMIT_CAP and K31_COMMIT_F32 then do nothing)
if os.environ.get("K31_COMMIT_CUDA", "0") == "1":
    PATCHES["vllm.models.kimi_k3.nvidia.ops.recoverssm"] = lambda m: __import__(
        "k31_engine.kdacommit", fromlist=["patch"]).patch(m)
# K31_ROUTER_SPLITK="S,N" (round 7 item 4's other form; changes bits, so only for a rot32-checked arm): GateLinear's
# cuteDSL ll_bf16 router GEMV (7,168 -> 896, float32 logits) at split-K S with N stages for calls of 5-16 rows, where
# the image's tuned table has no entry for the shape and runs its default (6, 4). FC2's bench_chain4 (T 5): router +
# latent down 8.90 us at (2, 6) against 12.2 at (6, 4); the logits not bit-equal to (6, 4)'s, the same picks on its
# rows. Written into the arch's tuned table when the module is imported, before vLLM's warm-up compiles the configs.
ROUTER_SPLITK = os.environ.get("K31_ROUTER_SPLITK", "")


def _patch_router_splitk(module) -> None:
    try:
        s_, n_ = (int(v) for v in ROUTER_SPLITK.split(","))
    except ValueError:
        _LOG(f"K31_ROUTER_SPLITK={ROUTER_SPLITK!r}: not 'S,N' (split-K, stages): off")
        return
    tbl = module._arch_tuned_configs()[1]
    if not any(tbl is getattr(module, n, None) for n in ("_SM100F_TUNED_SPLITK_CONFIGS", "_SM90_TUNED_SPLITK_CONFIGS")):
        _LOG("K31_ROUTER_SPLITK: ll_bf16 keeps no tuned split-K table for this device: off")
        return
    tbl.setdefault((7168, 896), {}).update({m: (s_, n_) for m in range(5, 17)})
    _LOG(f"K31_ROUTER_SPLITK: the router GEMV (7168 -> 896) at split-K {s_}, {n_} stages for 5-16 rows (the image's "
         f"default {module._DEFAULT_SPLITK_CONFIG}); changes the logits' bits")


if ROUTER_SPLITK:
    PATCHES["vllm.model_executor.kernels.linear.cute_dsl.ll_bf16"] = _patch_router_splitk
# K31_KV_HOST=1 (k31.sh KV_HOST_GB=N): a second level of the prefix cache in host memory (kvtier.py). Its patches join
# the table; one on a module that already has an entry runs after that entry.
if os.environ.get("K31_KV_HOST", "0") == "1":
    from . import kvtier as _kvtier
    for _name, _fn in _kvtier.patches().items():
        _prev = PATCHES.get(_name)
        PATCHES[_name] = _fn if _prev is None else (lambda m, _a=_prev, _b=_fn: (_a(m), _b(m)))
# K31_DRAFT_KV_HOST=1 (draftkv.py; k31.sh's CONTEXT=1M turns it on): the drafter's keys and values in pinned host memory,
# read in place over C2C; a KV block on the GPU then holds the DSA layers' pages only. Needs K31_DRAFT_FULL_KV=1 (the
# drafter's layers share the MLA layers' block table). Its patches run after an existing entry.
if os.environ.get("K31_DRAFT_KV_HOST", "0") == "1":
    if not DRAFT_FULL_KV:
        raise RuntimeError("K31_DRAFT_KV_HOST=1 needs K31_DRAFT_FULL_KV=1 (the profiles' setting): the drafter's layers "
                           "share the MLA layers' blocks, and only their pages move to host memory")
    from . import draftkv as _draftkv
    for _name, _fn in _draftkv.patches().items():
        _prev = PATCHES.get(_name)
        PATCHES[_name] = _fn if _prev is None else (lambda m, _a=_prev, _b=_fn: (_a(m), _b(m)))
# K31_SSM_CHECK=1 (test servers only, ssmcheck.py): with --use-replayssm, the KDA states the commit writes are checked
# against per-row slots from vLLM's native kernel for a few layers. Its patches run after an existing entry.
if os.environ.get("K31_SSM_CHECK", "0") == "1":
    from . import ssmcheck as _ssmcheck
    for _name, _fn in _ssmcheck.patches().items():
        _prev = PATCHES.get(_name)
        PATCHES[_name] = _fn if _prev is None else (lambda m, _a=_prev, _b=_fn: (_a(m), _b(m)))


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        exec_module = spec.loader.exec_module

        def wrapped(module, _exec=exec_module, _name=name):
            _exec(module)
            PATCHES[_name](module)

        spec.loader.exec_module = wrapped
        return spec


def install() -> None:
    if MODE not in ("hbm", "staged"):
        raise RuntimeError(f"K31: mode {MODE!r} is not built (hbm, staged)")
    if os.environ.get("K31_TIMING", "0") == "1":     # GPU time of every CUDA graph replay, logged every 30 s
        from . import timing
        timing.install()
    if os.environ.get("K31_MEM_SNAPSHOT", "0") == "1":   # graph captures and torch's memory snapshot (memgraphs.py)
        try:
            from . import memgraphs
            memgraphs.install()
        except Exception as ex:                          # noqa: BLE001
            sys.stderr.write(f"K31 K31_MEM_SNAPSHOT: not installed ({type(ex).__name__}: {ex})\n")
    for name, fn in PATCHES.items():
        if name in sys.modules:
            fn(sys.modules[name])
    sys.meta_path.insert(0, _Finder())
