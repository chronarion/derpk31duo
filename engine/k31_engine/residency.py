"""Adaptive residency for mode staged: swaps experts into and out of each layer's resident HBM rows at a bounded
rate, the engine's version of the runner's budgeted promotion (k31/policy.py `promote`).

Inputs (device, written by unitk inside every MoE call): per layer the decayed scores of all 896 experts (decay per
token, + squared routing weight per pick) and pick counts (resident, staged, cut, all).
Each tick (after a step's sample_tokens, on the engine thread, never waiting for the GPU):
  1. promotions whose copy has landed are mapped in: their row-map word is written on the main stream (later steps
     route the expert's picks to its row);
  2. the scores of an earlier step (a pinned D2H ring, read only once its copy has landed) give, per layer with
     credit (K31_PROMOTE per layer per step), swaps: the strongest-scored expert of the ideal top-S that is not
     resident against the weakest-scored resident row not in flight, if it scores more;
  3. a swap first unmaps the victim (its row-map word -> -1 on the main stream, so no later step reads the row; it
     can still be staged from the bank), records an event, and hands the new expert to a reader thread: it preads the
     expert's six tensors from the official shards (NVMe), waits for the event on its own stream, writes them into the
     row with the module's kernel-layout loader, and records a done event (1);
  4. starts this step's D2H copy of the scores and counts.
Weights are read-only: eviction never writes back. Logs every 30 s: picks resident / staged / cut, promotions, NVMe
read rate.
"""
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import h2dk, restrace, shelf, storeio

RING = 4
MAX_FLIGHT = int(os.environ.get("K31_PROMOTE_FLIGHT", "16"))      # promotions in flight over all layers
MERGE_BLOCKS = int(os.environ.get("K31_MERGE_BLOCKS", "152"))     # the merge runs between steps: all SMs
# the write-back extract's grid (11-18 sweep, bench_merge_blocks.py: merge 11.4 -> 8.2 us and extract 8.5 -> 6.4 us at
# 1216 blocks, byte-identical output; both grid-stride loops hold one 16 B load per thread in flight)
EXTRACT_BLOCKS = int(os.environ.get("K31_EXTRACT_BLOCKS", "152"))
BANK_FLIGHT = int(os.environ.get("K31_BANK_FLIGHT", "32"))        # bank refills in flight over all layers
LOG_S = float(os.environ.get("K31_RES_LOG_S", "30"))              # seconds between the residency's log lines
# K31_RES_LAYER_DUMP=1: at each log line, the per-layer counters since start go to K31_RES_LAYER_DIR (default /kl)
# as res-layers-ROLE.npz (ROLE: K31_LS, else x; replaced each time): "stats" [layers, 6] = picks resident, staged,
# cut (the mean, the RTX band among them), all picks, MegaMoE distinct experts summed over calls, calls; "band"
# [layers, 3] = picks the RTX band served, picks past a call's 16 band experts, all picks; "t" the time
LAYER_DUMP = os.environ.get("K31_RES_LAYER_DUMP", "0") == "1"
LAYER_DIR = os.environ.get("K31_RES_LAYER_DIR", "/kl")
# RTX band swaps (K31_BAND_SWAP=1): a band expert promoted to a native row hands its band slot to the evicted native
# expert; the sidecar enters that record (~1 ms each, one at a time) and the band map changes when it acks
BAND_SWAP = os.environ.get("K31_BAND_SWAP", "0") == "1"
# K31_BAND_FEED=P: per layer and accepted token P credits of band entries; with a
# credit, the strongest-scored expert that has a bank record, no native row and no band slot replaces the weakest-scored
# band member if it scores 10% more (at most 2 per layer per tick). The victim is unmapped at once, the entry is posted
# once the GPU is past this tick's map write, the entrant is mapped when the sidecar acks, and the victim gets the
# entrant's freed bank slot (a refill from NVMe), so the band holds the experts just under the native set and the bank
# the tier below. Needs the sidecar's command ring (created for K31_BAND_SWAP or K31_BAND_FEED).
BAND_FEED = float(os.environ.get("K31_BAND_FEED", "0") or 0)
# K31_BULK_RES_PAUSE (runtime flag, flags.py; empty = off): while the RTX band is parked for bulk requests (a prompt
# step is being read: hook sets bulk_mode to band.Bulk's mode), the ticks start none of the listed kinds of new work:
# "feed" (score-fed band entries, and the bank refills that follow acknowledged entries), "bank" (bank refills),
# "swaps" (promotions into HBM rows). Their credit keeps accruing to its usual cap, work in flight lands as before, and
# decode ticks are unchanged: the tiers still follow the conversation, a little later. During a prompt the RTX reads the
# chunk's band picks (~42% of an 8K step waits for it: W2 / PA, 12-06) while the feed enters records into the same
# band and the refills and promotions read the record store (~50 ms per record then, ~13 ms at decode).
BAND_FEED_MARGIN = float(os.environ.get("K31_BAND_FEED_MARGIN", "1.1"))
BAND_SWAP_FLIGHT = int(os.environ.get("K31_BAND_SWAP_FLIGHT", "64"))
# K31_PROMOTE_BAND_MARGIN: a band member (served on time from the RTX) is promoted to HBM only if it
# outscores the weakest resident expert by this factor: the hand-off costs two NVMe records and a band entry for a
# tenth of what a bank -> band entry buys (78% of promotions and 52% of band entries were hand-offs, fw 11-18)
PROMOTE_BAND_MARGIN = float(os.environ.get("K31_PROMOTE_BAND_MARGIN", "1.0"))
# K31_FADV_RANDOM=1: the residency's record reads (promotions, refills) without the kernel's read-ahead: a 9.3 / 17.6 MB
# record read pulled ~1.2 MB more past its end (~1.6 GB/s of the one model drive). K31_ODIRECT=1: O_DIRECT record reads
# instead (storeio.py: no read-ahead and no page cache; the drive gets the whole record at once)
FADV_RANDOM = os.environ.get("K31_FADV_RANDOM", "0") == "1"
# K31_CAPTURE_DRAIN_S: before CUDA graph capture, wait up to this long for the reader threads' jobs (vLLM's kernel
# warm-up runs real steps right before capture, and their ticks start promotions); a reader thread's CUDA calls during
# the capture would invalidate it. 0 turns the wait off (testing)
CAPTURE_DRAIN_S = float(os.environ.get("K31_CAPTURE_DRAIN_S", "120"))
# K31_READ_LAG_S: reads in flight are capped so a promotion decided now lands within about this long (the readers'
# measured job time sets the cap; a fast drive keeps K31_PROMOTE_FLIGHT / K31_BANK_FLIGHT, a slow one queues less and
# its promotions stay current instead of landing seconds after the routing moved on)
READ_LAG_S = float(os.environ.get("K31_READ_LAG_S", "0.25"))
# K31_HOLD_STARTUP=0 (testing): tick during vLLM's start-up steps as before 1.3 (graph capture still waits for reads)
HOLD_STARTUP = os.environ.get("K31_HOLD_STARTUP", "1") == "1"
# K31_HAND_FEED=1: a band member promoted to HBM frees its band slot (per-layer free list) instead of
# taking the evicted expert in (a hand-off: an NVMe read for the band and a refill, ~2.1 GB/s); the evicted expert
# goes to the bank by the write-back path; _band_feed fills free slots first with the layer's best bank candidate
# (no victim, no margin), and on the ack that entrant's bank slot is freed for the refills
HAND_FEED = os.environ.get("K31_HAND_FEED", "0") == "1"
# K31_CREDIT_WEIGHTS=FILE ({"layers": {"<layer>": w}}, mean 1): promotion, bank and feed credit accrue per layer x w,
# and the "largest gains first" orders use w x gain (the pipeline is capacity-bound, layers' gains differ)
CREDIT_WEIGHTS = os.environ.get("K31_CREDIT_WEIGHTS", "")
# K31_BAND_RING=R (> 0): a band entrant that holds a Grace bank record enters from it: a
# worker copies the record into a row of the sidecar's /dev/shm ring (<segment>.rec, R rows, created and pinned by the
# sidecar) and the entry is posted with rec = row + 1, so the sidecar reads nothing from the model drive for it; the
# bank slot is held (bank_ref) during the copy and the row is free again at the acknowledgement. Entrants without a
# record (hand-offs) still come from the drive. Must match the sidecar's K31_BAND_RING (k31.sh passes it).
BAND_RING = int(os.environ.get("K31_BAND_RING", "0") or 0)
# K31_RES_STREAM=1: the tick's GPU work (write-back extracts, promotion merges, the three map writes) on its own stream,
# started after the forward in flight and joined by the next CUDA graph replay (or, without one, by the first MoE
# layer's call): the target head, the sampler and the drafter, which read neither expert rows nor the maps, run beside
# it instead of behind it (~0.1-0.2 ms per step). Every write still follows the forward that might read the old state,
# and the next forward still follows every write.
# K31_RES_STREAM=2 (round 7, item 3): as 1, and the drafter's graph replays do not join the tick's work: only the
# target model's next forward does. The drafter reads no expert row and no map, so the merges and extracts (~0.28 ms per
# step in E1's e0 trace, serialized before the target head as served) can run beside the head, the sampler and the
# drafter's latency-bound layers instead of ahead of the drafter (hook: the speculator's propose runs with _NOJOIN set).
RES_STREAM = os.environ.get("K31_RES_STREAM", "0") in ("1", "2")
RES_STREAM_DRAFT = os.environ.get("K31_RES_STREAM", "0") == "2"
_NOJOIN = [False]                    # set while the drafter proposes (K31_RES_STREAM=2): its replays skip the join
# K31_WB_LATE=1: a tick's write-backs start their copies into the bank (9 MB each from HBM to Grace memory, about 28 us) only
# once the step's sampling is launched, so they run beside the KDA state commit and the drafter instead of the sampler.
# On the GPU-to-Grace link they delay every fence, doorbell and host-memory access of other kernels: under K31_LS_VSPLIT,
# whose half head is too short to hide them, the sampler's exchanges took 30-50 us instead of 11
# (docs/between-lockstep.md 8). The extracts, the map writes and the slots' bookkeeping stay at the tick; a step that
# samples nothing leaves its copies to the next tick's start.
WB_LATE = os.environ.get("K31_WB_LATE", "0") == "1"
# K31_BANK_OWN=1 (the lockstep only; docs/bank-own.md): the bank holds every expert this station owns, for good (hook's
# rowmap fills it). Nothing is written back, extracted or refilled (K31_BANK_EXCL, K31_BANK_PROMOTE have no effect on the
# ticks); the device's bank map only leaves out the experts that are in the RTX's band.
BANK_OWN = os.environ.get("K31_BANK_OWN", "0") == "1"
# K31_LAND_MAX=N (0: no limit): at most N promotions land (merge into their rows) per tick, the oldest first; the rest land
# at the next ones. A tick's merges all run before the next forward, beside the drafter, and reads tend to finish in
# bunches (p50 15, p90 21, up to 48 a tick in L14a): in the lockstep each step takes the slower station's, so spreading a
# bunch over two steps saves time though the work stays the same.
LAND_MAX = int(os.environ.get("K31_LAND_MAX", "0") or 0)
# K31_MERGE_CPU=1 (docs/merge-cpu.md): a promotion's reader thread puts the expert's row together on its core and copies it
# straight into the row in HBM (cpumerge.py): no merge kernel between the forwards, no record buffers in HBM. A row is free for
# that from the tick that submits the job: the evicted expert leaves the row map there (K31_RES_DET's ticks keep it until the
# landing otherwise). Needs K31_BANK_OWN=1, or no write-back (K31_BANK_EXCL): those read the old row at the landing.
MERGE_CPU = os.environ.get("K31_MERGE_CPU", "0") == "1"
# K31_RES_DET=P,D (the sharded lockstep): what is resident when is a function of the pick stream and the tick count
# only. Decisions at every P-th decode tick (execute_model ticks since serving began; the prompt path's ticks do
# nothing in this mode), from the scores copied at the tick before (waited for), with fixed budgets (no caps from
# measured read times, no pauses); every job decided at tick S lands at tick S + D exactly: that tick waits for its
# reads, band acknowledgements and write-backs (normally long done) and applies them in a fixed order, and nothing
# lands early. A promotion's victim keeps its row until the promotion lands (its unmap, the merge and the new map are
# one tick's writes, in stream order), so a lead of D ticks costs no row.
DET = tuple(int(v) for v in os.environ.get("K31_RES_DET", "").split(",") if v.strip()) or None
if DET is not None and (len(DET) != 2 or DET[0] < 1 or DET[1] < 1):
    raise RuntimeError(f"K31_RES_DET={os.environ.get('K31_RES_DET')}: P,D with P, D >= 1")
# K31_RES_PLAN=1 (round 9, docs/residency-plan.md; needs K31_LS, K31_RES_DET and K31_SCORE_INT): the exact tier of both
# universes is one replicated plan (owner.Plan) that both stations compute from the unmasked accepted picks' integer
# scores, ticked once per forward: this station realizes its own universe's decisions (reads, landings) and only keeps
# the peer's planned set. The plan never reads anything measured; the realization may run behind it, never ahead.
# K31_RES_DET_SOFT=1 (the default with the plan): a promotion or bank refill whose read is not done at its landing tick
# lands at the first tick after its read instead of the tick waiting for it (a late read lowers that expert's tier for a
# few steps and never stalls a step), and a band entry the sidecar has not acknowledged by its tick lands at the first
# tick after the acknowledgement (band, bank and staging are this station's own: no replicated state waits); counted
# as late landings and ticks late. 0: the strict wait (two runs repeat). A short lead (K31_RES_DET=3,3) needs it: L9a's
# served band ran 64 entries in flight, about 6 ticks each.
# K31_RES_PLAN_RANK: the shared rank file both start sets are cut from (by the owner table).
PLAN = os.environ.get("K31_RES_PLAN", "0") == "1"
DET_SOFT = os.environ.get("K31_RES_DET_SOFT", "1" if PLAN else "0") == "1"
PLAN_RANK = os.environ.get("K31_RES_PLAN_RANK", "/rank/rank-pass1.json")
# K31_RES_PLAN_FLIGHT: the plan's swaps pending per universe (a session constant both stations must share, like
# K31_RES_DET, K31_PROMOTE and the credit weights: all of them are in the plan hash); this station's read buffers
# (K31_PROMOTE_FLIGHT) may be more, so late reads queue without slowing the plan
PLAN_FLIGHT = int(os.environ.get("K31_RES_PLAN_FLIGHT", "48") or 48)
# K31_RES_PLAN_TRACE=1 (diagnostic): every decision's inputs, (tick, tokens credited, a 32-bit fingerprint of the
# scores, the plan hash after it), logged in one line per residency log interval, so two stations' logs show the first
# tick whose inputs differ
PLAN_TRACE = os.environ.get("K31_RES_PLAN_TRACE", "0") == "1"
# K31_RES_PROMPT=1 (start-up, off by default; with K31_RES_PLAN): the plan also decides at the tick after every forward
# that read at least K31_RES_PROMPT_ROWS (512) prompt rows, with its own budget: K31_RES_PROMPT_FLIGHT (768) swaps pending
# per universe, K31_RES_PROMPT_ROUNDS (10) per layer, landing K31_RES_PROMPT_LEAD (1) tick later (owner.Plan's prompt;
# all four in the plan hash). Both stations count the same prompt rows per forward (hook: eager_total), so they decide
# alike. With it the tick that decides waits for the previous forward's scores before it lands what is due, so a swap
# decided after chunk k is read during chunk k + 1 and lands for chunk k + 2 (window PT1, 12-12: without it the exact
# tier stayed at 27% of a long prompt's routing weight where one station's in-chunk ticks reach 46%). Its reads need
# their own landing buffers: K31_PROMOTE_FLIGHT of at least K31_RES_PROMPT_FLIGHT, with K31_MERGE_CPU=1 (no HBM buffers).
RES_PROMPT = os.environ.get("K31_RES_PROMPT", "0") == "1"
# K31_RES_PROMPT_SUB (MoE layers, default 8; 0 = off; with K31_RES_PROMPT): inside a prompt forward, a realization-only
# sub-tick every that many MoE layers (det_prompt_sub, from prompt_path._tick): it lands the promotions due by this forward
# whose reads are done, frees their buffers and starts the plan's waiting swaps, so the HBM buffers are used several times
# a chunk (window PB1, 12-12: realized at the forward ticks alone, a prompt landed ~24-96 promotions a chunk). It decides
# nothing: the plan, and so the plan word, is the same on both stations whatever lands where.
PROMPT_SUB = int(os.environ.get("K31_RES_PROMPT_SUB", "8") or 0) if RES_PROMPT else 0
# K31_RES_PROMPT_SAME=1 (start-up, with K31_RES_PROMPT_SUB; off by default): a swap a sub-tick starts may land at a later
# sub-tick of the same forward (its landing floor is this forward's tick, not the next one), so a buffer can serve several
# promotions a chunk (window PB2, 12-12: without it each of the 96 buffers landed one promotion a chunk). Why the stations
# still agree: decisions are made only at the forward ticks, by owner.Plan, from the previous forward's scores and the
# per-forward prompt rows, which both stations hold bit for bit; det_prompt_sub calls no Plan method, and _plan_start_waiting
# only reads the plan's members and coming sets (_plan_stray) and writes this station's own state (its waiting swaps, rows,
# maps, jobs). The plan hash covers the plan's state alone, so where, when or whether a station lands a swap changes only
# the precision of its own partial sums, never the plan word.
# K31_RES_PROMPT_LAG (sub-ticks, default 1): how many sub-ticks the host may run ahead of the GPU in a prompt forward
# (each sub-tick first waits for the GPU to pass the sub-tick LAG before it): with sub-ticks every 4 layers, 2 keeps the
# 8-layer lead of sub-ticks every 8 with 1.
PROMPT_SAME = RES_PROMPT and os.environ.get("K31_RES_PROMPT_SAME", "0") == "1"
PROMPT_LAG = max(1, int(os.environ.get("K31_RES_PROMPT_LAG", "1") or 1))
PROMPT_PLAN = (int(os.environ.get("K31_RES_PROMPT_ROWS", "512") or 512),
               int(os.environ.get("K31_RES_PROMPT_FLIGHT", "768") or 768),
               int(os.environ.get("K31_RES_PROMPT_ROUNDS", "10") or 10),
               int(os.environ.get("K31_RES_PROMPT_LEAD", "1") or 1))
# K31_RES_PROMPT_NOW=1 (start-up, off by default; with K31_RES_PROMPT): the tick after a prompt forward decides from that
# forward's own scores, not from the forward's before it: the tick snapshots the scores and waits for the GPU to finish the
# forward (the host stops running ahead there once a piece, for about the decision's host time), and a swap decided after
# piece k is read and lands during piece k + 1 instead of k + 2. Only piece 0 then reads none of the prompt's own
# promotions (pieces 0 and 1 without it: the refill analysis of 12-13 has the exact share at about 25% in both and 38% from
# piece 2). Decode ticks decide as before (every K31_RES_DET period, from the forward before). In the plan hash
# (owner.Plan(now=...)): both stations must run alike.
PROMPT_NOW = RES_PROMPT and os.environ.get("K31_RES_PROMPT_NOW", "0") == "1"
# K31_RES_PROMPT_PRICE=FILE (start-up; unset, empty or 0: off; with K31_RES_PLAN and K31_RES_PROMPT; since 1.6 the
# duo's profile sets it at 262,144 tokens with 8,192-row pieces; docs/residency-plan.md,
# "Prompt promotions by price"): a JSON table {"layers": {"<layer>": price}}, one integer of 1 .. 2^19 - 1 for every
# MoE layer (engine/profiles/price-prompt-2bit.json: the sensitivity study's 2-bit error by layer, mean 1,024). A prompt
# decision then takes its swaps in one order across layers, by price x the swap's score gain (owner.Plan, price),
# several a layer; a prompt's last decision (the forward after which fewer than K31_RES_PROMPT_ROWS rows of the prompt
# are left: the hook tells from the scheduler's output, the same on both stations) and decode decisions keep the rounds
# of one swap a layer. In the plan hash: both stations must run alike.
PRICE_FILE = os.environ.get("K31_RES_PROMPT_PRICE", "") if (RES_PROMPT and PLAN) else ""
PRICE_FILE = "" if PRICE_FILE == "0" else PRICE_FILE
# K31_RES_PROMPT_BESIDE=1 (start-up, off by default; with K31_RES_PROMPT_SUB and K31_RES_STREAM): a prompt forward's
# sub-tick runs at the end of its layer's expert step (prompt_path: once the layer's tail is queued) instead of before
# its plan, and the forward's stream does not wait for its GPU work there. Its merges and map writes run on the
# residency stream after that layer's kernels, beside the layer's exchange and the next layer's attention; a layer's
# expert step waits, before its plan, only for the sub-tick that last changed its own rows or maps (join_layer), and the
# forward's tick joins all of it as before (tick_ev). What lands is decided as before (the reads that are done); every
# expert step still reads the rows and maps of every landing the host has made for its layer before that step's plan.
# Window HW (12-16): at a sub-tick the stream waited 62-106 ms a later piece for this work, and the station that landed
# more set the pair's pace.
BESIDE = PROMPT_SUB > 0 and os.environ.get("K31_RES_PROMPT_BESIDE", "0") == "1"
if BESIDE and not RES_STREAM:
    raise RuntimeError("K31_RES_PROMPT_BESIDE=1 needs K31_RES_STREAM=1 or 2 (its work runs on the residency's stream)")
if BESIDE and MERGE_CPU:
    raise RuntimeError("K31_RES_PROMPT_BESIDE=1 is not offered with K31_MERGE_CPU=1 (its rows are written by the readers)")
# K31_RES_PROMPT_SUB_LAND=N (start-up, 0 = no limit, the default; with K31_RES_PROMPT_SUB): at most N promotions land at
# one sub-tick: the longest overdue first, then those of the layers the forward reads next (after the sub-tick's layer),
# then those of the layers it has passed; the rest stay due for the next sub-tick or the forward's tick. A session
# constant both stations take alike, like K31_LAND_MAX at the ticks: a station with more reads done than N (the one whose
# landings set the pair's pace) lands no more at a sub-tick than its peer may, and one with fewer lands what it has. It
# decides nothing in the plan (det_prompt_sub calls no Plan method): the plan word is unchanged.
SUB_LAND = max(0, int(os.environ.get("K31_RES_PROMPT_SUB_LAND", "0") or 0)) if PROMPT_SUB > 0 else 0
_FP_MUL = None


# K31_RES_SCORE_AGE=2 (1.10's tick item (d); 1, the default: as before): a decode decision at tick S reads the scores
# after forward S - 2 instead of S - 1. That snapshot is in host memory long before the tick (the host runs about a step
# and a half ahead of the GPU at a decision tick), so the decision waits for nothing; it reads routing one forward older.
# A session constant both stations must share: it is in the plan's hash (owner.Plan, age), so stations configured apart
# part at the first decision. The snapshot is always forward S - 2's: the tick waits for that copy if it is not done
# (never an older or newer one by what happens to be ready). Prompt decisions keep theirs (forward S - 1, or with
# K31_RES_PROMPT_NOW their own forward's). Other decisions than with 1, alike on both stations.
SCORE_AGE = int(os.environ.get("K31_RES_SCORE_AGE", "1") or 1)
if SCORE_AGE not in (1, 2):
    raise RuntimeError(f"K31_RES_SCORE_AGE={SCORE_AGE}: 1 (the forward before) or 2 (the one before that)")
if SCORE_AGE > 1 and DET is not None and RING < SCORE_AGE + 2:
    raise RuntimeError("K31_RES_SCORE_AGE: the score ring is too short")


def price_table(path: str, idx) -> np.ndarray:
    """K31_RES_PROMPT_PRICE's table for the layers idx (int64, in their order); raises on a missing layer or a value
    outside 1 .. 2^19 - 1."""
    import json
    from . import owner as _ow
    raw = json.load(open(path))
    tab = raw.get("layers", raw)
    out = []
    for i in idx:
        v = tab.get(str(int(i)))
        if not isinstance(v, int) or isinstance(v, bool) or not 0 < v < _ow.PRICE_MAX:
            raise ValueError(f"K31_RES_PROMPT_PRICE={path}: layer {i}: {v!r}, not an integer in 1 .. "
                             f"{_ow.PRICE_MAX - 1}")
        out.append(v)
    return np.array(out, dtype=np.int64)


def det_source(S: int, P: int, rows_now: int, rows_prev: int, now: bool = None, rows: int = None,
               age: int = None) -> tuple:
    """K31_RES_DET's decision at tick S, the tick after forward S: (whether it decides, whether it is a prompt decision with
    the prompt budget, the forward whose scores it reads). rows_now / rows_prev: the prompt rows of forward S and of the
    forward before it (both stations count them alike); rows: K31_RES_PROMPT_ROWS (0: no prompt decisions). Without
    K31_RES_PROMPT_NOW a tick decides every P ticks and after a prompt forward, from forward S - 1's scores; with it, the
    tick of a prompt forward decides from forward S's own, and the next tick no longer counts as a prompt tick. age:
    K31_RES_SCORE_AGE, the decode decisions' (S - age: 1, or 2 for the forward before that; prompt decisions keep theirs)."""
    now = PROMPT_NOW if now is None else bool(now)
    rows = (PROMPT_PLAN[0] if RES_PROMPT else 0) if rows is None else int(rows)
    age = SCORE_AGE if age is None else int(age)
    if now and rows > 0 and S > 0 and rows_now >= rows:
        return True, True, S
    big = (not now) and rows > 0 and S > 0 and rows_prev >= rows
    a = 1 if big else age
    return S >= a and S > 0 and (S % P == 0 or big), big, S - a


def _fingerprint(a) -> int:
    """32 bits of a modular sum of the array's words times fixed odd multipliers (vectorized; ~1 ms for 92 x 896)."""
    global _FP_MUL
    w = np.ascontiguousarray(a).reshape(-1).view(np.uint64)
    if _FP_MUL is None or _FP_MUL.size != w.size:
        _FP_MUL = (np.random.default_rng(12345).integers(1, 1 << 62, size=w.size, dtype=np.uint64) << np.uint64(1)) | \
            np.uint64(1)
    with np.errstate(over="ignore"):
        h = int(np.sum(w * _FP_MUL, dtype=np.uint64))
    return (h ^ (h >> 32)) & 0xFFFFFFFF
if PLAN and DET is None:
    raise RuntimeError("K31_RES_PLAN=1 needs K31_RES_DET=P,D (the plan decides every P-th forward, lands at +D)")
if RES_PROMPT and not PLAN:
    raise RuntimeError("K31_RES_PROMPT=1 needs K31_RES_PLAN=1 (the plan's decisions at the prompt chunks' ticks)")


def _last(upd: list) -> list:
    """(layer, expert, value) triples with one entry per (layer, expert): the last value given, at its first position."""
    if len(upd) < 2:
        return upd
    out = {}
    for t in upd:
        out[(int(t[0]), int(t[1]))] = t
    return list(out.values()) if len(out) < len(upd) else upd


def _net(wait: list) -> list:
    """The plan's swaps waiting to start, (layer, entrant, victim, planned landing tick) in decision order, with every
    layer in which a later swap undoes part of an earlier one reduced to the net difference: an entrant evicted again
    before its read started is never read, a victim promoted again before it left stays. The set they lead to is the
    same; the layer's remaining entrants and victims pair up in decision order. So a station whose drive is slower than
    the plan follows the plan's current set, instead of replaying its history further and further behind (L9f: B 6,487
    swaps behind, its promotions landing 360 ticks late, rot32 0.071 against 0.036)."""
    ent = {(i[0], i[1]) for i in wait}
    hit = {i[0] for i in wait if (i[0], i[2]) in ent}
    if not hit:
        return wait
    net = {j: ({}, {}) for j in hit}
    for j, e, v, land in wait:
        if j in hit:
            comes, goes = net[j]
            if e in goes:
                del goes[e]
            else:
                comes[e] = land
            if v in comes:
                del comes[v]
            else:
                goes[v] = None
    left = {j: iter([(j, e, v, land) for (e, land), v in zip(c.items(), g)]) for j, (c, g) in net.items()}
    out = []
    for i in wait:
        i = next(left[i[0]], None) if i[0] in hit else i
        if i is not None:
            out.append(i)
    return out


def _by_gain(wait: list, scores, cw) -> list:
    """The plan's waiting swaps, largest credit-weighted score gain first (the order the plan decides in), by `scores`."""
    a = np.array(wait, dtype=np.int64)
    g = cw[a[:, 0]] * (scores[a[:, 0], a[:, 1]] - scores[a[:, 0], a[:, 2]])
    return [wait[k] for k in np.argsort(-g, kind="stable").tolist()]


def _install_join(res) -> None:
    """Wrap CUDAGraph.replay (outermost, so the replay timer does not count the wait): before a replay, the current
    stream waits for the last tick's GPU work (K31_RES_STREAM=2: not during the drafter's proposal)."""
    orig = torch.cuda.CUDAGraph.replay
    if getattr(orig, "_k31_join", False):
        return

    def replay(self, _orig=orig):
        ev = res.tick_ev
        if ev is not None and not _NOJOIN[0]:
            if restrace.ON:                              # (K31_RES_TRACE: main's arrival at the join, the host's time)
                S = getattr(res, "tick_ev_S", -1)
                restrace.join_host(S)
                restrace.stamp(torch.cuda.current_stream(), S, "a")
            torch.cuda.current_stream().wait_event(ev)
            if restrace.ON:                              # (and its continuation once the tick's GPU work is done)
                restrace.stamp(torch.cuda.current_stream(), getattr(res, "tick_ev_S", -1), "c")
            res.tick_ev = None
        return _orig(self)
    replay._k31_join = True
    torch.cuda.CUDAGraph.replay = replay
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")                  # noqa: E731


def _pprof():
    """The prompt profile (pprof.py, K31_PROMPT_PROF), imported when first used."""
    from . import pprof
    return pprof


_LAND_LAPS = ("land/bank", "land/promo", "land/band", "land/wb")   # _tick_det's land lap by job kind (log line)
# K31_RES_SCORE_WAIT=late (1.10's tick item (a0); "early", the default, is 1.9.1's order): a decode decision tick waits
# for the score copy it decides from (the snapshot after the forward before) right before Plan.step, after its
# landings and the swaps that waited for a row, instead of at the tick's start. That early wait was written for prompt
# decisions (their reads finish meanwhile and land at once); with K31_RES_PROMPT_NOW=1 (the duo's profile) prompt
# decisions take their own forward's scores instead (the "now" lap), so it ran on decode decisions only, where the host
# spent its lead waiting for the GPU and then did the tick's landings after the GPU was done. The decisions, the plan
# and the landing order are the same either way; the soft landings' readiness (reads done, acknowledgements in) is
# looked at a few ms earlier. The wait then shows in the residency line's "scores" section instead of "land". Prompt
# decisions (K31_RES_PROMPT_NOW=0) keep the early wait.
SCORE_WAIT_LATE = os.environ.get("K31_RES_SCORE_WAIT", "early") == "late"
if os.environ.get("K31_RES_SCORE_WAIT", "early") not in ("early", "late"):
    raise RuntimeError(f"K31_RES_SCORE_WAIT={os.environ.get('K31_RES_SCORE_WAIT')}: early (1.9.1's) or late")
# K31_LAND_DEC=N (1.10's tick item (a); 0, the default: off): a decode decision tick lands at most N promotions, and the
# period's other P - 1 ticks at most K31_LAND_MAX + ceil((K31_LAND_MAX - N) / (P - 1)), so a period of P ticks lands as
# many as K31_LAND_MAX alone lets it (with K31_LAND_MAX=0 the other ticks have no cap). K31_LAND_DEC_BAND=M (0: off):
# such a tick also lands at most M band entries, the longest overdue first; the rest land at the next ticks. Session
# constants both stations take alike (the plan does not see them); they move landings to later ticks, so other bits than
# without them, alike on both stations.
LAND_DEC = max(0, int(os.environ.get("K31_LAND_DEC", "0") or 0))
LAND_DEC_BAND = max(0, int(os.environ.get("K31_LAND_DEC_BAND", "0") or 0))
# K31_RES_TICK_BATCH=1 (1.10's tick item (b); off by default): K31_RES_DET's tick lands the same jobs in the same order
# and writes the same values, with less work on the host: its promotions' merges are one launch (stager2.merge_rows:
# merge_fast_kernel's bytes, a grid row a record) after the landing loop instead of a launch each, without the stream
# wait on each reader's done event (a reader's future completes only after that event has completed: _job_body
# synchronizes it, so the wait ordered nothing); its row, band, bank and wing map writes are one launch
# (stager2.scatter_maps, from one pinned slot read in place: K31_H2D_KERNEL=1), each map's entries resolved to the tick's
# last value first as before; band entries land through band_key (K31_RES_BAND_INDEX, which it turns on unless set).
# At start-up both kernels are checked against the reference forms on scratch rows and tables (refused if they differ).
TICK_BATCH = os.environ.get("K31_RES_TICK_BATCH", "0") == "1"
# K31_RES_TICK_CHECK=N (a qualification start's switch, with K31_RES_TICK_BATCH; 0: off): every N-th tick with a batched
# merge also merges its first record with merge_fast into scratch rows and compares the bytes on the GPU, compares the
# tick's map entries with the values written, and on decision ticks recomputes the plan hash in Python; the residency
# line counts what differed (it reads the GPU counters there: a synchronization every log interval)
TICK_CHECK = max(0, int(os.environ.get("K31_RES_TICK_CHECK", "0") or 0))
# K31_RES_BAND_INDEX=1 (off by default: 1.9's search; on with K31_RES_TICK_BATCH=1 unless set): K31_RES_DET's tick lands
# an acknowledged band entry through band_key, with no search of the waiting and posted entries and no posting pass per
# entry (one pass after the tick's landings), and the residency line splits its land lap by job kind. The same entries
# land at the same ticks; only the host's work changes (round 19 item 9; docs/residency-plan.md;
# tests/test_tick_band_cpu.py)
BAND_INDEX = os.environ.get("K31_RES_BAND_INDEX", "1" if TICK_BATCH else "0") == "1"
# K31_RES_SPLIT=1 (the split-phase planner, deferred form; off by default; needs K31_RES_PLAN and K31_RES_DET with
# P >= 2): a decode decision tick S no longer waits for forward S - 1's scores. It freezes the decision's inputs (the
# score ring's slot and event, the tokens credited since the last decision, the accepted count seen: what today's tick
# reads; its counters are cleared at S as today) and finishes the tick, so forward S + 1 goes out without the wait. The
# decision is made and committed, on both stations whatever the timing, at the residency's next work after tick S:
# tick S + 1's start, before its landings, or the first prompt sub-tick of forward S + 1 (K31_RES_PROMPT_SUB) when that
# forward reads a prompt. Nothing has changed this station's residency since tick S ended, so the commit is today's
# decision on today's state: it waits for that copy, runs Plan.step for S on the frozen inputs, queues this station's
# decided swaps and starts them (largest gains first by the decision's scores), then makes the tick's other decisions
# from the same scores and tokens (_decide_rest): the score-fed band entries (K31_BAND_FEED: 0.25 from the duo's policy
# files), which land at S + D as today. The same plan steps from the same inputs and the band decides from the same
# state: the same decisions, hashes and landing ticks. A decode tick with bank refills to decide stays inline (bank
# refills by the scores, K31_BANK_PROMOTE: in the duo only after a station served alone; or refills queued after band
# entries or a mode switch): a refill's victim must be a slot no started promotion reads, and the hand-off tick's own
# starts take those references before a commit would choose, where the inline tick chooses first. One forward later, on
# both stations alike: the plan
# word (written at tick S + 1, so forward S + 2's exchanges carry it instead of S + 1's), the band feed's victims leaving
# the band map (forward S + 1 still reads the band as tick S left it), and the decision's reads and band entries
# starting (they have a forward less before their landing tick). Prompt decisions stay inline.
# K31_RES_SPLIT_HELPER=1 (with it; off by default): the wait and the step run on a helper thread from the hand-off on
# (the CUDA event wait without the GIL), and the commit joins it instead (a join that waits is counted with its time);
# the commit is the same code. Between the hand-off and the join the plan is the helper's alone: the log line waits for
# the join, the prompt sub-ticks commit before they read it, and a mode switch or a restart drops the decision first.
# K31_RES_SPLIT_CHECK=N (with it; 0: off): every N-th split decision is also stepped at the commit on a copy of the plan
# taken at the hand-off, with the inputs the decision used; the residency line counts the hashes, decided swaps and plan
# ticks that differ
SPLIT = os.environ.get("K31_RES_SPLIT", "0") == "1"
if os.environ.get("K31_RES_SPLIT", "0") not in ("0", "1"):
    raise RuntimeError(f"K31_RES_SPLIT={os.environ.get('K31_RES_SPLIT')}: 0 (the decision at its tick) or 1 (at the next)")
SPLIT_HELPER = os.environ.get("K31_RES_SPLIT_HELPER", "0") == "1"
if os.environ.get("K31_RES_SPLIT_HELPER", "0") not in ("0", "1") or (SPLIT_HELPER and not SPLIT):
    raise RuntimeError(f"K31_RES_SPLIT_HELPER={os.environ.get('K31_RES_SPLIT_HELPER')}: 0 or 1, and 1 only with "
                       f"K31_RES_SPLIT=1")
SPLIT_CHECK = max(0, int(os.environ.get("K31_RES_SPLIT_CHECK", "0") or 0))
if SPLIT and (not PLAN or DET is None or DET[0] < 2):
    raise RuntimeError("K31_RES_SPLIT=1 needs K31_RES_PLAN=1 and K31_RES_DET=P,D with P >= 2 (the commit at the tick after "
                       "a decision comes before the next one)")


class Residency:
    def __init__(self, layers: dict, native_dir: str, promote: float, workers: int, dev, write_expert,
                 store: str = "", layout: dict = None, bank_promote: float = 0.0):
        self.idx = sorted(layers)
        self.st = [layers[i] for i in self.idx]
        self.P = promote
        self.dev = dev
        self.native = native_dir
        self.write_expert = write_expert
        self.store, self.layout = store, layout          # the hi2 / lo2 record store (promotions by merge)
        self.merge_ok = layout is not None and all(
            os.path.exists(os.path.join(store, f"L{st.idx:02d}.lo2")) for st in self.st)
        R = layout["record_bytes"] if layout else 0
        # a lo2 record keeps the hi2-k1 layout whatever the hi2 format (recfmt.py): its own size
        self.RL = int(layout.get("lo2_record_bytes", R)) if layout else 0
        self.k2 = bool(layout) and layout.get("format") == "hi2-k2"
        self.n_wb_bad = 0
        self.cpu_merge = MERGE_CPU and self.merge_ok                          # K31_MERGE_CPU
        if self.cpu_merge and not BANK_OWN and os.environ.get("K31_BANK_EXCL", "0") == "1":
            raise RuntimeError("K31_MERGE_CPU needs K31_BANK_OWN=1 (the write-back of evicted records reads their rows)")
        self.bufs = [(torch.empty(R, dtype=torch.uint8, device=dev), torch.empty(self.RL, dtype=torch.uint8, device=dev))
                     for _ in range(MAX_FLIGHT)] if self.merge_ok and not self.cpu_merge else []
        self.buf_ev = [None] * MAX_FLIGHT
        self.free = list(range(MAX_FLIGHT))
        self.upd_pin = [torch.zeros((4 * MAX_FLIGHT + 4 * BANK_FLIGHT + 8, 3), dtype=torch.int64, pin_memory=True)
                        for _ in range(8)]
        self.upd_view = [h2dk.view(p) for p in self.upd_pin] if h2dk.ON else None   # K31_H2D_KERNEL: read in place
        self.upd_ev = [None] * 8
        self.upd_head = 0
        n = len(self.idx)
        # the adaptive Grace bank (K31_BANK_PROMOTE refills per layer per token): each layer's bank slots follow the
        # strongest non-resident experts by score; slot -> expert in bank_owner, expert -> slot in bank_slot
        self.PB = 0.0 if BANK_OWN else bank_promote
        self.bank_own = BANK_OWN
        self.Gl = np.array([len(st.bank) for st in self.st], dtype=np.int64)      # K31_BANK_MAP: per layer
        self.G = int(self.Gl.max()) if n else 0
        self.bank_slot = np.stack([np.asarray(st.bank_idx, dtype=np.int64) for st in self.st])        # [L, 896]
        self.bank_owner = np.full((n, max(self.G, 1)), -1, dtype=np.int64)
        for j in range(n):
            for e in np.nonzero(self.bank_slot[j] >= 0)[0]:
                self.bank_owner[j, self.bank_slot[j, e]] = e
        self.bank_ref = np.zeros((n, max(self.G, 1)), dtype=np.int64)       # promotions reading a slot
        # counts the times a slot was mapped to a record (after a refill or a write-back landed): a reader that
        # copied a slot's record ahead of its use (celane's pool, K31_PROMPT_SPEC) checks owner and count again
        self.bank_gen = np.zeros((n, max(self.G, 1)), dtype=np.int64)
        self.bank_busy = np.zeros((n, max(self.G, 1)), dtype=bool)          # slots being refilled
        for j in range(n):                       # a smaller layer's padding: busy for good, never a victim or target
            self.bank_busy[j, self.Gl[j]:] = True
        self.bank_coming = np.zeros((n, 896), dtype=bool)
        # experts with a record in the RTX band (static): the bank never refills them and an evicted one is not
        # written back (the band serves it)
        self.banded = np.zeros((n, 896), dtype=bool)
        for j, st in enumerate(self.st):
            if getattr(st, "band", None):
                self.banded[j, np.asarray(st.band, dtype=np.int64)] = True
        self.band_slot = np.full((n, 896), -1, dtype=np.int64)
        self.band_map = self.band_cmd = None
        self.band_pending = {}                                              # seq -> (layer j, expert, slot)
        self.band_key = {}           # (layer j, expert) -> the seq of its posted entry (K31_RES_BAND_INDEX's landings)
        self.band_wait = []          # [event, j, expert, slot]: posted once the GPU is past the tick that freed the slot
        self.n_bswap = self.n_bswap_ok = self.n_bswap_skip = 0
        self.band_coming = np.zeros((n, 896), dtype=bool)   # score-fed entries posted or waiting, not yet acked
        self.band_ok = np.array([getattr(st, "band_ok", True) for st in self.st], dtype=bool)   # K31_POLICY band off
        self.band_free = [[] for _ in range(n)]          # band slots freed by promotions (K31_HAND_FEED) or by entries
                                                         # not entered (_band_ack), per layer
        self.rec_ring, self.ring_free, self.ring_copy = None, [], []   # K31_BAND_RING (bound with the command ring)
        self.n_ring = self.n_ring_drive = self.n_ring_err = 0
        self.n_handfree = self.n_handfeed = self.n_handfeed_ok = 0
        self.n_band_back = self.n_band_unfit = self.n_band_err = 0   # entries not entered (_band_ack): slots back
        self.cw = np.ones(n)
        if CREDIT_WEIGHTS:
            import json
            raw = json.load(open(CREDIT_WEIGHTS))
            wmap = {int(k): float(v) for k, v in raw.get("layers", raw).items()}
            self.cw = np.array([wmap.get(st.idx, 1.0) for st in self.st])
        self.fcredit = np.zeros(n)
        self.feed_bjobs = []                                 # (j, victim, bank slot): refills queued by acked entries
        self.n_feed = self.n_feed_ok = self.n_feed_fail = self.n_feed_refill = self.n_feed_drop = 0
        if all(getattr(st, "band_map", None) is not None for st in self.st):
            for j, st in enumerate(self.st):
                self.band_slot[j] = st.band_map.cpu().numpy()
            self.banded = self.band_slot >= 0
            self.band_map = torch.stack([st.band_map for st in self.st])        # pooled (before any graph capture)
            for j, st in enumerate(self.st):
                st.band_map = self.band_map[j]
            from .hook import BAND, BAND_LIB
            if BAND_SWAP or BAND_FEED > 0:
                from .band import BandCmd
                self.band_cmd = BandCmd(BAND + ".cmd", os.path.join(os.path.dirname(BAND_LIB), "libbandhost.so"))
                if BAND_RING > 0:
                    R = self.layout["record_bytes"]
                    rows = os.path.getsize(BAND + ".rec") // R
                    if rows != BAND_RING:
                        raise RuntimeError(f"K31_BAND_RING={BAND_RING} but the sidecar's ring {BAND}.rec has {rows} rows")
                    self.rec_ring = np.memmap(BAND + ".rec", dtype=np.uint8, mode="r+", shape=(rows, R))
                    self.ring_free = list(range(rows))
        self.bcredit = np.zeros(n)
        self.bank_flight = {}                                                # (layer j, slot) -> (expert, future)
        self.n_bank = 0
        if self.G and all(st.bank_map is not None for st in self.st):
            self.bank_map = torch.stack([st.bank_map for st in self.st])        # pooled, like the row map
            for j, st in enumerate(self.st):
                st.bank_map = self.bank_map[j]
        self.bank_map_wing = self.wing_mask = None       # K31_DUO_WING (set_wing)
        # K31_DUO_OWN=1 (B1, round 6): the peer's universe (its map's experts) is never promoted into this station's
        # rows, fed into its band or refilled into its bank: the peer computes every pick of its map.
        # K31_DUO_OWN_DRAIN=1 (with it): bank slots holding the peer's records are the first refill victims (the wing's
        # bank map hides them, so they serve nothing here; the wing's rank order starts the bank with all of them)
        self.skip = None
        self.own_drain = False
        self.n_skip = {"swap": 0, "feed": 0, "bank": 0}
        # K31_RES_DET: the decode tick count, the apply tick of every job in flight ((kind, j, key) -> tick), each
        # snapshot slot's tick, band acknowledgements kept until their apply tick, tokens since the last decision
        self.det_step = 0
        self.det_apply = {}
        self.det_ring_step = [-1] * RING
        self.det_acks = {}
        self.det_tok = 0
        self.det_log = []                                  # (tick, landed promotions, refills, band entries, decided)
        # K31_RES_PLAN: the plan (built at start_serving from bind_plan's inputs), own decisions waiting for their
        # victim's row (its own promotion still landing), the plan word for the exchange's trailer, counters
        self.plan = self.plan_args = None
        self.plan_wait = []                                # (j, entrant, victim, planned landing tick)
        self.plan_trace = []                               # K31_RES_PLAN_TRACE: decisions since the last log line
        self.plan_set = None                               # LockStep.set_plan (bound by hook)
        self.plan_late = {}                                # (kind, j, key) -> planned landing tick, while late
        self.n_late = [0, 0, 0]                            # late landings (promotions, bank refills, band entries)
        self.ticks_late = [0, 0, 0]
        self.n_plan_wait = self.n_plan_drop = self.n_plan_net = 0
        self.tick_s, self.n_tick, self.tick_s_log, self.n_tick_log = 0.0, 0, 0.0, 0
        n = len(self.idx)
        sdt = torch.int64 if PLAN else torch.float32      # K31_RES_PLAN: integer scores (K31_SCORE_INT's commit)
        self.score = torch.zeros((n, 896), dtype=sdt, device=dev)
        # [resident, staged, cut, all] picks, then (K31_MM_COUNT) distinct MegaMoE rows and calls
        self.stats = torch.zeros((n, 6), dtype=torch.int32, device=dev)
        # K31_ACCEPTED: scores and promotion credit from accepted rows only (rejected draft rows route on tokens that
        # never happened); unitk parks a call's picks in pend_*, commit() adds the accepted rows after sampling
        self.accepted = os.environ.get("K31_ACCEPTED", "0") == "1"
        # (16 rows: a call; with K31_DECODE_SPLIT a step's rows come as several calls per layer: hook.PEND_ROWS)
        pr = 16
        if os.environ.get("K31_DECODE_SPLIT", "0") == "1":
            from .hook import PEND_ROWS as pr
        self.pend_ids = torch.full((n, pr, 16), -1, dtype=torch.int32, device=dev)
        self.pend_w2 = torch.zeros((n, pr, 16), dtype=sdt, device=dev)
        self.pend_t = torch.zeros(n, dtype=torch.int32, device=dev)
        self.acc = torch.zeros(1, dtype=torch.int64, device=dev)
        # K31_BANK_EXCL: promotions swap with the bank (write-back of the evicted row's hi2 record into the promoted
        # expert's slot); a small pool of device staging buffers for the extracted records
        self.swap_wb = os.environ.get("K31_BANK_EXCL", "0") == "1" and layout is not None and not BANK_OWN
        nwb = int(os.environ.get("K31_WB_BUFS", "64")) if self.swap_wb else 0   # ~15 promotions land per tick; a
                                            # buffer returns ~3 ticks later (8 held write-backs at ~17% of promotions)
        self.wb_bufs = [torch.empty(layout["record_bytes"], dtype=torch.uint8, device=dev) for _ in range(nwb)]
        self.wb_free = list(range(nwb))
        self.wb_flight = []
        self.wb_stream = torch.cuda.Stream(dev) if nwb else None
        self.wb_held = []                   # K31_WB_LATE: (event, write-backs) of ticks whose sampling is still to come
        self.n_wb = 0
        self.n_wb_evict = 0                 # write-backs that took a weaker record's slot (no slot freed by a swap)
        self.last_scores = None
        self.acc_seen = 0
        self.n_acc = 0
        self.eager_tokens = 0              # rows of eager rounds (prompt chunks) since the last credit
        self.eager_total = 0               # (K31_RES_PROMPT) prompt rows since the start, never reset: per forward below
        self.eager_mark = 0
        self.fwd_rows_prev = 0             # the previous forward's prompt rows, at a tick
        self.row_map = torch.stack([st.row_map for st in self.st])          # one pooled row map: one write per tick
        for j, st in enumerate(self.st):
            st.score, st.stats, st.row_map = self.score[j], self.stats[j], self.row_map[j]
            st.pend = (self.pend_ids[j], self.pend_w2[j], self.pend_t[j:j + 1]) if self.accepted else None
        self.ring = [(torch.empty((n, 896), dtype=sdt, pin_memory=True),
                      torch.empty((n, 6), dtype=torch.int32, pin_memory=True),
                      torch.zeros(1, dtype=torch.int64, pin_memory=True)) for _ in range(RING)]
        self.ring_ev = [None] * RING
        # K31_RES_DET: each tick's scores, stats and credit counter are snapshotted on the forwards' stream first (a
        # device copy in stream order: after this step's commit, before the next forward's), and the D2H copies read the
        # snapshot. Copying the live tensors on the side stream raced with the next step's commit and the prompt path's
        # scoring on the main stream whenever the copy engine was busy (write-backs, promotion DMA): the copy could read
        # a later state, a different one on each station (L9d: the plans split at a new request's start)
        self.snap = [(torch.empty((n, 896), dtype=sdt, device=dev), torch.empty((n, 6), dtype=torch.int32, device=dev),
                      torch.zeros(1, dtype=torch.int64, device=dev)) for _ in range(RING)] if DET is not None else None
        self.ring_head = 0                 # next ring slot to write
        self.ring_tail = 0                 # oldest copy not yet read
        self.side = torch.cuda.Stream(dev)
        self.rstream, self.tick_ev = None, None          # K31_RES_STREAM
        self.sub_ev = None                               # K31_RES_PROMPT_SUB: the previous sub-tick's point on main
        self.sub_evs = []                                # (K31_RES_PROMPT_LAG: this forward's sub-tick points)
        self.n_sub = self.n_sub_land = 0
        self.beside = BESIDE                             # K31_RES_PROMPT_BESIDE (prompt_path reads it)
        self.land_ev = {}                                # (K31_RES_PROMPT_BESIDE) layer idx -> the residency stream's
        self.n_join = self.n_sub_cap = 0                 # event after the sub-tick that last changed its rows or maps
        self.ver = 0                                     # host-state changes (sub-ticks and ticks): celane's stash
        if RES_STREAM:
            _install_join(self)
        self.credit = np.zeros(n)
        self.row_of = [np.full(896, -1, dtype=np.int64) for _ in self.st]    # expert -> resident row (or -1)
        self.res = []                                                        # row -> expert, per layer
        # stage 1 ring (K31_RING): the last RING rows of a layer belong to the device's ring (defer.plan_ring maps and
        # evicts them); the host promotes into and evicts from the native rows only, and a ring member counts as
        # not resident here (it can be promoted to a native row; its bank record is kept)
        self.ring_rows = int(os.environ.get("K31_RING", "0")) if os.environ.get("K31_DEFER", "0") == "1" else 0
        for j, st in enumerate(self.st):
            r = {}
            lim = st.slots + st.S - (self.ring_rows if st.ring_ok else 0)
            for e, row in enumerate(st.row):
                if 0 <= row < lim:
                    self.row_of[j][e] = row
                    r[row] = e
            self.res.append(r)
        self.flight = {}                   # (layer j, row) -> (expert, future, buffer)
        self.resident = np.stack([r >= 0 for r in self.row_of])             # [layers, 896]
        self.coming_m = np.zeros_like(self.resident)
        nat = [st.S - (self.ring_rows if st.ring_ok else 0) for st in self.st]
        # the ideal set's size for promotions, per layer (K31_HBM_MAP gives layers different resident row counts)
        self.Hl = np.array(nat, dtype=np.int64)
        self.H = int(self.Hl.max())
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="k31-promote")
        self.local = threading.local()
        self.n_done = 0
        self.n_bytes = 0
        self.last_stats = None
        self.t_log = time.time()
        self.n_done_log = 0
        self.bytes_log = 0
        # No ticks until vLLM's start-up (profile run, kernel warm-up, graph capture) is over: its steps route dummy
        # tokens, and promotions they started would still be reading during graph capture (start_serving releases)
        self.hold = HOLD_STARTUP
        self.workers = max(1, workers)
        self.job_s = 0.0                   # readers' job time (EWMA), for the in-flight caps
        self.n_read_err = 0
        self.watch = storeio.Watch(self.store, workers)
        if self.store and layout is not None:              # the model drive, read the way promotions read it
            R, RL = int(layout["record_bytes"]), int(self.RL)
            exts = ("hi2", "lo2") if self.merge_ok else ("hi2",)
            cold, hot = [], []
            for st in self.st:
                for x in exts:
                    f = os.path.join(self.store, f"L{st.idx:02d}.{x}")
                    if os.path.exists(f):
                        cold.append((f, R if x == "hi2" else RL))
                        hot += [(f, int(e) * (R if x == "hi2" else RL), R if x == "hi2" else RL)
                                for e in (getattr(st, "bank", None) or [])]
            storeio.check(self.store, hot, cold, workers)
        self._mq, self.batch, self.batch_maps, self.land_hash = None, False, None, 0
        if TICK_BATCH:                                     # (K31_RES_TICK_BATCH: checked at the start of serving)
            self._tick_batch_init()

    # ------------------------------------------------------------------------------------------- reader threads
    def _job(self, j, e, buf, slot=-1, row=-1, free=None):
        t0 = time.perf_counter()
        try:
            return self._job_body(j, e, buf, slot, row, free)
        finally:
            self.job_s = 0.9 * self.job_s + 0.1 * (time.perf_counter() - t0) if self.job_s else time.perf_counter() - t0

    def _job_body(self, j, e, buf, slot=-1, row=-1, free=None):
        """Reader thread: the expert's hi2 record (the layer's Grace bank, or NVMe) and lo2 record (NVMe) into device
        buffer pair `buf` by copy-engine DMA (no SMs: a kernel beside the persistent MegaMoE calls would stall
        them). The merge into the row runs on the main stream between steps (tick). Without lo2 files: the official
        shards, written by the module's loader on this thread's stream (old path)."""
        st = self.st[j]
        loc = self.local
        if not hasattr(loc, "stream"):
            torch.cuda.set_device(self.dev)
            loc.stream = torch.cuda.Stream(self.dev)
            loc.fds = {}
        s = loc.stream
        if self.cpu_merge:
            return self._job_row(j, e, slot, row, free)
        if self.merge_ok:
            R, RL = self.layout["record_bytes"], self.RL
            if not hasattr(loc, "lo"):
                loc.lo = torch.empty(RL, dtype=torch.uint8, pin_memory=True)
                loc.hi = torch.empty(R, dtype=torch.uint8, pin_memory=True)
            ev_free = self.buf_ev[buf]
            if ev_free is not None:
                ev_free.synchronize()                    # the previous merge from this buffer pair has run
            d_hi, d_lo = self.bufs[buf]
            lo_rec = shelf.record(st.idx, e)             # (K31_SHELF_PROMOTE: the lo2 shelf holds it, pinned)
            if lo_rec is None:
                nbytes = self._pread(loc, os.path.join(self.store, f"L{st.idx:02d}.lo2"), loc.lo, e * RL)
            else:
                nbytes = 0
                shelf.STATS["promote_shelf"] += 1
            with torch.cuda.stream(s):
                d_lo.copy_(loc.lo if lo_rec is None else lo_rec, non_blocking=True)
                if slot >= 0:                            # the slot is held (bank_ref) until this promotion lands
                    d_hi.copy_(st.bank_cpu[slot], non_blocking=True)
                else:
                    nbytes += self._pread(loc, os.path.join(self.store, f"L{st.idx:02d}.hi2"), loc.hi, e * R)
                    d_hi.copy_(loc.hi, non_blocking=True)
                done = torch.cuda.Event()
                done.record(s)
            done.synchronize()                           # the thread's pinned buffers are reused by its next job
            return done, nbytes
        from .ckpt import Experts
        if not hasattr(loc, "ck"):
            loc.ck = Experts(self.native, workers=2, buf_bytes=64 << 20)
            loc.ck.fadv_random = FADV_RANDOM
        t = loc.ck.read_layer(st.idx, [e])[e]
        return t, loc.ck.last_bytes

    def _job_row(self, j, e, slot, row, free):
        """K31_MERGE_CPU: the expert's row from its two records, put together here and copied into row `row` once the GPU
        is past `free`, the event behind the evicted expert's leave of the row map."""
        from . import cpumerge
        st, loc, s = self.st[j], self.local, self.local.stream
        R, RL = self.layout["record_bytes"], self.RL
        sh = cpumerge.shape(self.layout, st.mod)
        if not hasattr(loc, "lo"):
            loc.lo = torch.empty(RL, dtype=torch.uint8, pin_memory=True)
            loc.hi = torch.empty(R, dtype=torch.uint8, pin_memory=True)
        if getattr(loc, "row", None) is None or loc.row.numel() < sh.bytes:
            loc.row = torch.empty(sh.bytes, dtype=torch.uint8, pin_memory=True)
        lo = shelf.record(st.idx, e)                     # (K31_SHELF_PROMOTE: the lo2 shelf holds it)
        if lo is None:
            lo = loc.lo
            nbytes = self._pread(loc, os.path.join(self.store, f"L{st.idx:02d}.lo2"), lo, e * RL)
        else:
            nbytes = 0
            shelf.STATS["promote_shelf"] += 1
        if slot >= 0:                                    # the slot is held (bank_ref) until this promotion lands
            hi = st.bank_cpu[slot]
        else:
            hi = loc.hi
            nbytes += self._pread(loc, os.path.join(self.store, f"L{st.idx:02d}.hi2"), hi, e * R)
        sh.merge(hi.data_ptr(), lo.data_ptr(), loc.row.data_ptr())
        if free is not None:
            s.wait_event(free)
        with torch.cuda.stream(s):
            cpumerge.put(cpumerge.arrays(st.mod, row, sh), loc.row)
            done = torch.cuda.Event()
            done.record(s)
        done.synchronize()                               # the thread's pinned buffers are reused by its next job
        return done, nbytes

    def _row_free(self, gs):
        """The event behind this tick's map writes: a row whose expert they took out of the map is free after it."""
        if not self.cpu_merge:
            return None
        if RES_STREAM and self.tick_ev is not None:
            return self.tick_ev
        ev = torch.cuda.Event()
        ev.record(gs)
        return ev

    def _bank_job(self, j, e, slot, unmapped):
        t0 = time.perf_counter()
        try:
            return self._bank_job_body(j, e, slot, unmapped)
        finally:
            self.job_s = 0.9 * self.job_s + 0.1 * (time.perf_counter() - t0) if self.job_s else time.perf_counter() - t0

    def _bank_job_body(self, j, e, slot, unmapped):
        """Reader thread: refill bank slot `slot` of layer j with expert e's hi2 record, once no queued step can
        still read the slot (the event recorded after its unmap)."""
        loc = self.local
        if not hasattr(loc, "stream"):
            torch.cuda.set_device(self.dev)
            loc.stream = torch.cuda.Stream(self.dev)
            loc.fds = {}
        unmapped.synchronize()
        st = self.st[j]
        R = self.layout["record_bytes"]
        return self._pread(loc, os.path.join(self.store, f"L{st.idx:02d}.hi2"), st.bank_cpu[slot], e * R)

    @staticmethod
    def _pread(loc, path, buf, pos) -> int:
        rd = getattr(loc, "reader", None)
        if rd is None:
            rd = loc.reader = storeio.Reader()
        return rd.read(path, buf.numpy(), pos)

    def drain(self, timeout: float = CAPTURE_DRAIN_S) -> tuple:
        """Hold the ticks and wait for every job of the reader threads (promotions, bank refills, ring copies) to
        finish; their results land at the next tick. A guard: with ticks held from load nothing should be in flight.
        Returns (jobs waited for, seconds). Raises when they do not finish within `timeout`."""
        from concurrent.futures import wait
        self.hold = True
        self.tick_ev = None
        futs = [f for (_, f, *_r) in self.flight.values()] + [f for (_, f) in self.bank_flight.values()] + \
               [c[0] for c in self.ring_copy]
        t0 = time.time()
        left = [f for f in futs if not f.done()]
        while left and time.time() - t0 < timeout:
            _, left = wait(left, timeout=min(10.0, timeout - (time.time() - t0)))
            if left:
                _LOG(f"graph capture: {len(left)} of {len(futs)} reads from the model drive still in flight after "
                     f"{time.time() - t0:.0f} s")
        if left:
            raise RuntimeError(f"K31: {len(left)} of {len(futs)} reads from the model drive still in flight after "
                               f"{timeout:.0f} s, before CUDA graph capture: the drive is far too slow to serve from "
                               f"(see the 'store check' line in the log; K31_CAPTURE_DRAIN_S sets this wait)")
        return len(futs), time.time() - t0

    def _read_error(self, what, j, e, ex) -> None:
        self.n_read_err += 1
        if self.n_read_err <= 5 or self.n_read_err % 1000 == 0:
            _LOG(f"WARNING model drive read failed ({what}, layer {self.st[j].idx}, expert {e}): {type(ex).__name__}: "
                 f"{ex} ({self.n_read_err} so far; the engine skips the record and keeps serving)")

    def start_serving(self) -> None:
        """vLLM's start-up is over: forget what its dummy steps routed and credited, and start ticking."""
        self.split_discard()                                     # (K31_RES_SPLIT: a decision of the dummy steps' ticks)
        if restrace.ON:                                          # K31_RES_TRACE: the rings and the dump thread
            from . import hook
            ls = hook._LS[0]
            restrace.init(self.dev, "A" if ls is not None and ls.me == 0 else "B",
                          os.environ.get("K31_LS_DUMP_DIR", "/kl"))
        if (getattr(self, "batch", False) or getattr(self, "batch_maps", None) is not None) and \
                not getattr(self, "batch_checked", False):
            self._tick_batch_check()                             # (K31_RES_TICK_BATCH: refused if its kernels differ)
        if not HOLD_STARTUP:
            self.hold = False
            return
        self.score.zero_()
        self.stats.zero_()
        self.acc.zero_()
        self.pend_ids.fill_(-1)
        self.pend_w2.zero_()
        self.pend_t.zero_()
        self.acc_seen = 0
        self.eager_tokens = 0
        self.credit[:] = 0
        self.bcredit[:] = 0
        self.fcredit[:] = 0
        self.last_scores = self.last_stats = None
        self.ring_tail = self.ring_head
        self.det_step, self.det_tok, self.det_ring_step = 0, 0, [-1] * RING     # K31_RES_DET: count from here
        if PLAN:                                         # the plan's tick 0 is this station's first serving forward
            self._plan_build()
        self.tick_ev = None
        self.t_log = time.time()
        storeio.window()                                 # the start-up's reads are not serving reads
        self.hold = False

    def _caps(self) -> tuple:
        """Promotions and bank refills allowed in flight: enough jobs to keep every reader busy, few enough that a
        job queued now starts within about K31_READ_LAG_S (from the readers' measured job time). K31_RES_DET: the
        fixed budgets."""
        if DET is not None:
            return MAX_FLIGHT, BANK_FLIGHT
        W = self.workers
        n = MAX_FLIGHT + BANK_FLIGHT
        if self.job_s > 0:
            n = max(W, min(int(W * READ_LAG_S / self.job_s), n))
        cap_p = min(MAX_FLIGHT, max(W // 2, n * MAX_FLIGHT // (MAX_FLIGHT + BANK_FLIGHT)))
        cap_b = min(BANK_FLIGHT, max(W // 4, n - cap_p))
        return cap_p, cap_b

    # ------------------------------------------------------------------------------------------------- tick
    def _paused(self) -> tuple:
        """K31_BULK_RES_PAUSE's kinds of work while the band serves bulk requests (else nothing paused)."""
        mode = getattr(self, "bulk_mode", None)
        if mode is None or not mode():
            return ()
        from . import flags
        v = flags.get("K31_BULK_RES_PAUSE", "")
        return tuple(x.strip() for x in v.split(",") if x.strip()) if v else ()

    def tick(self, tokens: int = 1):
        from . import flags
        if self.hold or flags.get("K31_RES_HOLD", "0") == "1":   # (K31_RES_HOLD, a runtime flag for tests: nothing moves)
            return
        if DET is not None and tokens <= 0:            # the prompt path's ticks: nothing in the step-indexed mode
            return
        if self.wb_held:                               # (K31_WB_LATE: the step before sampled nothing)
            self.wb_release()
        t0 = time.perf_counter()
        self.tokens = tokens
        if DET is not None:
            self._tick_det(tokens)
        else:
            self._tick()
        self.tick_s += time.perf_counter() - t0
        self.n_tick += 1

    def _lap(self, name, t):
        now = time.perf_counter()
        self.sect[name] = self.sect.get(name, 0.0) + now - t
        if getattr(self, "lap_dec", False):                      # (a decision tick's sections, apart: the log line)
            sd = self.__dict__.setdefault("sect_dec", {})
            sd[name] = sd.get(name, 0.0) + now - t
        if restrace.ON:                                  # (K31_RES_TRACE: the section's end on the host's clock)
            restrace.lap(name)
        return now

    def _tick(self):
        if not hasattr(self, "sect"):
            self.sect, self.sect_log = {}, {}
        t = time.perf_counter()
        main = torch.cuda.current_stream(self.dev)
        gs = main                                                    # the stream of this tick's GPU work
        if RES_STREAM:
            if self.rstream is None:
                self.rstream = torch.cuda.Stream(self.dev)
            gs = self.rstream
            gs.wait_stream(main)                                     # after the forward in flight
        upd = []                                                     # (layer j, expert, row or -1), applied at once
        merged = []
        bupd = []                                                    # bank map updates (layer, expert, slot or -1)
        band_upd = []                                                # band map updates (layer, expert, slot or -1)
        if self.band_wait or self.ring_copy:                         # slots no step queued before can still read
            self._band_post_ready()
        if self.band_cmd is not None and self.band_pending:          # band entries the sidecar has acknowledged
            for seq, status in self.band_cmd.poll():
                if BAND_INDEX:
                    self._band_key_drop(seq)
                self._band_ack(*self.band_pending.pop(seq), status, bupd, band_upd)
        wb_issue = []                                                # write-backs to start after bupd is applied
        for key in [k for k, (_, f) in self.bank_flight.items() if f.done()]:  # 0. landed bank refills
            e, fut = self.bank_flight.pop(key)
            j, slot = key
            try:
                nb = fut.result()
            except Exception as ex:                      # noqa: BLE001  (the slot stays empty; serving goes on)
                self._read_error("bank refill", j, e, ex)
                self.bank_busy[j, slot] = False
                self.bank_coming[j, e] = False
                continue
            bupd.append((j, e, slot))
            self.bank_slot[j, e] = slot
            self.bank_owner[j, slot] = e
            self.bank_gen[j, slot] += 1
            self.bank_busy[j, slot] = False
            self.bank_coming[j, e] = False
            self.n_bank += 1
            self.n_bytes += nb
        for key in [k for k, (_, f, _, _, _) in self.flight.items() if f.done()][:LAND_MAX or None]:  # 1. landed promotions
            e, fut, buf, bslot, v_out = self.flight[key]
            if bslot >= 0:
                self.bank_ref[key[0], bslot] -= 1
            j, row = key
            try:
                res, nb = fut.result()
            except Exception as ex:                      # noqa: BLE001
                self._read_error("promotion", j, e, ex)
                self.coming_m[j, e] = False
                del self.flight[key]
                self.free.append(buf)
                if v_out >= 0 and not self.resident[j, v_out]:
                    self.row_of[j][v_out] = row
                    self.res[j][row] = v_out
                    self.resident[j, v_out] = True
                    upd.append((j, v_out, row))
                continue
            st = self.st[j]
            band_swap = False
            if HAND_FEED and self.band_cmd is not None and self.band_slot[j, e] >= 0:
                s_b = int(self.band_slot[j, e])                  # the promoted expert's band slot goes free; the evicted
                self.band_free[j].append(s_b)                    # expert takes the write-back branch below
                self.band_slot[j, e] = -1
                self.banded[j, e] = False
                band_upd.append((j, e, -1))
                self._out_of_band(j, e, bupd)
                self.n_handfree += 1
            elif self.band_cmd is not None and v_out >= 0 and self.band_slot[j, e] >= 0 and not self.banded[j, v_out] and \
                    not self.band_coming[j, v_out]:              # (one entry an expert at a time: see _band_ack)
                if self._band_busy() < BAND_SWAP_FLIGHT:
                    s_b = int(self.band_slot[j, e])              # the promoted expert's band slot -> the evicted one,
                    self.band_wait.append([None, j, int(v_out), s_b])   # entered once no queued step can read it
                    self.band_coming[j, v_out] = True            # (a feed must not pick it meanwhile)
                    self.band_slot[j, e] = -1
                    self.banded[j, e] = False
                    band_upd.append((j, e, -1))
                    self._out_of_band(j, e, bupd)
                    band_swap = True
                    self.n_bswap += 1
                else:
                    self.n_bswap_skip += 1
            wslot = -1
            if not band_swap and self.swap_wb and v_out >= 0 and self.merge_ok and self.wb_free and \
                    self.bank_slot[j, v_out] < 0 and not self.banded[j, v_out]:
                if bslot >= 0 and self.bank_ref[j, bslot] == 0:
                    wslot = bslot                       # the swap: the promoted expert's slot
                else:
                    wslot = self._wb_slot(j, v_out)     # else the weakest slot v outscores
                    if wslot >= 0:
                        old = int(self.bank_owner[j, wslot])
                        if old >= 0:
                            self.bank_slot[j, old] = -1
                            bupd.append((j, old, -1))
                        self.bank_owner[j, wslot] = -1
                        self.n_wb_evict += 1
            if wslot >= 0:
                # the swap (K31_BANK_EXCL): the promoted expert leaves the bank, its slot takes the evicted expert's
                # 2-bit record, cut out of the row before the merge overwrites it and copied back by DMA
                from .stager import extract_hi2
                wb = self.wb_free.pop()
                with torch.cuda.stream(gs):
                    extract_hi2(st.mod, row, self.layout, self.wb_bufs[wb], blocks=EXTRACT_BLOCKS)   # before the merge
                if wslot == bslot:                       # the promoted expert leaves the bank
                    self.bank_slot[j, e] = -1
                    self.bank_owner[j, bslot] = -1
                    bupd.append((j, e, -1))
                self.bank_busy[j, wslot] = True
                wb_issue.append((j, v_out, wslot, wb, st))   # the DMA goes after this tick's bank-map write
            if self.cpu_merge:                    # (the row is written already)
                gs.wait_event(res)
                merged.append(buf)
            elif self.merge_ok:                   # main stream, between steps: after the victim's unmap (stream order)
                from .stager import merge
                gs.wait_event(res)
                d_hi, d_lo = self.bufs[buf]
                with torch.cuda.stream(gs):
                    merge(d_hi.data_ptr(), d_lo.data_ptr(), st.mod, row, self.layout, blocks=MERGE_BLOCKS)
                merged.append(buf)
            else:
                with torch.cuda.stream(gs):
                    self.write_expert(st.mod, row, res, self.dev)
            upd.append((j, e, row))
            self.row_of[j][e] = row
            self.res[j][row] = e
            self.resident[j, e] = True
            self.coming_m[j, e] = False
            del self.flight[key]
            self.n_done += 1
            self.n_bytes += nb
        if merged:
            ev = torch.cuda.Event()
            ev.record(gs)
            for buf in merged:
                self.buf_ev[buf] = ev
                self.free.append(buf)
        keep = []
        for j, v, slot, ev_w, wb in self.wb_flight:                  # 1b. landed write-backs
            if not ev_w.query():
                keep.append((j, v, slot, ev_w, wb))
                continue
            self.bank_busy[j, slot] = False
            if self.k2 and self._wb_unfit(j, slot):                # a row the record format cannot hold: no record
                self.bank_owner[j, slot] = -1
            elif self.resident[j, v] or self.bank_slot[j, v] >= 0:   # promoted again meanwhile, or already banked
                self.bank_owner[j, slot] = -1                      # (the slot stays free for a refill)
            else:
                self.bank_slot[j, v] = slot
                self.bank_owner[j, slot] = v
                self.bank_gen[j, slot] += 1
                bupd.append((j, v, slot))
                self.n_wb += 1
            self.wb_free.append(wb)
        self.wb_flight = keep
        t = self._lap("land", t)
        scores = None
        ntok = self.tokens
        if self.ring_tail != self.ring_head and self.ring_ev[self.ring_tail % RING].query():   # 2. landed scores
            sc, cnt, acc = self.ring[self.ring_tail % RING]
            scores = sc.numpy()
            self.last_scores = scores.copy()
            self.last_stats = cnt.numpy().copy()
            self.ring_tail += 1
            if self.accepted:                     # credit = the accepted tokens committed since the last snapshot
                a = int(acc[0])               # + the prompt rows of eager rounds
                ntok, self.acc_seen = a - self.acc_seen + self.eager_tokens, a
                self.eager_tokens = 0
                self.n_acc += ntok
        t = self._lap("scores", t)
        pause = self._paused()                    # K31_BULK_RES_PAUSE: kinds of new work held while a prompt is read
        if pause:
            self.n_paused = getattr(self, "n_paused", 0) + 1
        jobs = []
        if scores is not None and self.P > 0:                                   # 3. swaps, all layers at once
            self.credit = np.minimum(self.credit + self.P * ntok * self.cw, np.maximum(1.0, self.P * ntok * self.cw) + 1.0)
            for _ in range(0 if "swaps" in pause else min(4, int(self.credit.max()))):   # up to 4 swaps per layer
                n0 = len(jobs)
                self._swaps_all(scores, upd, jobs)
                if len(jobs) == n0:
                    break
        t = self._lap("swaps", t)
        bjobs = []
        if scores is not None and self.PB > 0 and self.G:                       # 3b. bank refills, all layers
            self.bcredit = np.minimum(self.bcredit + self.PB * ntok * self.cw,
                                      np.maximum(1.0, self.PB * ntok * self.cw) + 1.0)
            for _ in range(0 if "bank" in pause else min(4, int(self.bcredit.max()))):
                n0 = len(bjobs)
                self._bank_swaps(scores, bupd, bjobs)
                if len(bjobs) == n0:
                    break
        if self.feed_bjobs and "feed" not in pause:    # victims of acked band entries take the entrants' bank slots
            room = 3 * self._caps()[1] - len(self.bank_flight) - len(bjobs)   # their own budget beside the
            self.n_feed_drop += max(0, len(self.feed_bjobs) - max(room, 0))   # policy's; the rest keep no record
            for j, e, slot in self.feed_bjobs[:max(room, 0)]:
                if self.bank_busy[j, slot] or self.bank_ref[j, slot] > 0 or self.resident[j, e] or self.banded[j, e]:
                    continue
                old = int(self.bank_owner[j, slot])
                if old >= 0:
                    bupd.append((j, old, -1))
                    self.bank_slot[j, old] = -1
                self.bank_owner[j, slot] = -1
                self.bank_busy[j, slot] = True
                self.bank_coming[j, e] = True
                bjobs.append((j, e, slot))
                self.n_feed_refill += 1
            self.feed_bjobs = []
        if scores is not None and BAND_FEED > 0 and self.band_cmd is not None:   # 3c. score-fed band entries
            self.fcredit = np.minimum(self.fcredit + BAND_FEED * ntok * self.cw,
                                      np.maximum(1.0, BAND_FEED * ntok * self.cw) + 1.0)
            for _ in range(0 if "feed" in pause else min(2, int(self.fcredit.max()))):
                n0 = len(self.band_wait)
                self._band_feed(scores, band_upd, bupd)
                if len(self.band_wait) == n0:
                    break
        t = self._lap("bank", t)
        # one write per (layer, expert), the last value (the host's state): an indexed write with an entry twice is
        # undefined, and one tick can acknowledge a band entry and replace it (or refill a slot and give it away)
        n0 = len(upd) + len(bupd) + len(band_upd)
        upd, bupd, band_upd = _last(upd), _last(bupd), _last(band_upd)
        self.n_twice = getattr(self, "n_twice", 0) + n0 - len(upd) - len(bupd) - len(band_upd)
        if bupd:
            with torch.cuda.stream(gs):
                self._write(self.bank_map, bupd, gs)
                if self.bank_map_wing is not None:      # the wing's copy: B's experts stay unmapped there
                    self._write(self.bank_map_wing, [(j, e, -1 if self.wing_mask[j, e] else v) for j, e, v in bupd], gs)
        if wb_issue:              # after the unmaps: no step queued from here on reads those slots; the copies wait
            ev_u = torch.cuda.Event()                              # for every earlier step that still might
            ev_u.record(gs)
            self._wb_start(ev_u, wb_issue)
        if bjobs:
            ev_b = torch.cuda.Event()
            ev_b.record(gs)                         # after the victims' unmaps: no later step reads those slots
            for j, e, slot in bjobs:
                self.bank_flight[(j, slot)] = (e, self.pool.submit(self._bank_job, j, e, slot, ev_b))
        if upd:                       # one indexed write, from a pinned ring (no host wait)
            with torch.cuda.stream(gs):
                self._write(self.row_map, upd, gs)
        if band_upd:
            with torch.cuda.stream(gs):
                self._write(self.band_map, band_upd, gs)
        if any(w[0] is None for w in self.band_wait):     # after this tick's map writes: once the GPU is past them, no
            ev_s = torch.cuda.Event()                     # step still sends a call that names a handed-over slot
            ev_s.record(gs)
            for w in self.band_wait:
                if w[0] is None:
                    w[0] = ev_s
        if RES_STREAM:                                    # the next replay (or the first MoE layer) waits for this
            self.tick_ev = torch.cuda.Event()
            self.tick_ev.record(gs)
        t = self._lap("writes", t)
        free = self._row_free(gs) if jobs else None
        for j, e_in, row, v_out in jobs:          # the victims are unmapped (above) before any merge into their rows
            buf = self.free.pop()
            bslot = int(self.bank_slot[j, e_in]) if self.G else -1
            if bslot >= 0 and self.bank_busy[j, bslot]:
                bslot = -1
            if bslot >= 0:
                self.bank_ref[j, bslot] += 1        # the slot cannot be refilled while this promotion reads it
            self.flight[(j, row)] = (e_in, self.pool.submit(self._job, j, e_in, buf, bslot, row, free), buf, bslot, v_out)
        t = self._lap("submit", t)
        if self.ring_head - self.ring_tail < RING:                              # 4. this step's scores
            slot = self.ring_head % RING
            self.side.wait_stream(main)
            with torch.cuda.stream(self.side):
                self.ring[slot][0].copy_(self.score, non_blocking=True)
                self.ring[slot][1].copy_(self.stats, non_blocking=True)
                self.ring[slot][2].copy_(self.acc, non_blocking=True)
                ev2 = torch.cuda.Event()
                ev2.record(self.side)
            self.ring_ev[slot] = ev2
            self.ring_head += 1
        self._lap("d2h", t)
        if time.time() - self.t_log > LOG_S:
            self._log()

    # ------------------------------------------------------------------------------------- K31_RES_PLAN
    def bind_plan(self, owners, me: int, owner_cks: int) -> None:
        """K31_RES_PLAN's inputs (hook, right after the lockstep's rendezvous): the owner table, this station's universe
        (0 = A), the owner table's checksum. The plan's start sets are the shared rank order (K31_RES_PLAN_RANK) cut by
        the table, with this station's slots per layer for both universes (equal slots: both stations run the same
        maps); this station's rows must hold exactly its universe's start set."""
        import json
        from . import owner as _ow
        me = int(me)
        if not 0 <= me < owners.n_ranks:
            raise ValueError(f"K31_RES_PLAN: rank {me} out of range 0..{owners.n_ranks - 1}")
        if list(owners.layers) != list(self.idx):
            raise RuntimeError("K31_RES_PLAN: the owner table's layers are not the residency's")
        raw = json.load(open(PLAN_RANK))
        rk = raw.get("layers", raw)
        order = [rk[str(i)] for i in self.idx]
        slots = self.resident.sum(1)
        own_counts = np.stack([(owners.table == u).sum(axis=1) for u in range(owners.n_ranks)])
        for u in range(owners.n_ranks):
            over = np.nonzero(slots > own_counts[u])[0]
            if over.size:
                j = int(over[0])
                raise RuntimeError(
                    f"K31_RES_PLAN: layer {self.idx[j]} requests {int(slots[j])} resident rows, exceeding universe "
                    f"{_ow.rank_name(u)}'s {int(own_counts[u, j])} owned experts (n_ranks={owners.n_ranks}; "
                    f"cap K31_HBM_MAP with tools/duo/hbmmap.py --own-ranks {owners.n_ranks})"
                )
        start = _ow.plan_start(owners, order, slots)
        bad = np.nonzero((start[me] != self.resident).any(1))[0]
        if bad.size:
            j = int(bad[0])
            raise RuntimeError(f"K31_RES_PLAN: this station's rows are not its universe's start set in {bad.size} layers "
                               f"(layer {self.idx[j]}: {int((start[me][j] & ~self.resident[j]).sum())} start experts "
                               f"without a row, {int((self.resident[j] & ~start[me][j]).sum())} rows outside it); its "
                               f"rank file must list its universe's experts in {PLAN_RANK}'s order first")
        self.plan_args = (owners, start, me, int(owner_cks))
        if owners.n_ranks == 2:
            peers = f"the peer {int(start[1 - me].sum())}"
        else:
            peers = "peers " + ", ".join(f"{_ow.rank_name(u)} {int(start[u].sum())}" for u in range(owners.n_ranks)
                                         if u != me)
        _LOG(f"K31_RES_PLAN: start sets from {PLAN_RANK} cut by the owner table {owner_cks:016x}: this station "
             f"(universe {_ow.rank_name(me)}) {int(start[me].sum())} rows, {peers}")

    def _plan_build(self) -> None:
        from . import owner as _ow
        if self.plan_args is None:
            raise RuntimeError("K31_RES_PLAN: no plan inputs (bind_plan runs at the lockstep's rendezvous: K31_LS)")
        owners, start, me, cks = self.plan_args
        if (start[me] != self.resident).any():
            raise RuntimeError("K31_RES_PLAN: this station's rows changed before serving began")
        if MAX_FLIGHT < PLAN_FLIGHT:
            raise RuntimeError(f"K31_RES_PLAN: K31_PROMOTE_FLIGHT={MAX_FLIGHT} read buffers for a plan of {PLAN_FLIGHT} "
                               f"pending swaps (K31_RES_PLAN_FLIGHT): give the station at least as many")
        price = price_table(PRICE_FILE, self.idx) if PRICE_FILE else None
        self.plan = _ow.Plan(owners, start, self.P, self.cw, P=DET[0], D=DET[1], max_pending=PLAN_FLIGHT,
                             prompt=PROMPT_PLAN if RES_PROMPT else None, now=PROMPT_NOW, price=price,
                             age=SCORE_AGE)
        if price is not None:
            late = [k for k, i in enumerate(self.idx) if int(i) >= 48]
            share = 100 * price[late].sum() / price.sum()
            _LOG(f"K31_RES_PROMPT_PRICE: a prompt decision's swaps in one order across layers, by price x gain "
                 f"({PRICE_FILE}: {price.min()}-{price.max()}, layers 48 and later {share:.1f}% of the price); a "
                 f"prompt's last decision and decode decisions by rounds as before")
        if RES_PROMPT:
            _LOG(f"K31_RES_PROMPT: the plan also decides after every forward of {PROMPT_PLAN[0]} prompt rows or more: "
                 f"{PROMPT_PLAN[1]} swaps pending per universe, {PROMPT_PLAN[2]} rounds per layer, landing {PROMPT_PLAN[3]} "
                 f"tick(s) later; {MAX_FLIGHT} read slots{' (K31_MERGE_CPU: no HBM buffers)' if self.cpu_merge else ''}"
                 f"{'' if MAX_FLIGHT >= PROMPT_PLAN[1] else ': fewer than the budget, the rest wait'}"
                 f"{'; from each prompt forward its own scores (K31_RES_PROMPT_NOW)' if PROMPT_NOW else ''}")
        self.me = me
        self.plan_wait, self.plan_late = [], {}
        self.n_late, self.ticks_late = [0, 0, 0], [0, 0, 0]
        self.n_plan_wait = self.n_plan_drop = self.n_plan_net = 0
        self._plan_word_write()

    def _plan_word_write(self) -> None:
        """The plan hash into the exchange's trailer: LockStep.set_plan(h) writes owner checksum ^ h into its device
        word on the current stream (the forwards' own), here between forwards on the engine thread, so the next
        forward's sends carry it and both stations compare it at every exchange (agreed 12-10:
        the lockstep owns the word)."""
        if self.plan_set is not None:
            self.plan_set(self.plan.last_hash)

    def _split_handoff(self, S: int, prev: int, src: int, big: bool, last: bool) -> None:
        """K31_RES_SPLIT: the decode decision of tick S frozen with what today's tick reads for it: the score ring's slot
        of forward src (its event), the tokens credited since the last decision, the accepted count seen. The engine
        thread clears its own counters here as the inline decision does. The decision is made and committed at S + 1
        (_split_commit); with K31_RES_SPLIT_HELPER it is made on the helper from here on. The tick's other decisions
        from these scores (the band feed: _decide_rest) wait for the commit with it; _tick_det hands off no decision
        with bank refills to decide."""
        if self.det_ring_step[prev] != src or self.ring_ev[prev] is None:
            raise RuntimeError(f"K31_RES_PLAN: no scores for the decision at tick {S}")
        if TICK_CHECK:                                               # (K31_RES_TICK_CHECK: armed on the plan before
            self._check_hash()                                       #  it leaves the engine thread)
        acc = bool(self.accepted)
        snap = (self.det_tok, getattr(self, "eager_tokens", 0) if acc else 0, getattr(self, "acc_seen", 0) if acc else 0)
        self.det_tok = 0
        if acc:
            self.eager_tokens = 0
        shadow = None
        if SPLIT_CHECK:
            self.n_split_dec = getattr(self, "n_split_dec", 0) + 1
            if self.n_split_dec % SPLIT_CHECK == 0:
                import copy
                shadow = copy.deepcopy(self.plan)
        args = (self.plan, S, prev, big, last, snap, acc)
        if not SPLIT_HELPER:                                         # (deferred: made at the commit, here)
            self.split_out = (S, args, shadow, last)
            return
        if getattr(self, "split_pool", None) is None:                # (the helper: the engine's device current on it)
            dev = self.dev
            self.split_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="k31-split",
                                                 initializer=lambda: torch.cuda.set_device(dev))
        self.split_out = (S, self.split_pool.submit(self._split_decide, *args), shadow, last)

    def _split_decide(self, plan, S: int, prev: int, big: bool, last: bool, snap: tuple, acc: bool) -> dict:
        """K31_RES_SPLIT: the inline decision's reads and plan step from the frozen inputs, at the commit or on the helper
        (the plan object passed in, so a mode switch's new plan is never touched)."""
        det_tok, eager, acc_seen = snap
        w0 = time.time_ns()
        self.ring_ev[prev].synchronize()                             # (the copy after forward S - 1; no GIL held)
        w1 = time.time_ns()
        sc, cnt, accv = self.ring[prev]
        scores = sc.numpy().copy()
        stats = cnt.numpy().copy()
        ntok, a = det_tok, None
        if acc:
            a = int(accv[0])
            ntok = a - acc_seen + eager
        if plan.t != S:
            raise RuntimeError(f"K31_RES_SPLIT: the plan is at tick {plan.t}, the decision at {S}")
        out = plan.step(ntok, scores, big=big, last=last)
        return {"S": S, "scores": scores, "stats": stats, "ntok": ntok, "acc": a, "out": out, "hash": plan.last_hash,
                "hash_ns": getattr(plan, "hash_ns", None), "w": (w0, w1), "done": time.time_ns()}

    def _split_commit(self, S: int, jobs: list, bjobs: list, bupd: list, band_upd: list, word: bool = True):
        """K31_RES_SPLIT, at the residency's first work after tick S - 1 (tick S's start, before its landings, or a
        prompt sub-tick of forward S before its own): the decision frozen at S - 1, made here (deferred: the wait for its
        scores and the plan step on the engine thread) or joined (K31_RES_SPLIT_HELPER; a join that waits is counted with
        its time), and committed as the inline decision would have been at S - 1, on the state tick S - 1 ended with
        (nothing has changed it since): the counters, this station's decided swaps queued and started (into `jobs`,
        largest gains first by the decision's scores, landing ticks as at S - 1), then _decide_rest from the same scores
        and tokens (the band feed's entries landing at S - 1 + D, their map entries into `bupd` / `band_upd`; bank
        refills, into `bjobs` with their landing tick S - 1 + D, only if one came here: _tick_det hands off no decision
        with refills to decide). The plan word (the hash step S - 1 returned) is written
        here, between forwards; a sub-tick's commit (word=False) leaves it to tick S (split_word). Returns the decision's
        scores."""
        S0, job, shadow, last = self.split_out
        self.split_out = None
        if S0 != S - 1:
            raise RuntimeError(f"K31_RES_SPLIT: the decision of tick {S0} committed at tick {S}")
        st = self.__dict__.setdefault("split_stats", [0, 0, 0.0, 0, 0, 0.0, 0.0])   # decisions, that waited, the wait's ms,
        helper = not isinstance(job, tuple)                          # checked, differing, the step's ms, ready to commit ms
        waited = (not job.done()) if helper else False
        if restrace.ON:                                              # (K31_RES_TRACE: the wait for the scores or the join,
            restrace.lap("w0")                                       #  as this tick's wait)
        b0 = time.perf_counter()
        if helper:
            res = job.result()                                       # (a failed decision fails the step here)
        else:
            res = self._split_decide(*job)
            waited = res["w"][1] - res["w"][0] > 50_000              # (the scores not in yet: over 50 us)
        b1 = time.perf_counter()
        if restrace.ON:
            restrace.lap("w1")
        st[0] += 1
        if waited:
            st[1] += 1
            st[2] += ((b1 - b0) * 1e3) if helper else (res["w"][1] - res["w"][0]) / 1e6
        st[5] += (res["done"] - res["w"][1]) / 1e6
        if helper and not waited:                                    # (the helper's result waited for the commit)
            st[6] += max(0.0, (time.time_ns() - res["done"]) / 1e6)
        if res["acc"] is not None:
            self.acc_seen = res["acc"]
            self.n_acc += res["ntok"]
        self.last_scores, self.last_stats = res["scores"], res["stats"]
        self.plan_wait += [(j, e, v, land) for (u, j, e, v, land) in res["out"]["decided"] if u == self.me]
        if shadow is not None:                                       # (K31_RES_SPLIT_CHECK: the same step inline)
            o2 = shadow.step(res["ntok"], res["scores"], big=False, last=last)
            st[3] += 1
            if shadow.last_hash != res["hash"] or o2["decided"] != res["out"]["decided"] or shadow.t != self.plan.t:
                st[4] += 1
        if not word:                                                 # (a prompt sub-tick's: mid-forward, so the word
            self.split_word = res["hash"]                            #  waits for tick S, between forwards)
        elif self.plan_set is not None:
            self.plan_set(res["hash"])
        if restrace.ON and res["hash_ns"]:
            restrace.put("hash0", res["hash_ns"][0])
            restrace.put("hash1", res["hash_ns"][1])
        if PLAN_TRACE:
            self.plan_trace.append(f"{S0}/{res['ntok']}/{_fingerprint(res['scores']):08x}/{res['hash'] & 0xFFFFFFFF:08x}")
        self._plan_start_waiting(jobs, S0, res["scores"])            # (the inline decision's start, at S0)
        nb = len(bjobs)
        self._decide_rest(S0, res["scores"], res["ntok"], bupd, band_upd, bjobs)
        bjobs[nb:] = [(j, e, slot, S0 + DET[1]) for j, e, slot in bjobs[nb:]]   # (refills land as at S0)
        return res["scores"]

    def _decide_rest(self, S: int, scores, ntok: int, bupd: list, band_upd: list, bjobs: list) -> None:
        """A K31_RES_DET decision's work after the plan's (its swaps), at the decision tick S or (K31_RES_SPLIT) at its
        commit, from the decision's scores and credited tokens: bank refills by the scores (K31_BANK_PROMOTE; none with
        K31_BANK_OWN unless the station served alone), the refills that give the victims of acknowledged band entries
        their entrants' bank slots, then the score-fed band entries (K31_BAND_FEED), which land at S + D. Without scores
        (no plan, no snapshot) only the refills of acknowledged entries."""
        D = DET[1]
        if scores is not None and self.PB > 0 and self.G:
            self.bcredit = np.minimum(self.bcredit + self.PB * ntok * self.cw,
                                      np.maximum(1.0, self.PB * ntok * self.cw) + 1.0)
            for _ in range(min(4, int(self.bcredit.max()))):
                n0 = len(bjobs)
                self._bank_swaps(scores, bupd, bjobs)
                if len(bjobs) == n0:
                    break
        if self.feed_bjobs:                                          # victims of applied band entries
            room = 3 * self._caps()[1] - len(self.bank_flight) - len(bjobs)
            self.n_feed_drop += max(0, len(self.feed_bjobs) - max(room, 0))
            for j, e, slot in self.feed_bjobs[:max(room, 0)]:
                if self.bank_busy[j, slot] or self.bank_ref[j, slot] > 0 or self.resident[j, e] or \
                        self.banded[j, e]:
                    continue
                old = int(self.bank_owner[j, slot])
                if old >= 0:
                    bupd.append((j, old, -1))
                    self.bank_slot[j, old] = -1
                self.bank_owner[j, slot] = -1
                self.bank_busy[j, slot] = True
                self.bank_coming[j, e] = True
                bjobs.append((j, e, slot))
                self.n_feed_refill += 1
            self.feed_bjobs = []
        if scores is not None and BAND_FEED > 0 and self.band_cmd is not None:
            self.fcredit = np.minimum(self.fcredit + BAND_FEED * ntok * self.cw,
                                      np.maximum(1.0, BAND_FEED * ntok * self.cw) + 1.0)
            nb0 = len(self.band_wait)
            for _ in range(min(2, int(self.fcredit.max()))):
                n0 = len(self.band_wait)
                self._band_feed(scores, band_upd, bupd)
                if len(self.band_wait) == n0:
                    break
            for w in self.band_wait[nb0:]:
                self.det_apply[(2, int(w[1]), int(w[2]))] = S + D
            if restrace.ON:                                          # (K31_RES_TRACE: the band feed's end)
                restrace.lap("feed")

    def split_discard(self) -> None:
        """K31_RES_SPLIT: a decision still with the helper is waited for and dropped (a mode switch or a restart replaces
        the plan; nothing of it is committed), and a sub-tick's commit's word not yet written is dropped with the plan
        it belonged to."""
        self.split_word = None
        if getattr(self, "split_out", None) is not None:
            job = self.split_out[1]
            self.split_out = None
            self.n_split_drop = getattr(self, "n_split_drop", 0) + 1
            if not isinstance(job, tuple):                           # (the helper's: waited for, then dropped)
                try:
                    job.result()
                except Exception as ex:                              # noqa: BLE001 (dropped with the decision)
                    _LOG(f"K31_RES_SPLIT: a dropped decision had failed: {ex!r}")

    def _plan_start_waiting(self, jobs: list, S: int, scores=None) -> None:
        """This station's planned swaps whose victim holds its row now: the victim leaves (for the realization's
        bookkeeping; its row stays mapped until the entrant lands) and the entrant's read starts. Swaps still waiting
        that a later one undoes are first reduced to their net (_net: after it no waiting swap depends on another one);
        with more of them than free read buffers, at a decision (`scores`), the largest gains start first. So a station
        slower than the plan keeps the plan's most useful experts, at a bounded distance. A swap whose victim is still
        landing (its own promotion late), or whose entrant is (an earlier promotion of it still being read), waits. One
        whose victim never got its row (its read failed) takes the row of an expert the plan has let go (_plan_stray);
        with none it is dropped and counted. One whose entrant the station already holds needs no read. A start past the
        planned landing tick counts as a late landing."""
        wait = self.plan_wait
        if not wait:
            return
        n0 = len(wait)
        if n0 > 1:
            wait = _net(wait)
            self.n_plan_net += n0 - len(wait)
        nfree = len(self.free) - len(jobs)
        if scores is not None and len(wait) > nfree:
            wait = _by_gain(wait, scores, self.cw)
        keep = []
        for i, item in enumerate(wait):
            j, e, v, land = item
            if nfree <= 0:
                keep += wait[i:]
                self.n_plan_wait += len(wait) - i
                break
            if self.resident[j, e]:                      # the station holds the entrant already (a failed read gave
                self.n_plan_net += 1                     # it its row back): nothing to read, the victim stays
                continue
            if not self.resident[j, v] or self.coming_m[j, e]:
                if self.coming_m[j, v] or self.coming_m[j, e]:
                    # the victim's own promotion is still landing, or the entrant's earlier one (a short lead, K31_RES_DET
                    # P,D with D = P, makes both possible: the plan lands what this station is still reading)
                    keep.append(item)
                    self.n_plan_wait += 1
                    continue
                v = self._plan_stray(j, wait)
                if v < 0:
                    self.n_plan_drop += 1
                    continue
            row = int(self.row_of[j][v])
            self.row_of[j][v] = -1
            self.resident[j, v] = False
            self.res[j].pop(row, None)
            self.coming_m[j, e] = True
            jobs.append((j, e, row, v, max(land, S + 1)))
            if land <= S:                                # started at or after its planned landing: late
                self.plan_late[(1, j, row)] = land
            nfree -= 1
        self.plan_wait = keep

    def _plan_stray(self, j: int, wait: list) -> int:
        """An expert of layer j that this station still holds though the plan has let it go (a failed read gave it its
        row back, or a dropped swap left it), and that no waiting swap will take out: -1 if none."""
        held = self.resident[j] & ~self.plan.members[self.me][j] & ~self.plan.coming[self.me][j]
        for i in wait:
            if i[0] == j:
                held[i[2]] = False
        k = np.nonzero(held)[0]
        return int(k[0]) if k.size else -1

    def _read_done(self, k, band=None) -> bool:
        """K31_RES_DET_SOFT: whether job k can land without waiting: its read done (promotion, bank refill), or (band
        entry) acknowledged by the sidecar or never posted. band: (posted entry -> seq, entries not yet posted), built
        once per tick by _band_state."""
        if k[0] == 1:
            return self.flight[(k[1], k[2])][1].done()
        if k[0] == 0:
            return self.bank_flight[(k[1], k[2])][1].done()
        if k[0] == 2 and band is not None:
            key = (int(k[1]), int(k[2]))
            if key in band[0]:
                return band[0][key] in self.det_acks
            return key not in band[1]
        return True

    def _band_state(self):
        """The band entries' state for _read_done, after posting what can be posted and collecting acknowledgements
        (no waits)."""
        if self.band_cmd is None:
            return None
        if self.band_wait or self.ring_copy:
            self._band_post_ready()
        for sq, status in self.band_cmd.poll():
            self.det_acks[sq] = status
        posted = {(int(v[0]), int(v[1])): sq for sq, v in self.band_pending.items()}
        waiting = {(int(w[1]), int(w[2])) for w in self.band_wait} | \
            {(int(c[1][1]), int(c[1][2])) for c in self.ring_copy}
        return posted, waiting

    # ------------------------------------------------------------------------------------- K31_RES_DET
    _DET_ORDER = {2: 0, 0: 1, 1: 2, 3: 3}     # within a tick: band acknowledgements, refills, promotions, write-backs

    def _due(self, S: int) -> list:
        """The jobs due by tick S in the order they land: by kind, then the longest overdue first (K31_LAND_MAX keeps the
        rest for the next tick: by layer alone a steady backlog would keep the last layers waiting), then by layer."""
        return sorted((k for k, a in self.det_apply.items() if a <= S),
                      key=lambda k: (self._DET_ORDER[k[0]], self.plan_late.get(k, S), k[1:]))

    def sub_layer(self, layer: int, first_layer: int) -> bool:
        """Whether a prompt forward's MoE layer `layer` has a sub-tick (K31_RES_PROMPT_SUB; none while a graph is
        captured)."""
        return DET is not None and PROMPT_SUB > 0 and getattr(self, "plan", None) is not None and \
            (layer - first_layer) % PROMPT_SUB == PROMPT_SUB - 1 and not torch.cuda.is_current_stream_capturing()

    def join_layer(self, layer: int) -> bool:
        """K31_RES_PROMPT_BESIDE: before layer `layer`'s plan (prompt_path), the forward's stream waits for the sub-tick
        that last changed that layer's rows or maps; nothing when none did since the forward's tick (which joins all of
        them: tick_ev). Returns whether it waited."""
        le = getattr(self, "land_ev", None)
        if not le or torch.cuda.is_current_stream_capturing():
            return False
        ev = le.pop(layer, None)
        if ev is None:
            return False
        torch.cuda.current_stream(self.dev).wait_event(ev)
        self.n_join = getattr(self, "n_join", 0) + 1
        return True

    def det_prompt_sub(self, layer: int, first_layer: int) -> int:
        """K31_RES_PROMPT_SUB: a realization-only sub-tick inside a prompt forward (prompt_path, every PROMPT_SUB MoE
        layers; nothing while a graph is captured). The host first waits for the GPU to pass the previous sub-tick, so a
        forward's sub-ticks follow the GPU through the chunk and reads have time to finish; then the promotions due by
        this forward (det_apply <= det_step, the tick it ends with) whose reads are done land (K31_RES_PROMPT_SUB_LAND:
        at most that many, the longest overdue first): merges and map writes on the residency stream after the layers
        queued so far. Before the layer's plan (as served): this forward's later layers wait for them. K31_RES_PROMPT_BESIDE
        (prompt_path calls it at the end of the layer's expert step): the forward's stream does not wait here; each layer
        whose rows or maps changed waits before its own plan (join_layer). Their buffers return to the pool and the plan's
        waiting swaps start. No decision of its own, no plan step: the plan stays alike (K31_RES_SPLIT: a decode decision
        of the tick before this forward is first committed, with its plan step from that tick's frozen inputs, as at tick
        S's start; its word waits for tick S). Returns the number landed."""
        if not self.sub_layer(layer, first_layer):
            return 0
        main = torch.cuda.current_stream(self.dev)
        evs = getattr(self, "sub_evs", None)
        if evs is None:
            evs = self.sub_evs = []
        if len(evs) >= PROMPT_LAG:
            evs[-PROMPT_LAG].synchronize()                           # the GPU has passed the sub-tick LAG before this one
        self.sub_ev = torch.cuda.Event()
        self.sub_ev.record(main)
        evs.append(self.sub_ev)
        del evs[:-PROMPT_LAG]
        S = self.det_step                                            # this forward's tick (it ends with it)
        started = getattr(self, "sub_started", None)                 # (j, row) -> the forward a sub-tick started its read in
        if started is None:
            started = self.sub_started = {}
        gs = main
        if RES_STREAM:
            if self.rstream is None:
                self.rstream = torch.cuda.Stream(self.dev)
            gs = self.rstream
            gs.wait_stream(main)
        prof = _pprof().on()                                         # (K31_PROMPT_PROF: the work's time on its stream)
        if prof:
            g0 = _pprof().stamp(gs)
        upd, merged, bupd, band_upd, wb_issue = [], [], [], [], []
        landed = capped = 0
        jobs, bjobs = [], []
        committed = getattr(self, "split_out", None) is not None     # K31_RES_SPLIT: the decode decision of tick S - 1,
        if committed:                                                # committed on the state that tick ended with,
            self._split_commit(S, jobs, bjobs, bupd, band_upd, word=False)   # before this forward's landings change it
        ready = [k for k in self._due(S) if k[0] == 1 and self._read_done(k, None)]   # (promotions whose reads are done;
        if SUB_LAND and len(ready) > SUB_LAND:                       # the rest at the tick)
            # K31_RES_PROMPT_SUB_LAND: the longest overdue first; among the rest the layers this forward reads next
            # (after this one), then those it has passed (read from the next forward on); the others at the next ones
            nxt = layer if BESIDE else layer - 1
            ready.sort(key=lambda k: (self.plan_late.get(k, S), self.st[k[1]].idx <= nxt, self.st[k[1]].idx))
            capped = len(ready) - SUB_LAND
            ready = ready[:SUB_LAND]
        for k in ready:
            del self.det_apply[k]
            if started.pop((k[1], k[2]), -1) == S:                   # read and landed inside this forward (SAME)
                self.n_sub_same = getattr(self, "n_sub_same", 0) + 1
            if k in self.plan_late:
                self.n_late[0] += 1
                self.ticks_late[0] += S - self.plan_late.pop(k)
            self._det_land_promo(k[1], k[2], gs, merged, upd, bupd, band_upd, wb_issue)
            landed += 1
        if merged:
            ev = torch.cuda.Event()
            ev.record(gs)
            for buf in merged:
                self.buf_ev[buf] = ev
                self.free.append(buf)
        if prof:
            g1 = _pprof().stamp(gs)
        self._plan_start_waiting(jobs, S - 1 if PROMPT_SAME else S)  # (K31_RES_PROMPT_SAME: may land in this forward)
        upd, bupd, band_upd = _last(upd), _last(bupd), _last(band_upd)
        touched = {t[0] for t in upd} | {t[0] for t in bupd} | {t[0] for t in band_upd} | {t[0] for t in wb_issue}
        if bupd:
            with torch.cuda.stream(gs):
                self._write(self.bank_map, bupd, gs)
                if self.bank_map_wing is not None:
                    self._write(self.bank_map_wing, [(j, e, -1 if self.wing_mask[j, e] else v) for j, e, v in bupd], gs)
        if wb_issue:
            ev_u = torch.cuda.Event()
            ev_u.record(gs)
            self._wb_start(ev_u, wb_issue)
            for j, _v, wslot, _wb, _st in wb_issue:
                self.det_apply[(3, j, wslot)] = S + DET[1]
        if upd:
            with torch.cuda.stream(gs):
                self._write(self.row_map, upd, gs)
        if band_upd:
            with torch.cuda.stream(gs):
                self._write(self.band_map, band_upd, gs)
        if BESIDE:
            if gs is not main and (touched or merged):
                ev = torch.cuda.Event()
                ev.record(gs)
                le = getattr(self, "land_ev", None)
                if le is None:
                    le = self.land_ev = {}
                for j in touched:                                    # each of these layers waits before its own plan
                    le[self.st[j].idx] = ev
                self.tick_ev = ev                                    # (and anything else that joins the residency)
        elif gs is not main and (landed or jobs):
            ev = torch.cuda.Event()
            ev.record(gs)
            main.wait_event(ev)                                      # this forward's later layers read the new maps
            self.tick_ev = ev
        if prof:
            _pprof().sub(layer, landed, capped, g0, g1, _pprof().stamp(gs), len(jobs))
        free = self._row_free(gs) if jobs else None
        for job in jobs:
            j, e_in, row, v_out = job[:4]
            buf = self.free.pop()
            bslot = int(self.bank_slot[j, e_in]) if self.G else -1
            if bslot >= 0 and self.bank_busy[j, bslot]:
                bslot = -1
            if bslot >= 0:
                self.bank_ref[j, bslot] += 1
            self.flight[(j, row)] = (e_in, self.pool.submit(self._job, j, e_in, buf, bslot, row, free), buf, bslot, v_out)
            self.det_apply[(1, j, row)] = job[4] if len(job) > 4 else S + DET[1]
            started[(j, row)] = S
        if bjobs:                                                    # (K31_RES_SPLIT: the commit's bank refills, after
            ev_b = torch.cuda.Event()                                #  their victims' unmaps above, landing as at S - 1)
            ev_b.record(gs)
            for j, e, slot, land in bjobs:
                self.bank_flight[(j, slot)] = (e, self.pool.submit(self._bank_job, j, e, slot, ev_b))
                self.det_apply[(0, j, slot)] = land
        if landed or jobs or bjobs or committed:
            self.ver = getattr(self, "ver", 0) + 1                   # (celane's order stash: the host's state changed)
        self.n_sub += 1
        self.n_sub_land += landed
        self.n_sub_cap = getattr(self, "n_sub_cap", 0) + capped
        return landed

    def _tick_det(self, tokens: int) -> None:
        """K31_RES_DET's tick (see DET): lands the jobs due at this tick in a fixed order (waiting for them if they are
        not done), decides at every P-th tick from the previous tick's scores, and copies this tick's scores. The
        landing bodies mirror _tick's; decisions use _tick's candidate lists with fixed budgets."""
        P, D = DET
        S = self.det_step
        self.det_step += 1
        if restrace.ON:                                              # (K31_RES_TRACE: the tick's row, its entry)
            restrace.begin(S)
        n_deferred = 0
        self.sub_ev = None                                           # (K31_RES_PROMPT_SUB: the next forward's own chain)
        self.sub_evs = []
        if getattr(self, "land_ev", None):                           # (K31_RES_PROMPT_BESIDE: this tick's tick_ev, after
            self.land_ev.clear()                                     # all of their work, is joined by the next forward)
        self.ver = getattr(self, "ver", 0) + 1                       # (celane's order stash)
        if not hasattr(self, "sect"):
            self.sect, self.sect_log = {"land": 0.0}, {}             # ("land" first, its sub-laps by job kind after)
        self.lap_dec = False
        t = time.perf_counter()
        # K31_RES_PROMPT: this forward's prompt rows (counted alike on both stations); the decision at this tick reads the
        # previous forward's scores, so it is a prompt decision when that forward read a prompt chunk (K31_RES_PROMPT_NOW:
        # this forward's own, when this forward read one: det_source)
        tot = getattr(self, "eager_total", 0)                        # (getattr: objects the tests build by hand)
        rows_now = tot - getattr(self, "eager_mark", 0)
        self.eager_mark = tot
        dec, big, src = det_source(S, P, rows_now, getattr(self, "fwd_rows_prev", 0))
        self.fwd_rows_prev = rows_now
        # K31_RES_PROMPT_PRICE: whether the forward whose scores this decision reads left fewer than K31_RES_PROMPT_ROWS
        # rows of its prompt (the hook sets prompt_last from the scheduler's output before each forward's tick)
        last_now = bool(getattr(self, "prompt_last", False))
        self.prompt_last = False
        last = last_now if src == S else bool(getattr(self, "fwd_last_prev", False))
        self.fwd_last_prev = last_now
        main = torch.cuda.current_stream(self.dev)
        snapped = dec and src == S
        ddec = dec and not snapped and not big                       # (a decode decision: K31_LAND_DEC, K31_RES_SCORE_WAIT)
        self.lap_dec = bool(dec)                                     # (_lap: a decision tick's sections, apart)
        waited = False                                               # (K31_RES_TRACE: w0 / w1 stamped once a tick)
        if snapped:                                                  # K31_RES_PROMPT_NOW: this forward's own scores,
            self._score_copy(main, S % RING)                         # snapshot after its last kernel; the host waits
            self.det_ring_step[S % RING] = S                         # for the GPU to finish it (the reads started at
            if restrace.ON:                                          # the last decision are then done too)
                restrace.lap("w0")
            self.ring_ev[S % RING].synchronize()
            if restrace.ON:
                restrace.lap("w1")
            waited = True
            t = self._lap("now", t)
        elif RES_PROMPT and dec and not (ddec and (SCORE_WAIT_LATE or (SPLIT and PLAN))):   # (K31_RES_SPLIT: never here)
            prev = src % RING                                        # (wait for the scores first: the reads started at
            if self.det_ring_step[prev] == src and self.ring_ev[prev] is not None:     # the last decision are then done
                if restrace.ON:                                      # and land now, for the forward after this one;
                    restrace.lap("w0")                               # K31_RES_SCORE_WAIT=late: decode decisions wait
                self.ring_ev[prev].synchronize()                     # in the scores section below instead)
                if restrace.ON:
                    restrace.lap("w1")
                waited = True
        gs = main
        if RES_STREAM:
            if self.rstream is None:
                self.rstream = torch.cuda.Stream(self.dev)
            gs = self.rstream
            gs.wait_stream(main)
            if restrace.ON:                                          # (K31_RES_TRACE: where the tick's GPU work begins)
                restrace.stamp(gs, S, "r0")
        upd, merged, bupd, band_upd, wb_issue = [], [], [], [], []
        jobs, bjobs = [], []
        if getattr(self, "split_out", None) is not None:             # K31_RES_SPLIT: the decision frozen at S - 1, made
            self._split_commit(S, jobs, bjobs, bupd, band_upd)       # (or joined) and committed on the state tick S - 1
            t = self._lap("commit", t)                               # ended with, before this tick's landings
        elif getattr(self, "split_word", None) is not None:          # (a prompt sub-tick of forward S committed it: its
            if self.plan_set is not None:                            #  word here, between forwards)
                self.plan_set(self.split_word)
            self.split_word = None
        self._mq = [] if getattr(self, "batch", False) else None     # (K31_RES_TICK_BATCH: the merges, after the loop)
        lkeys = []                                                   # (the landing hash: what landed, in order)
        if self.band_wait or self.ring_copy:                         # posting order decides nothing here
            self._band_post_ready()
        if self.band_cmd is not None and self.band_pending:
            for seq, status in self.band_cmd.poll():
                self.det_acks[seq] = status
        due = self._due(S)
        landed = [0, 0, 0, 0]
        pcap, bcap = self._land_caps(ddec)                           # (K31_LAND_MAX; K31_LAND_DEC's caps by phase)
        if restrace.ON:                                              # (K31_RES_TRACE: the landing loop's start)
            restrace.lap("l0")
        band = self._band_state() if DET_SOFT and any(k[0] == 2 for k in due) else None
        for k in due:
            if DET_SOFT and k[0] in (0, 1, 2):
                why = 0 if not self._read_done(k, band) else \
                    1 if (k[0] == 1 and 0 < pcap <= landed[1]) or (k[0] == 2 and 0 < bcap <= landed[2]) else -1
                if why >= 0:
                    if k[0] == 1:                                    # (the log line: put off unread / by the caps)
                        nd = self.__dict__.setdefault("n_defer", [0, 0])
                        nd[why] += 1
                    elif k[0] == 2 and why == 1:                     # (K31_LAND_DEC_BAND)
                        self.n_defer_band = getattr(self, "n_defer_band", 0) + 1
                    self.plan_late.setdefault(k, self.det_apply[k])   # K31_RES_DET_SOFT: lands after its read (or ack)
                    self.det_apply[k] = S + 1
                    n_deferred += 1
                    continue
            del self.det_apply[k]
            if k in self.plan_late:
                i = (1, 0, 2)[k[0]]
                self.n_late[i] += 1
                self.ticks_late[i] += S - self.plan_late.pop(k)
            landed[k[0]] += 1
            lkeys.append(k)
            tk = time.perf_counter()
            if k[0] == 0:
                self._det_land_bank(k[1], k[2], bupd)
            elif k[0] == 1:
                self._det_land_promo(k[1], k[2], gs, merged, upd, bupd, band_upd, wb_issue)
            elif k[0] == 2:
                self._det_land_band(k[1], k[2], bupd, band_upd)
            else:
                self._det_land_wb(k[1], k[2], bupd)
            kn = _LAND_LAPS[k[0]]                                    # (the log line: the land lap by kind)
            dt = time.perf_counter() - tk
            self.sect[kn] = self.sect.get(kn, 0.0) + dt
            if dec:
                sd = self.__dict__.setdefault("sect_dec", {})
                sd[kn] = sd.get(kn, 0.0) + dt
        if BAND_INDEX and landed[2] and (self.band_wait or self.ring_copy):   # entries whose slots freed meanwhile:
            self._band_post_ready()                                  # posted once here (a landing no longer posts them)
        if self._mq:                                                 # K31_RES_TICK_BATCH: the tick's merges, one launch
            self._merge_flush(gs)                                    # (before the buffers' event below)
        self._mq = None
        if merged:
            ev = torch.cuda.Event()
            ev.record(gs)
            for buf in merged:
                self.buf_ev[buf] = ev
                self.free.append(buf)
        t = self._lap("land", t)
        decided = 0
        if PLAN:
            if self.plan.t != S:
                raise RuntimeError(f"K31_RES_PLAN: the plan is at tick {self.plan.t}, the residency at {S}")
            if not dec:
                self.plan.step(0, None)                          # the plan's landings (bookkeeping only)
            self._plan_start_waiting(jobs, S)                    # swaps that waited for their victim's row
        if dec:
            prev = src % RING
            scores, ntok = None, 0
            # K31_RES_SPLIT: a decode decision frozen here and committed at the next work (nothing waited here), unless
            # it has bank refills to decide (K31_BANK_PROMOTE: the duo after a station served alone; or refills queued):
            # they read the bank records' references, which this tick's starts take before a commit, so it is inline
            split = SPLIT and PLAN and ddec and not ((self.PB > 0 and self.G) or self.feed_bjobs)
            if split:
                self._split_handoff(S, prev, src, big, last)
            elif self.det_ring_step[prev] == src and self.ring_ev[prev] is not None:
                if restrace.ON and not waited:                       # (K31_RES_SCORE_WAIT=late: the wait is here)
                    restrace.lap("w0")
                self.ring_ev[prev].synchronize()                     # the scores after forward src (S - 1, or S itself;
                if restrace.ON and not waited:                       # K31_RES_SCORE_AGE=2: S - 2)
                    restrace.lap("w1")
                sc, cnt, acc = self.ring[prev]
                scores = sc.numpy().copy()
                self.last_scores = scores
                self.last_stats = cnt.numpy().copy()
                ntok = self.det_tok + (tokens if snapped else 0)     # (K31_RES_PROMPT_NOW: this forward's tokens too)
                if self.accepted:
                    a = int(acc[0])
                    ntok, self.acc_seen = a - self.acc_seen + self.eager_tokens, a
                    self.eager_tokens = 0
                    self.n_acc += ntok
                self.det_tok = 0
            t = self._lap("scores", t)                               # (the wait for tick S - 1's copy included)
            if PLAN and not split:                                   # both universes decide; this station
                if scores is None:                                   # realizes its own
                    raise RuntimeError(f"K31_RES_PLAN: no scores for the decision at tick {S}")
                if TICK_CHECK:                                       # (K31_RES_TICK_CHECK: the hash again, in Python,
                    self._check_hash()                               #  inside the plan's step: owner.Plan.check_py)
                out = self.plan.step(ntok, scores, big=big, last=last)
                if restrace.ON:                                      # (K31_RES_TRACE: the plan hash's own stamps)
                    hn = getattr(self.plan, "hash_ns", None) or (0, 0)
                    restrace.put("hash0", hn[0])
                    restrace.put("hash1", hn[1])
                if PLAN_TRACE:
                    self.plan_trace.append(f"{S}/{ntok}/{_fingerprint(scores):08x}/{self.plan.last_hash & 0xFFFFFFFF:08x}")
                self.plan_wait += [(j, e, v, land) for (u, j, e, v, land) in out["decided"] if u == self.me]
                self._plan_start_waiting(jobs, S, scores)
                self._plan_word_write()
                t = self._lap("plan", t)
            elif scores is not None and self.P > 0:
                self.credit = np.minimum(self.credit + self.P * ntok * self.cw,
                                         np.maximum(1.0, self.P * ntok * self.cw) + 1.0)
                vupd = []                                            # victims keep their rows until the landing
                for _ in range(min(4, int(self.credit.max()))):
                    n0 = len(jobs)
                    self._swaps_all(scores, vupd, jobs)
                    if len(jobs) == n0:
                        break
            if not split:                                            # (K31_RES_SPLIT: at the commit, from its scores)
                self._decide_rest(S, scores, ntok, bupd, band_upd, bjobs)
            decided = len(jobs) + len(bjobs)
        if self.cpu_merge:                                           # K31_MERGE_CPU: the rows are written from here on
            upd += [(job[0], job[3], -1) for job in jobs if job[3] >= 0]
        t = self._lap("swaps", t)
        # one write per (layer, expert) per tick, the last value (the host's state): an indexed write with an entry twice
        # is undefined. Soft landings make that possible: a victim promoted again lands in the tick its old swap does
        n0 = len(upd) + len(bupd) + len(band_upd)
        upd, bupd, band_upd = _last(upd), _last(bupd), _last(band_upd)
        self.n_twice = getattr(self, "n_twice", 0) + n0 - len(upd) - len(bupd) - len(band_upd)
        self.land_hash = hash((getattr(self, "land_hash", 0), S, tuple(lkeys), tuple(upd), tuple(bupd), tuple(band_upd)))
        fused = getattr(self, "batch_maps", None) is not None and bool(upd or bupd or band_upd)
        if fused:                                                    # K31_RES_TICK_BATCH: the four maps' writes in one
            wing = [(j, e, -1 if self.wing_mask[j, e] else v) for j, e, v in bupd] \
                if (bupd and self.bank_map_wing is not None) else []
            self._write_many(gs, ((getattr(self, "bank_map", None), bupd), (self.bank_map_wing, wing), (self.row_map, upd),
                                  (self.band_map, band_upd)))
        elif bupd:
            with torch.cuda.stream(gs):
                self._write(self.bank_map, bupd, gs)
                if self.bank_map_wing is not None:
                    self._write(self.bank_map_wing, [(j, e, -1 if self.wing_mask[j, e] else v) for j, e, v in bupd], gs)
        if wb_issue:
            ev_u = torch.cuda.Event()
            ev_u.record(gs)
            self._wb_start(ev_u, wb_issue)
            for j, _v, wslot, _wb, _st in wb_issue:
                self.det_apply[(3, j, wslot)] = S + D
        ev_b = None
        if bjobs:
            ev_b = torch.cuda.Event()
            ev_b.record(gs)
        if upd and not fused:
            with torch.cuda.stream(gs):
                self._write(self.row_map, upd, gs)
        if band_upd and not fused:
            with torch.cuda.stream(gs):
                self._write(self.band_map, band_upd, gs)
        if TICK_CHECK and fused and self.n_tick % TICK_CHECK == 0:   # (K31_RES_TICK_CHECK: the entries as written)
            self._check_maps(gs, ((getattr(self, "bank_map", None), bupd), (self.row_map, upd), (self.band_map, band_upd)))
        if any(w[0] is None for w in self.band_wait):
            ev_s = torch.cuda.Event()
            ev_s.record(gs)
            for w in self.band_wait:
                if w[0] is None:
                    w[0] = ev_s
        if RES_STREAM:
            if restrace.ON:                                          # (K31_RES_TRACE: where the tick's GPU work ends)
                restrace.stamp(gs, S, "r1")
            self.tick_ev = torch.cuda.Event()
            self.tick_ev.record(gs)
            self.tick_ev_S = S
        t = self._lap("writes", t)
        free = self._row_free(gs) if jobs else None
        for job in jobs:
            j, e_in, row, v_out = job[:4]
            buf = self.free.pop()
            bslot = int(self.bank_slot[j, e_in]) if self.G else -1
            if bslot >= 0 and self.bank_busy[j, bslot]:
                bslot = -1
            if bslot >= 0:
                self.bank_ref[j, bslot] += 1
            self.flight[(j, row)] = (e_in, self.pool.submit(self._job, j, e_in, buf, bslot, row, free), buf, bslot, v_out)
            self.det_apply[(1, j, row)] = job[4] if len(job) > 4 else S + D     # (K31_RES_PLAN: the plan's tick)
        for b in bjobs:                                              # after the promotions: the readers take jobs in
            j, e, slot = b[0], b[1], b[2]                            # order, and a refill's lateness costs less than a
            self.bank_flight[(j, slot)] = (e, self.pool.submit(self._bank_job, j, e, slot, ev_b))   # row's
            self.det_apply[(0, j, slot)] = b[3] if len(b) > 3 else S + D   # (K31_RES_SPLIT: a commit's, its decision's)
        t = self._lap("submit", t)
        if not snapped:                                              # this tick's scores, for the decision at S + 1
            slot = S % RING                                          # (K31_RES_PROMPT_NOW: taken at the tick's start,
            self._score_copy(main, slot)                             # and this forward's tokens already credited)
            self.det_ring_step[slot] = S
            self.det_tok += tokens
        if landed != [0, 0, 0, 0] or decided:
            self.det_log.append((S, landed[1], landed[0], landed[2], decided, int(ddec)))
            if len(self.det_log) > 100000:
                del self.det_log[:50000]
        self._lap("d2h", t)
        if dec:
            self.n_tick_dec = getattr(self, "n_tick_dec", 0) + 1     # (the log line: decision ticks' sections apart)
        self.lap_dec = False
        if restrace.ON:                                              # (K31_RES_TRACE: the tick's exit and counts)
            restrace.end(S, dec, landed[1], decided, n_deferred)
        if time.time() - self.t_log > LOG_S and getattr(self, "split_out", None) is None:   # (K31_RES_SPLIT: the
            self._log()                                              # line reads the plan: not while the helper has it)

    def _land_caps(self, ddec: bool) -> tuple:
        """(promotions, band entries) this tick may land, 0 = no limit: K31_LAND_MAX on every tick, or with
        K31_LAND_DEC / K31_LAND_DEC_BAND a decode decision tick's caps and the period's other ticks' raised one."""
        P = DET[0]
        if P < 2 or not (LAND_DEC or LAND_DEC_BAND):
            return LAND_MAX, 0
        if ddec:
            return (LAND_DEC if LAND_DEC else LAND_MAX), LAND_DEC_BAND
        if not LAND_DEC or LAND_MAX <= 0:
            return LAND_MAX, 0
        return LAND_MAX + -(-max(LAND_MAX - LAND_DEC, 0) // (P - 1)), 0

    # ------------------------------------------------------------------- K31_RES_TICK_BATCH (1.10's tick item (b))
    def _merge_flush(self, gs) -> None:
        """The tick's queued merges (self._mq: buffer, module, row, in landing order) as one stager2.merge_rows launch per
        geometry, at most stager2.MROWS records a launch, on the residency's stream: merge_fast_kernel's bytes. The
        readers' copies into the buffers are complete (each job's future completes after its done event has), and each
        buffer goes back to the free list only after the event recorded after this launch (_tick_det)."""
        from . import stager2
        groups, order = {}, []
        for buf, mod, row in self._mq:
            bases, six = stager2._row(mod, row)
            key = bool(six)
            if key not in groups:
                groups[key] = []
                order.append(key)
            d_hi, d_lo = self.bufs[buf]
            groups[key].append((d_hi.data_ptr(), d_lo.data_ptr(), bases))
        with torch.cuda.stream(gs):
            for key in order:
                recs = groups[key]
                for i in range(0, len(recs), stager2.MROWS):
                    stager2.merge_rows(recs[i:i + stager2.MROWS], self.layout, key, blocks=MERGE_BLOCKS)
            if TICK_CHECK and self.n_tick % TICK_CHECK == 0:
                self._check_merge(self._mq[0])
        self.n_batch = getattr(self, "n_batch", 0) + 1
        self.n_batch_rows = getattr(self, "n_batch_rows", 0) + len(self._mq)

    def _write_many(self, gs, pairs) -> None:
        """K31_RES_TICK_BATCH: the tick's map writes, (table, [(layer, expert, value)]) pairs, each list already one entry
        per (layer, expert) (residency._last), as one stager2.scatter_maps launch reading int32 [n, 4] entries (table,
        layer, expert, value) from a pinned slot in place; a table it cannot take (not a contiguous int32 [layers, E]
        tensor) is written by _write as before."""
        from . import stager2
        tabs, rows, rest = [], [], []
        for table, upd in pairs:
            if table is None or not upd:
                continue
            if not self._map_ok(table) or len(tabs) == stager2.TABS:
                rest.append((table, upd))
                continue
            k = len(tabs)
            tabs.append(table)
            a = np.asarray(upd, dtype=np.int64).reshape(-1, 3)
            q = np.empty((a.shape[0], 4), dtype=np.int32)
            q[:, 0] = k
            q[:, 1:] = a
            rows.append(q)
        if rows:
            q = rows[0] if len(rows) == 1 else np.concatenate(rows)
            bm = self.batch_maps
            for i in range(0, q.shape[0], bm["cap"]):
                part = q[i:i + bm["cap"]]
                k = bm["head"] % len(bm["pin"])
                ev = bm["ev"][k]
                if ev is not None and not ev.query():
                    ev.synchronize()
                bm["np"][k][:part.shape[0]] = part
                with torch.cuda.stream(gs):
                    stager2.scatter_maps(bm["dev"][k].data_ptr(), part.shape[0], tabs)
                    ev = torch.cuda.Event()
                    ev.record(gs)
                bm["ev"][k] = ev
                bm["head"] += 1
        for table, upd in rest:
            with torch.cuda.stream(gs):
                self._write(table, upd, gs)

    @staticmethod
    def _map_ok(table) -> bool:
        return isinstance(table, torch.Tensor) and table.dim() == 2 and table.dtype == torch.int32 and \
            table.is_contiguous() and table.is_cuda

    def _batchable(self, mod) -> bool:
        """Whether this module's promotions merge through stager2 (hi2-k2 records or 6-bit scale rows: merge_rows
        reproduces stager2.merge's bytes); stager.py's own merge (the older records) keeps a launch each."""
        c = self.__dict__.setdefault("batch_mods", {})
        k = id(mod)
        if k not in c:
            from . import stager2
            c[k] = bool(stager2.active(self.layout, mod))
        return c[k]

    def _tick_batch_init(self) -> None:
        """K31_RES_TICK_BATCH's state: the pinned slots the fused map writes read in place (K31_H2D_KERNEL=1; without it
        the maps are written as before), and whether the merges can be batched here (the record merge path)."""
        self.batch = bool(self.merge_ok and not self.cpu_merge and self.bufs)
        self.batch_checked = False
        self.batch_maps = None
        if h2dk.ON:
            cap, slots = 8192, 8
            pin = [torch.zeros((cap, 4), dtype=torch.int32, pin_memory=True) for _ in range(slots)]
            self.batch_maps = {"cap": cap, "pin": pin, "np": [p.numpy() for p in pin], "dev": [h2dk.view(p) for p in pin],
                               "ev": [None] * slots, "head": 0}
        _LOG(f"K31_RES_TICK_BATCH: a tick's merges in one launch {'on' if self.batch else 'off (no record merges here)'}, "
             f"its map writes in one launch {'on' if self.batch_maps is not None else 'off (needs K31_H2D_KERNEL=1)'}, "
             f"band entries through the index (K31_RES_BAND_INDEX={int(BAND_INDEX)})")

    def _tick_batch_check(self) -> None:
        """At the start of serving (both stations): merge_rows against merge_fast on two random records into scratch rows
        of a served layer's geometry, and scatter_maps against an indexed write on scratch tables; refused (a
        RuntimeError: the engine does not start) when a byte differs."""
        from . import stager2
        self.batch_checked = True
        if not self.batch and self.batch_maps is None:
            return
        dev = self.dev
        g = torch.Generator(device=dev).manual_seed(1101)
        msg = []
        if self.batch:
            mod = self.st[0].mod
            b0, pitch, six = stager2.rows(mod)
            R, RL = self.layout["record_bytes"], self.RL
            recs = [(torch.randint(0, 256, (R,), dtype=torch.uint8, device=dev, generator=g),
                     torch.randint(0, 256, (RL,), dtype=torch.uint8, device=dev, generator=g)) for _ in range(2)]
            ref = [[torch.full((p,), 0xA5, dtype=torch.uint8, device=dev) for p in pitch] for _ in range(2)]
            new = [[torch.full((p,), 0xA5, dtype=torch.uint8, device=dev) for p in pitch] for _ in range(2)]
            for (hi, lo), rows in zip(recs, ref):                    # (the same fill: bytes neither kernel writes agree)
                stager2.merge_to(hi.data_ptr(), lo.data_ptr(), [t.data_ptr() for t in rows], six, self.layout,
                                 blocks=MERGE_BLOCKS)
            stager2.merge_rows([(hi.data_ptr(), lo.data_ptr(), [t.data_ptr() for t in rows])
                                for (hi, lo), rows in zip(recs, new)], self.layout, six, blocks=MERGE_BLOCKS)
            same = all(torch.equal(a, b) for ra, rb in zip(ref, new) for a, b in zip(ra, rb)) and \
                all(bool((rows[0] != 0xA5).any()) for rows in ref)  # (and the reference wrote the codes)
            if not same:
                raise RuntimeError("K31_RES_TICK_BATCH: stager2.merge_rows wrote other bytes than stager2.merge on two "
                                   "random records: refused (K31_RES_TICK_BATCH=0 serves as before)")
            msg.append(f"merge_rows matches merge on 2 random records ({'6-bit' if six else 'int32'} scales, "
                       f"{sum(pitch) / 2**20:.1f} MiB a row)")
            del recs, ref, new
        if self.batch_maps is not None:
            L = 3
            want = [torch.randint(-1, 400, (L, 896), dtype=torch.int32, device=dev, generator=g) for _ in range(2)]
            got = [w.clone() for w in want]
            ups = []
            rng = np.random.default_rng(1101)
            for k in range(2):
                ix = rng.permutation(L * 896)[:300 + 200 * k]               # (distinct entries, as _last leaves them)
                val = rng.integers(-1, 900, size=ix.size)
                ups.append([(int(i // 896), int(i % 896), int(v)) for i, v in zip(ix, val)])
                a = torch.tensor(np.asarray(ups[-1], dtype=np.int64), device=dev)
                want[k][a[:, 0], a[:, 1]] = a[:, 2].to(torch.int32)          # (the reference: _write's indexed write)
            gs = torch.cuda.current_stream(dev)
            self._write_many(gs, ((got[0], ups[0]), (got[1], ups[1])))
            torch.cuda.current_stream(dev).synchronize()
            if not all(torch.equal(a, b) for a, b in zip(want, got)):
                raise RuntimeError("K31_RES_TICK_BATCH: stager2.scatter_maps wrote other values than the reference on "
                                   "scratch tables: refused (K31_RES_TICK_BATCH=0 serves as before)")
            msg.append(f"scatter_maps matches the reference on {sum(len(u) for u in ups)} entries in 2 tables")
            del want, got
        torch.cuda.current_stream(dev).synchronize()
        torch.cuda.empty_cache()
        _LOG("K31_RES_TICK_BATCH: start-up check passed: " + "; ".join(msg))

    def _check_merge(self, item) -> None:
        """K31_RES_TICK_CHECK: the batch's first record merged again by stager2.merge into scratch rows, compared byte for
        byte with its row on the GPU (after the batch, on the same stream; counted, not waited for)."""
        from . import stager2
        buf, mod, row = item
        b0, pitch, six = stager2.rows(mod)
        sc = getattr(self, "chk_rows", None)
        if sc is None or [t.numel() for t in sc] != list(pitch):
            sc = self.chk_rows = [torch.empty(p, dtype=torch.uint8, device=self.dev) for p in pitch]
            self.chk_bad = torch.zeros(1, dtype=torch.int64, device=self.dev)
        d_hi, d_lo = self.bufs[buf]
        rt = stager2.row_tensors(mod)
        for t, s in zip(rt, sc):                                     # (bytes the merge does not write: the row's own)
            s.copy_(stager2.row_view(t, row))
        stager2.merge_to(d_hi.data_ptr(), d_lo.data_ptr(), [t.data_ptr() for t in sc], six, self.layout,
                         blocks=MERGE_BLOCKS)
        for t, s in zip(rt, sc):
            self.chk_bad += (stager2.row_view(t, row) != s).sum()
        self.n_chk_merge = getattr(self, "n_chk_merge", 0) + 1

    def _check_maps(self, gs, pairs) -> None:
        """K31_RES_TICK_CHECK: the tick's map entries read back from the tables on the GPU against the values written."""
        bad = getattr(self, "chk_map_bad", None)
        if bad is None:
            bad = self.chk_map_bad = torch.zeros(1, dtype=torch.int64, device=self.dev)
        with torch.cuda.stream(gs):
            for table, upd in pairs:
                if table is None or not upd or not self._map_ok(table):
                    continue
                a = torch.tensor(np.asarray(upd, dtype=np.int64).reshape(-1, 3), device=self.dev)
                bad += (table[a[:, 0], a[:, 1]] != a[:, 2].to(torch.int32)).sum()
        self.n_chk_maps = getattr(self, "n_chk_maps", 0) + 1

    def _check_hash(self) -> None:
        """K31_RES_TICK_CHECK with the native plan hash: the plan's step recomputes every N-th decision's hash by the
        Python loop (owner.fnv64's fallback) on the same state and counts what differs (owner.Plan.check_py, set here
        before the decisions). A comparison after step() returns reads the next tick's count, which the hash includes:
        RESTK's a4fTq (12-19) made it there and every one of 758 differed."""
        from . import owner as _ow
        if self.plan is None or getattr(self.plan, "check_py", 0) or not _ow.native_on():
            return
        self.plan.check_py = max(1, TICK_CHECK)

    def _score_copy(self, main, slot: int) -> None:
        """K31_RES_DET: this tick's scores, stats and credit counter into ring slot `slot` for a later decision: first a
        device snapshot on `main` (the forwards' stream: in stream order after this step's commit and before the next
        step's commit and prompt scoring), then the D2H copy of the snapshot on the side stream, which may run late
        (behind write-backs and promotion DMA on the copy engines) without reading a later state."""
        if self.ring_ev[slot] is not None:
            self.ring_ev[slot].synchronize()                         # the copy RING ticks ago read this snapshot
        snap = self.snap[slot]
        with torch.cuda.stream(main):
            snap[0].copy_(self.score)
            snap[1].copy_(self.stats)
            snap[2].copy_(self.acc)
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            self.ring[slot][0].copy_(snap[0], non_blocking=True)
            self.ring[slot][1].copy_(snap[1], non_blocking=True)
            self.ring[slot][2].copy_(snap[2], non_blocking=True)
            ev2 = torch.cuda.Event()
            ev2.record(self.side)
        self.ring_ev[slot] = ev2

    def _det_land_bank(self, j: int, slot: int, bupd: list) -> None:
        e, fut = self.bank_flight.pop((j, slot))
        try:
            nb = fut.result()                                        # waits if the read is late
        except Exception as ex:                                      # noqa: BLE001
            self._read_error("bank refill", j, e, ex)
            self.bank_busy[j, slot] = False
            self.bank_coming[j, e] = False
            return
        bupd.append((j, e, slot))
        self.bank_slot[j, e] = slot
        self.bank_owner[j, slot] = e
        self.bank_gen[j, slot] += 1
        self.bank_busy[j, slot] = False
        self.bank_coming[j, e] = False
        self.n_bank += 1
        self.n_bytes += nb

    def _det_land_promo(self, j, row, gs, merged, upd, bupd, band_upd, wb_issue) -> None:
        key = (j, row)
        e, fut, buf, bslot, v_out = self.flight[key]
        if bslot >= 0:
            self.bank_ref[j, bslot] -= 1
        try:
            res, nb = fut.result()                                   # waits if the read is late
        except Exception as ex:                                      # noqa: BLE001
            self._read_error("promotion", j, e, ex)
            self.coming_m[j, e] = False
            del self.flight[key]
            self.free.append(buf)
            if v_out >= 0 and not self.resident[j, v_out] and not self.coming_m[j, v_out]:
                self.row_of[j][v_out] = row                          # the victim never left its row (unless it is
                self.res[j][row] = v_out                             # being promoted again meanwhile: then this row
                self.resident[j, v_out] = True                       # holds nobody until a swap picks it again)
                if self.cpu_merge:                                   # (K31_MERGE_CPU: it left the map, its bytes stayed)
                    upd.append((j, v_out, row))
            return
        if v_out >= 0 and self.row_of[j][v_out] >= 0:
            v_out = -1                                               # the victim was promoted again into another row
        if v_out >= 0:                                               # before this landing (soft landings): it leaves
            upd.append((j, v_out, -1))                               # nothing here; else it leaves its row now
        st = self.st[j]
        band_swap = False
        if HAND_FEED and self.band_cmd is not None and self.band_slot[j, e] >= 0:
            s_b = int(self.band_slot[j, e])
            self.band_free[j].append(s_b)
            self.band_slot[j, e] = -1
            self.banded[j, e] = False
            band_upd.append((j, e, -1))
            self._out_of_band(j, e, bupd)
            self.n_handfree += 1
        elif self.band_cmd is not None and v_out >= 0 and self.band_slot[j, e] >= 0 and not self.banded[j, v_out] and \
                not self.band_coming[j, v_out]:                  # (one entry an expert at a time: det_apply's key)
            if self._band_busy() < BAND_SWAP_FLIGHT:
                s_b = int(self.band_slot[j, e])
                self.band_wait.append([None, j, int(v_out), s_b])
                self.band_coming[j, v_out] = True
                self.det_apply[(2, j, int(v_out))] = self.det_step - 1 + DET[1]
                self.band_slot[j, e] = -1
                self.banded[j, e] = False
                band_upd.append((j, e, -1))
                self._out_of_band(j, e, bupd)
                band_swap = True
                self.n_bswap += 1
            else:
                self.n_bswap_skip += 1
        wslot = -1
        if not band_swap and self.swap_wb and v_out >= 0 and self.merge_ok and self.wb_free and \
                self.bank_slot[j, v_out] < 0 and not self.banded[j, v_out]:
            if bslot >= 0 and self.bank_ref[j, bslot] == 0:
                wslot = bslot
            else:
                wslot = self._wb_slot(j, v_out)
                if wslot >= 0:
                    old = int(self.bank_owner[j, wslot])
                    if old >= 0:
                        self.bank_slot[j, old] = -1
                        bupd.append((j, old, -1))
                    self.bank_owner[j, wslot] = -1
                    self.n_wb_evict += 1
        if wslot >= 0:
            from .stager import extract_hi2
            wb = self.wb_free.pop()
            with torch.cuda.stream(gs):
                extract_hi2(st.mod, row, self.layout, self.wb_bufs[wb], blocks=EXTRACT_BLOCKS)   # before the merge
            if wslot == bslot:
                self.bank_slot[j, e] = -1
                self.bank_owner[j, bslot] = -1
                bupd.append((j, e, -1))
            self.bank_busy[j, wslot] = True
            wb_issue.append((j, v_out, wslot, wb, st))
        if self.cpu_merge:                                           # (the row is written already)
            gs.wait_event(res)
            merged.append(buf)
        elif self.merge_ok and getattr(self, "_mq", None) is not None and self._batchable(st.mod):
            self._mq.append((buf, st.mod, row))                      # K31_RES_TICK_BATCH: merged after the loop, in one
            merged.append(buf)                                       # launch (_merge_flush); no wait: done has completed
        elif self.merge_ok:
            from .stager import merge
            gs.wait_event(res)
            d_hi, d_lo = self.bufs[buf]
            with torch.cuda.stream(gs):
                merge(d_hi.data_ptr(), d_lo.data_ptr(), st.mod, row, self.layout, blocks=MERGE_BLOCKS)
            merged.append(buf)
        else:
            with torch.cuda.stream(gs):
                self.write_expert(st.mod, row, res, self.dev)
        upd.append((j, e, row))
        self.row_of[j][e] = row
        self.res[j][row] = e
        self.resident[j, e] = True
        self.coming_m[j, e] = False
        del self.flight[key]
        self.n_done += 1
        self.n_bytes += nb

    def _det_land_band(self, j: int, e: int, bupd: list, band_upd: list) -> None:
        """The band entry of expert e in layer j: posted (its unmap event waited for) and acknowledged (waited for),
        then applied as _tick applies an acknowledgement. (K31_RES_BAND_INDEX=1: _det_land_band_index; off, this is
        1.9's own code, unchanged.)"""
        if BAND_INDEX:
            self._det_land_band_index(j, e, bupd, band_upd)
            return
        t0 = time.time()
        seq = None
        while seq is None:
            for w in self.band_wait:
                if int(w[1]) == j and int(w[2]) == e and w[0] is not None:
                    w[0].synchronize()
            if self.band_wait or self.ring_copy:
                self._band_post_ready()
            for sq, v in self.band_pending.items():
                if v[0] == j and v[1] == e:
                    seq = sq
                    break
            if seq is None:
                if not any(int(w[1]) == j and int(w[2]) == e for w in self.band_wait) and \
                        not any(int(c[1][1]) == j and int(c[1][2]) == e for c in self.ring_copy):
                    return                                           # never posted (dropped): nothing to apply
                if time.time() - t0 > 30:
                    _LOG(f"K31_RES_DET: band entry layer {self.st[j].idx} expert {e} not posted in 30 s: dropped")
                    return
                time.sleep(20e-6)
        while seq not in self.det_acks:
            for sq, status in self.band_cmd.poll():
                self.det_acks[sq] = status
            if seq in self.det_acks:
                break
            if time.time() - t0 > 30:
                _LOG(f"K31_RES_DET: band entry layer {self.st[j].idx} expert {e} not acknowledged in 30 s")
                return
            time.sleep(20e-6)
        status = self.det_acks.pop(seq)
        self._band_ack(*self.band_pending.pop(seq), status, bupd, band_upd)

    def _det_land_band_index(self, j: int, e: int, bupd: list, band_upd: list) -> None:
        """K31_RES_BAND_INDEX=1: an entry K31_RES_DET_SOFT lands is posted and acknowledged already: its seq comes
        from band_key, with no search of the waiting and posted entries and no posting pass (_tick_det posts once
        after its landings); anything else takes _det_land_band's search and waits (_det_band_seq)."""
        seq = self.__dict__.get("band_key", {}).get((int(j), int(e)))
        v = self.band_pending.get(seq) if seq is not None else None
        if v is None or int(v[0]) != int(j) or int(v[1]) != int(e) or seq not in self.det_acks:
            seq = self._det_band_seq(j, e)
            if seq is None:
                return                                               # never posted (dropped), or given up on
        status = self.det_acks.pop(seq)
        self._band_key_drop(seq)
        self._band_ack(*self.band_pending.pop(seq), status, bupd, band_upd)

    def _band_key_drop(self, seq) -> None:
        """K31_RES_BAND_INDEX: the entry seq leaves the index, if it is the one indexed for its expert."""
        v = self.band_pending.get(seq)
        bk = self.__dict__.get("band_key")
        if v is not None and bk is not None and bk.get((int(v[0]), int(v[1]))) == seq:
            del bk[(int(v[0]), int(v[1]))]

    def _det_band_seq(self, j: int, e: int):
        """_det_land_band's search: the entry's seq once it is posted (its unmap event waited for, the waiting entries
        posted) and acknowledged (waited for); None when it was never posted (dropped) or not in 30 s."""
        t0 = time.time()
        seq = None
        while seq is None:
            for w in self.band_wait:
                if int(w[1]) == j and int(w[2]) == e and w[0] is not None:
                    w[0].synchronize()
            if self.band_wait or self.ring_copy:
                self._band_post_ready()
            for sq, v in self.band_pending.items():
                if v[0] == j and v[1] == e:
                    seq = sq
                    break
            if seq is None:
                if not any(int(w[1]) == j and int(w[2]) == e for w in self.band_wait) and \
                        not any(int(c[1][1]) == j and int(c[1][2]) == e for c in self.ring_copy):
                    return None                                      # never posted (dropped): nothing to apply
                if time.time() - t0 > 30:
                    _LOG(f"K31_RES_DET: band entry layer {self.st[j].idx} expert {e} not posted in 30 s: dropped")
                    return None
                time.sleep(20e-6)
        while seq not in self.det_acks:
            for sq, status in self.band_cmd.poll():
                self.det_acks[sq] = status
            if seq in self.det_acks:
                break
            if time.time() - t0 > 30:
                _LOG(f"K31_RES_DET: band entry layer {self.st[j].idx} expert {e} not acknowledged in 30 s")
                return None
            time.sleep(20e-6)
        return seq

    def _det_land_wb(self, j: int, slot: int, bupd: list) -> None:
        for i, (jj, v, sl, ev_w, wb) in enumerate(self.wb_flight):
            if jj == j and sl == slot:
                ev_w.synchronize()
                del self.wb_flight[i]
                self.bank_busy[j, slot] = False
                if self.k2 and self._wb_unfit(j, slot):
                    self.bank_owner[j, slot] = -1
                elif self.resident[j, v] or self.bank_slot[j, v] >= 0:
                    self.bank_owner[j, slot] = -1
                else:
                    self.bank_slot[j, v] = slot
                    self.bank_owner[j, slot] = v
                    self.bank_gen[j, slot] += 1
                    bupd.append((j, v, slot))
                    self.n_wb += 1
                self.wb_free.append(wb)
                return

    def join_eager(self) -> None:
        """K31_RES_STREAM, paths without a graph replay since the tick (eager prefill chunks): the first MoE layer's
        call waits for the last tick's GPU work. Not while capturing (the event is outside the capture)."""
        ev = self.tick_ev
        if ev is not None and not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream().wait_event(ev)
            self.tick_ev = None

    def rewarm(self) -> int:
        """Re-warm: before a request's first decode step, fill each layer's ring with the
        strongest-scored experts that have a bank record and no row (the prompt's routing is in the scores), each
        replacing the weakest ring member it outscores (stale rows first). One fetch round of the ring stager per
        layer on the current stream (~46 ms for 92 x 16 records at the link's ~300 GB/s)."""
        n = 0
        for j, st in enumerate(self.st):
            if not st.ring_ok:
                continue
            R = st.ring_owner.numel()
            sc, rm, bm, own = self.score[j], self.row_map[j], self.bank_map[j], st.ring_owner
            cand = torch.where((rm < 0) & (bm >= 0), sc, torch.full_like(sc, -1.0))
            cv, ce = cand.topk(R)                                    # strongest candidates first
            o = own.long().clamp_min(0)
            ar = torch.arange(R, device=own.device)
            live = (own >= 0) & (rm[o] == st.ring_base + ar)
            sc_o = sc[o]
            kv, kr = torch.where(live, sc_o, torch.full_like(sc_o, -1.0)).sort()   # weakest rows first
            do = (cv > kv) & (cv > 0)
            rows, exps = kr[do], ce[do]
            k = int(do.sum())
            if k == 0:
                continue
            oldo, oldlive = own[rows].long(), live[rows]
            rm[oldo[oldlive]] = -1
            rm[exps] = (st.ring_base + rows).to(rm.dtype)
            own[rows] = exps.to(own.dtype)
            src = torch.full((16,), -1, dtype=torch.int32, device=own.device)
            ring = torch.full((16,), -1, dtype=torch.int32, device=own.device)
            src[:k] = bm[exps].to(torch.int32)
            ring[:k] = rows.to(torch.int32)
            st.ring_stager(st.bank_ptr, src, ring, False)
            n += k
        self.n_rewarm = getattr(self, "n_rewarm", 0) + 1
        return n

    def _wb_unfit(self, j: int, slot: int) -> bool:
        """hi2-k2: True if the record just written back into bank slot `slot` has a status word set (a tile with more
        exceptions than it holds: recfmt.py; none of the checkpoint's experts is such a row). The slot then stays empty."""
        if not hasattr(self, "_wb_np"):
            from . import recfmt
            g = recfmt.geom(self.layout)
            self._wb_np = ([st.bank_cpu.numpy() for st in self.st], g["status"], g["status"] + 4 * g["status_words"])
        banks, a, b = self._wb_np
        if not banks[j][slot, a:b].any():
            return False
        self.n_wb_bad += 1
        if self.n_wb_bad <= 3:
            _LOG(f"residency: layer {self.st[j].idx}: an evicted row does not fit a hi2-k2 record; no record written back")
        return True

    def _wb_slot(self, j: int, v: int) -> int:
        """A bank slot for an evicted expert's record when its promoted replacement freed none: an empty slot, else the
        weakest-scored owner's slot (by the last landed scores) if v outscores it; never a slot being refilled, written
        back or read by a promotion. -1 if none."""
        own = self.bank_owner[j]
        ok = ~self.bank_busy[j] & (self.bank_ref[j] == 0)
        if not ok.any() or self.last_scores is None:
            return -1
        sc = self.last_scores[j]
        val = np.where(own >= 0, sc[np.maximum(own, 0)], -np.inf)
        val = np.where(ok, val, np.inf)
        k = int(val.argmin())
        if val[k] == np.inf:                     # every slot is busy or referenced
            return -1
        return k if val[k] < sc[v] else -1       # an empty slot (-inf) always, else only a weaker owner

    def _wb_start(self, ev_u, items: list) -> None:
        """A tick's write-backs, (layer j, evicted expert, bank slot, staging buffer, layer state): their records' copies from
        the staging buffers into the slots by DMA, after ev_u (recorded after the slots' unmaps). K31_WB_LATE: held
        until wb_release."""
        if WB_LATE:
            self.wb_held.append((ev_u, items))
            return
        self._wb_copy(ev_u, items)

    def _wb_copy(self, ev_u, items: list) -> None:
        self.wb_stream.wait_event(ev_u)
        for j, v_out, wslot, wb, st in items:
            with torch.cuda.stream(self.wb_stream):
                st.bank_cpu[wslot].copy_(self.wb_bufs[wb], non_blocking=True)
                ev_w = torch.cuda.Event()
                ev_w.record(self.wb_stream)
            self.wb_flight.append((j, v_out, wslot, ev_w, wb))

    def wb_release(self) -> None:
        """K31_WB_LATE: the held write-backs' copies start, after the work queued on the current stream so far (called with
        the step's sampling launched, and at a tick's start for a step that sampled nothing)."""
        if not self.wb_held:
            return
        held, self.wb_held = self.wb_held, []
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.dev))
        self.wb_stream.wait_event(ev)
        for ev_u, items in held:
            self._wb_copy(ev_u, items)

    def commit(self, qsl, num_sampled, nreq: int) -> None:
        """After a step's sampling (hook wraps the runner's sample): fold the accepted rows into the scores."""
        if self.accepted and nreq > 0:
            from .unitk import commit
            from .hook import LAM
            commit(self.score, self.pend_ids, self.pend_w2, self.pend_t, qsl, num_sampled, nreq, LAM, self.acc)
        if self.wb_held:                                             # (K31_WB_LATE)
            self.wb_release()

    def _swaps_all(self, scores, upd, jobs) -> None:
        """At most one swap per layer with credit: the strongest-scored expert of the layer's ideal top-S that is
        neither resident nor coming, against its weakest-scored resident expert, if it scores more (numpy over all
        layers at once; a row being filled holds no resident expert, so it is never a victim)."""
        room = min(self._caps()[0] - len(self.flight), len(self.free)) - len(jobs)
        cl = np.nonzero(self.credit >= 1)[0]
        if room <= 0 or cl.size == 0:
            return
        S = scores[cl]
        if PROMOTE_BAND_MARGIN != 1.0 and self.band_slot is not None:
            # band members count at score / margin in the ideal set and against the weakest resident: one under the
            # margin yields its place to the next outsider (residents never have a band slot)
            S = np.where(self.band_slot[cl] >= 0, S / PROMOTE_BAND_MARGIN, S)
        held = self.resident[cl] | self.coming_m[cl]
        if self.skip is not None:                   # K31_DUO_OWN: the peer's universe never comes in
            held = held | self.skip[cl]
        # the best expert neither resident nor coming: when it outscores the weakest resident it is inside the layer's
        # own top-H_l (only held experts can score above it), so no ideal-set sort is needed for any H_l
        cs = np.where(held, -np.inf, S)
        e_in = cs.argmax(1)
        best = cs[np.arange(cl.size), e_in]
        mem = np.where(self.resident[cl], S, np.inf)
        vi = mem.argmin(1)
        worst = mem[np.arange(cl.size), vi]
        bar = worst
        do = np.nonzero((best > bar) & np.isfinite(best))[0]
        for k in do[np.argsort(-(self.cw[cl[do]] * (best[do] - bar[do])))][:room]:   # largest weighted gains first
            j, e, v = int(cl[k]), int(e_in[k]), int(vi[k])
            row = int(self.row_of[j][v])
            self.row_of[j][v] = -1
            self.resident[j, v] = False
            self.res[j].pop(row, None)
            self.coming_m[j, e] = True
            upd.append((j, v, -1))
            jobs.append((j, e, row, v))
            self.credit[j] -= 1
        self.credit[cl] = np.minimum(self.credit[cl], np.where(np.isin(np.arange(cl.size), do), self.credit[cl], 1.0))

    def _band_busy(self) -> int:
        """Band entries posted and not acknowledged, waiting for their slot, or being copied into the ring.
        K31_RES_DET: the entries decided and not yet applied."""
        if DET is not None:
            return sum(1 for k in self.det_apply if k[0] == 2)
        return self.band_cmd.in_flight() + len(self.band_wait) + len(self.ring_copy)

    def _band_post_ready(self) -> None:
        """Post the waiting band entries whose slot no queued step can read any more; with the ring (K31_BAND_RING) an
        entrant holding a bank record is copied into a ring row by a worker first and posted when the copy is done."""
        keep = []
        for w in self.band_wait:
            if w[0] is not None and w[0].query():
                j, e = w[1], w[2]
                b = int(self.bank_slot[j, e]) if self.rec_ring is not None else -1
                if b >= 0 and self.ring_free and not self.bank_busy[j, b]:
                    r = self.ring_free.pop()
                    self.bank_ref[j, b] += 1                 # no refill or write-back into the slot while it is copied
                    self.ring_copy.append([self.pool.submit(self._ring_copy, j, b, r), w, r, b])
                else:
                    self._band_post(w, -1)
            else:
                keep.append(w)
        self.band_wait = keep
        if self.ring_copy:
            keep = []
            for c in self.ring_copy:
                fut, w, r, b = c
                if not fut.done():
                    keep.append(c)
                    continue
                self.bank_ref[w[1], b] -= 1
                try:
                    fut.result()
                    self._band_post(w, r)
                except Exception as ex:                      # noqa: BLE001  (from the drive instead)
                    self.n_ring_err += 1
                    if self.n_ring_err <= 3:
                        print(f"K31 record ring: copy of layer {self.st[w[1]].idx} expert {w[2]} failed: {ex}",
                              flush=True)
                    self.ring_free.append(r)
                    self._band_post(w, -1)
            self.ring_copy = keep

    def _band_post(self, w, r: int) -> None:
        seq = self.band_cmd.post(self.st[w[1]].idx, w[2], w[3], rec=r + 1 if r >= 0 else 0)
        self.band_pending[seq] = (w[1], w[2], w[3], w[4] if len(w) > 4 else -1, r)
        if BAND_INDEX:
            self.__dict__.setdefault("band_key", {})[(int(w[1]), int(w[2]))] = seq   # (setdefault: objects tests build)
        if r >= 0:
            self.n_ring += 1
        elif self.rec_ring is not None:
            self.n_ring_drive += 1

    def _band_ack(self, j: int, v: int, s_b: int, victim: int, r: int, status: int, bupd: list, band_upd: list) -> None:
        """The sidecar's acknowledgement of a band entry: expert v of layer j into slot s_b, posted against `victim` (a
        member it replaces: a feed), -1 (a promoted member's slot: a band swap) or -2 (a free slot: a hand-feed); r: its
        record ring row or -1. Status 1: v joins the band map. 2 (its record does not fit the band's scale code) or 3 (the
        entry failed, a read error say): v stays out of the map, as the slot does (its victim left the map before the
        post, and the sidecar may have written part of it), and the slot goes to the layer's free list, which the next
        feed fills first (K31_HAND_FEED's pass, which runs for these slots without it too). Until 12-14 a feed's or a
        swap's slot was lost here: in window D3W's B48 arm read errors took ~8,800 of each station's 10,204 band slots
        and the band served 2.6% of the picks instead of 17%. An expert has at most one entry out at a time (band_coming:
        set by the feeds and, since 12-14, by the band swaps, which K31_HAND_FEED=0 uses): a second one would take a
        second slot of which one is lost at the acks, and K31_RES_DET keys its landing by (layer, expert)."""
        if r >= 0:
            self.ring_free.append(r)
        self.band_coming[j, v] = False
        if status == 1:
            self.band_slot[j, v] = s_b
            self.banded[j, v] = True
            band_upd.append((j, v, s_b))
            self.n_bswap_ok += 1
            if BANK_OWN:                                 # its record stays, out of the device's map
                bupd.append((j, v, -1))
            if victim == -2:                             # hand-feed: the entrant's bank record is free for refills
                self.n_handfeed_ok += 1
                b = -1 if BANK_OWN else int(self.bank_slot[j, v])
                if b >= 0 and not self.bank_busy[j, b] and self.bank_ref[j, b] == 0:
                    self.bank_slot[j, v] = -1
                    self.bank_owner[j, b] = -1
                    bupd.append((j, v, -1))
            if victim >= 0:
                self.n_feed_ok += 1                      # (K31_BANK_OWN: the victim has a record of its own)
                b = -1 if BANK_OWN else int(self.bank_slot[j, v])   # the entrant's bank record is redundant now: the victim's
                if b >= 0 and not self.bank_busy[j, b] and self.bank_ref[j, b] == 0 and \
                        not self.resident[j, victim] and not self.banded[j, victim] and \
                        self.bank_slot[j, victim] < 0 and not self.bank_coming[j, victim]:
                    self.feed_bjobs.append((j, victim, b))
            return
        self.band_free[j].append(s_b)
        self.n_band_back += 1
        if status == 2:
            self.n_band_unfit += 1
        else:
            self.n_band_err += 1
        if victim >= 0:
            self.n_feed_fail += 1

    def _ring_copy(self, j: int, b: int, r: int) -> None:
        np.copyto(self.rec_ring[r], self.st[j].bank_cpu[b].numpy())

    def _out_of_band(self, j: int, e: int, bupd: list) -> None:
        """K31_BANK_OWN: expert e left the band: the device's bank map names its record again."""
        if BANK_OWN and self.bank_slot[j, e] >= 0:
            bupd.append((j, e, int(self.bank_slot[j, e])))

    def _band_feed(self, scores, band_upd, bupd=None) -> None:
        """At most one band entry per layer with feed credit: the strongest-scored expert with a bank record, no native
        row, no band slot and no entry in flight, against the weakest-scored band member, if it scores BAND_FEED_MARGIN
        times more. The victim is unmapped now; the entry waits in band_wait for this tick's map-write event."""
        room = BAND_SWAP_FLIGHT - self._band_busy()
        if room > 0 and (HAND_FEED or any(self.band_free)):   # free slots first: the layer's best bank candidate, no
            # victim (without K31_HAND_FEED the free slots are those of entries not entered: _band_ack)
            fl = np.array([j for j in range(len(self.band_free)) if self.band_free[j] and self.band_ok[j]], dtype=np.int64)
            if fl.size:
                S = scores[fl]
                ok = (self.bank_slot[fl] >= 0) & ~self.resident[fl] & ~self.coming_m[fl] & ~self.banded[fl] & \
                    ~self.band_coming[fl]
                if self.skip is not None:
                    ok &= ~self.skip[fl]
                cs = np.where(ok, S, -np.inf)
                ci = cs.argmax(1)
                cbest = cs[np.arange(fl.size), ci]
                for k in np.argsort(-(self.cw[fl] * np.where(np.isfinite(cbest), cbest, -1e30)))[:room]:
                    if not np.isfinite(cbest[k]):
                        continue
                    j, e = int(fl[k]), int(ci[k])
                    slot = self.band_free[j].pop()
                    self.band_coming[j, e] = True
                    self.band_wait.append([None, j, e, slot, -2])
                    self.n_handfeed += 1
                    room -= 1
        cl = np.nonzero((self.fcredit >= 1) & self.band_ok)[0]
        if room <= 0 or cl.size == 0:
            return
        ar = np.arange(cl.size)
        S = scores[cl]
        ok = (self.bank_slot[cl] >= 0) & ~self.resident[cl] & ~self.coming_m[cl] & ~self.banded[cl] & \
            ~self.band_coming[cl]
        if self.skip is not None:
            ok &= ~self.skip[cl]
        cs = np.where(ok, S, -np.inf)
        ci = cs.argmax(1)
        cbest = cs[ar, ci]
        mem = np.where(self.banded[cl] & (self.band_slot[cl] >= 0), S, np.inf)
        vi = mem.argmin(1)
        vworst = mem[ar, vi]
        do = np.nonzero(np.isfinite(cbest) & np.isfinite(vworst) & (cbest > 0) &
                        (cbest > BAND_FEED_MARGIN * np.maximum(vworst, 0.0)))[0]
        for k in do[np.argsort(-(self.cw[cl[do]] * (cbest[do] - vworst[do])))][:room]:
            j, e, v = int(cl[k]), int(ci[k]), int(vi[k])
            slot = int(self.band_slot[j, v])
            self.band_slot[j, v] = -1
            self.banded[j, v] = False
            band_upd.append((j, v, -1))
            if BANK_OWN:
                self._out_of_band(j, v, bupd)
            self.band_coming[j, e] = True
            self.band_wait.append([None, j, e, slot, v])
            self.fcredit[j] -= 1
            self.n_feed += 1
        self.fcredit[cl] = np.minimum(self.fcredit[cl], np.where(np.isin(ar, do), self.fcredit[cl], 1.0))

    def set_wing(self, masks: dict) -> None:
        """K31_DUO_WING: masks {layer: bool [896], B's experts}. Wing calls plan with a copy of the bank map that has
        no entry for B's experts (B computes them); this pools that copy, and every bank-map write writes it too."""
        self.wing_mask = np.zeros((len(self.st), 896), dtype=bool)
        for j, st in enumerate(self.st):
            if masks.get(st.idx) is not None:
                self.wing_mask[j] = masks[st.idx]
        if os.environ.get("K31_DUO_OWN", "0") == "1":
            self.skip = self.wing_mask.copy()
            self.own_drain = os.environ.get("K31_DUO_OWN_DRAIN", "0") == "1"
        if not isinstance(getattr(self, "bank_map", None), torch.Tensor):   # no pooled bank map: the layers' own
            return                                                           # copies stay as made (no refills)
        wm = torch.from_numpy(self.wing_mask).to(self.bank_map.device)
        self.bank_map_wing = torch.where(wm, torch.full_like(self.bank_map, -1), self.bank_map).contiguous()
        for j, st in enumerate(self.st):
            if masks.get(st.idx) is not None:
                st.bank_map_wing = self.bank_map_wing[j]

    def _write(self, table, upd, main):
        """One indexed write of (layer, expert, value) triples into a pooled device table, from a pinned ring."""
        k = self.upd_head % len(self.upd_pin)
        pin, ev_used = self.upd_pin[k], self.upd_ev[k]
        if ev_used is not None and not ev_used.query():
            ev_used.synchronize()
        n = min(len(upd), pin.shape[0])
        pin.numpy()[:n] = np.asarray(upd[:n], dtype=np.int64)
        u = pin[:n].to(self.dev, non_blocking=True) if self.upd_view is None else self.upd_view[k][:n]
        table[u[:, 0], u[:, 1]] = u[:, 2].to(torch.int32)
        ev = torch.cuda.Event()
        ev.record(main)
        self.upd_ev[k] = ev
        self.upd_head += 1
        if n < len(upd):                                             # (more than a buffer holds: in pieces)
            self._write(table, upd[n:], main)

    def _bank_swaps(self, scores, bupd, bjobs) -> None:
        """At most one refill per layer with bank credit: the strongest-scored expert that is neither resident nor
        in the bank (nor coming) against the weakest bank slot that is free to change (no promotion reading it, not
        being refilled; slots holding resident experts count as weakest), if it scores more."""
        room = self._caps()[1] - len(self.bank_flight) - len(bjobs)
        cl = np.nonzero(self.bcredit >= 1)[0]
        if room <= 0 or cl.size == 0:
            return
        ar = np.arange(cl.size)
        S = scores[cl]
        ok = ~self.resident[cl] & (self.bank_slot[cl] < 0) & ~self.bank_coming[cl] & ~self.coming_m[cl] & \
            ~self.banded[cl]
        if self.skip is not None:
            ok &= ~self.skip[cl]
        cs = np.where(ok, S, -np.inf)
        ci = cs.argmax(1)
        cbest = cs[ar, ci]
        own = self.bank_owner[cl]
        hs = np.take_along_axis(S, np.maximum(own, 0), 1)
        res_hold = np.take_along_axis(self.resident[cl], np.maximum(own, 0), 1)
        if self.own_drain:                          # K31_DUO_OWN_DRAIN: the peer's records count as weakest too
            res_hold = res_hold | np.take_along_axis(self.skip[cl], np.maximum(own, 0), 1)
        hs = np.where((own < 0) | res_hold, -np.inf, hs)
        hs = np.where(self.bank_busy[cl] | (self.bank_ref[cl] > 0), np.inf, hs)
        vi = hs.argmin(1)
        vworst = hs[ar, vi]
        do = np.nonzero((cbest > vworst) & np.isfinite(cbest))[0]
        gain = cbest[do] - np.where(np.isfinite(vworst[do]), vworst[do], -1e30)
        for k in do[np.argsort(-(self.cw[cl[do]] * gain))][:room]:            # largest weighted gains first
            j, e, slot = int(cl[k]), int(ci[k]), int(vi[k])
            old = int(self.bank_owner[j, slot])
            if old >= 0:
                bupd.append((j, old, -1))
                self.bank_slot[j, old] = -1
            self.bank_owner[j, slot] = -1
            self.bank_busy[j, slot] = True
            self.bank_coming[j, e] = True
            bjobs.append((j, e, slot))
            self.bcredit[j] -= 1
        self.bcredit[cl] = np.minimum(self.bcredit[cl], np.where(np.isin(ar, do), self.bcredit[cl], 1.0))

    def _log_landings(self, nt: int, nsub: int, pl) -> str:
        """The residency line's landing counts since the last line: promotions landed per forward tick (det_log keeps
        the ticks that landed or decided something; the prompt sub-ticks' landings are counted on their own), how many
        were put off a tick because their read was not done or by K31_LAND_MAX, and when the station is more than
        K31_RES_PLAN_FLIGHT swaps behind the plan, what holds them. nt: forward ticks since the last line; nsub: prompt
        sub-ticks since the last line; pl: the plan."""
        S0, dl = getattr(self, "det_log_S", -1), getattr(self, "det_log", [])
        per, perd = [], []
        for x in reversed(dl):                                       # (the new entries only: this runs in a tick)
            if x[0] <= S0:
                break
            per.append(x[1])
            if len(x) > 5 and x[5]:                                  # (a decode decision tick's: K31_LAND_DEC)
                perd.append(x[1])
        if dl:
            self.det_log_S = dl[-1][0]
        cap = LAND_MAX if LAND_MAX > 0 else 16
        hit = sum(1 for v in per if v > 0)
        msg = (f", promotions landed a tick: none in {max(nt - hit, 0)} ticks, 1-{cap - 1} in "
               f"{sum(1 for v in per if 0 < v < cap)}, {cap} in {sum(1 for v in per if v == cap)}, more in "
               f"{sum(1 for v in per if v > cap)} (most {max(per, default=0)})")
        nd, nd0 = getattr(self, "n_defer", [0, 0]), getattr(self, "n_defer_log", [0, 0])
        if LAND_DEC or LAND_DEC_BAND:                                # (K31_LAND_DEC: the caps by tick phase)
            c0, b0 = self._land_caps(True)
            c1, _b1 = self._land_caps(False)
            nb = getattr(self, "n_defer_band", 0)
            msg += (f", put off a tick: {nd[0] - nd0[0]} not read yet, {nd[1] - nd0[1]} by the caps (K31_LAND_MAX="
                    f"{LAND_MAX}, K31_LAND_DEC={LAND_DEC}: {c0} a decision tick, {c1} the others), "
                    f"{nb - getattr(self, 'n_defer_band_log', 0)} band entries by K31_LAND_DEC_BAND={b0}; decode "
                    f"decision ticks landed {sum(perd) / max(len(perd), 1):.1f} promotions a tick")
            self.n_defer_band_log = nb
        else:
            msg += f", put off a tick: {nd[0] - nd0[0]} not read yet, {nd[1] - nd0[1]} by K31_LAND_MAX={LAND_MAX}"
        self.n_defer_log = list(nd)
        wait = getattr(self, "plan_wait", [])
        if len(wait) > PLAN_FLIGHT:
            # what holds them: during prompts the backlog is the prompt budget's (K31_RES_PROMPT_FLIGHT a piece), and
            # the drive is to blame only when its readers are busy (window PB3's 108K prompt: 5% busy, every landing
            # buffer in use)
            busy = getattr(getattr(self, "watch", None), "busy", None)
            if busy is not None and busy >= 0.7:
                why = f"this station's drive cannot keep up (readers {100 * busy:.0f}% busy)"
            elif len(self.flight) >= MAX_FLIGHT:
                why = (f"all K31_PROMOTE_FLIGHT={MAX_FLIGHT} landing buffers are in use"
                       + (f" (readers {100 * busy:.0f}% busy: not the drive)" if busy is not None else ""))
            else:
                why = ("they wait for rows whose own promotions are still landing"
                       + (f" (readers {100 * busy:.0f}% busy)" if busy is not None else ""))
            if nsub > 0:
                budget = f"prompt decisions of up to K31_RES_PROMPT_FLIGHT={PROMPT_PLAN[1]} swaps a piece"
            else:
                budget = f"K31_RES_PLAN_FLIGHT={PLAN_FLIGHT} at K31_RES_DET={DET[0]},{DET[1]}"
            msg += (f", WARNING: {len(wait)} swaps behind the plan (the oldest was to land "
                    f"{pl.t - wait[0][3]} ticks ago; {budget}): {why}")
        return msg

    def _log(self):
        dt = time.time() - self.t_log
        nt = self.n_tick - self.n_tick_log
        from .hook import _STEPS
        steps = _STEPS[0] - getattr(self, "steps_log", 0)
        self.steps_log = _STEPS[0]
        msg = f"residency: {self.n_done - self.n_done_log} promotions in {dt:.0f} s ({len(self.flight)} in flight), " \
              f"{self.n_bank - getattr(self, 'n_bank_log', 0)} bank refills ({len(self.bank_flight)} in flight), " \
              f"NVMe {(self.n_bytes - self.bytes_log) / dt / 1e9:.2f} GB/s, {nt} ticks of " \
              f"{1e6 * (self.tick_s - self.tick_s_log) / max(nt, 1):.0f} us on the host, {steps} execute_model calls"
        sw = self.watch.line(storeio.window(), dt)
        if sw:
            msg += f", {sw}"
        if self.n_feed_drop:
            msg += f", {self.n_feed_drop} feed refills skipped (in-flight cap)"
        if self.skip is not None:                         # K31_DUO_OWN's gate: none of the peer's universe held here
            held = int((self.resident & self.skip).sum()) + int((self.banded & self.skip).sum()) + \
                int((self.coming_m & self.skip).sum())
            msg += f", peer-universe experts in this station's rows / band / coming: {held} (K31_DUO_OWN)"
            if self.own_drain:
                msg += f", in its bank: {int(((self.bank_slot >= 0) & self.skip).sum())} (K31_DUO_OWN_DRAIN)"
        if self.plan is not None:
            from . import owner as _ow
            pl = self.plan
            dec_s = ", ".join(f"{n} for {_ow.rank_name(u)}" for u, n in enumerate(pl.n_decided))
            msg += (f", plan tick {pl.t}: decided {dec_s}; this station's "
                    f"late landings {self.n_late[0]} promotions ({self.ticks_late[0]} ticks), {self.n_late[1]} refills "
                    f"({self.ticks_late[1]} ticks), {self.n_late[2]} band entries ({self.ticks_late[2]} ticks), "
                    f"{len(self.plan_wait)} waiting for a victim's row or a buffer "
                    f"({self.n_plan_wait} waits), {self.n_plan_net} undone before their read, {self.n_plan_drop} dropped; "
                    f"hash {pl.last_hash:016x}")
            if getattr(pl, "price", None) is not None:              # K31_RES_PROMPT_PRICE: decisions since the start
                msg += (f", prompt decisions {pl.n_prompt}: {pl.n_price} by price, {pl.n_last} a prompt's last by rounds "
                        f"(the hook's flag: {getattr(getattr(self, 'pend_src', None), 'n_unknown', 0)} unknown requests)")
            nsub = getattr(self, "n_sub", 0) - getattr(self, "n_sub_log", 0)
            if PROMPT_SUB > 0:                                       # K31_RES_PROMPT_SUB's sub-ticks since the last line
                ns, nl, nsame = self.n_sub, self.n_sub_land, getattr(self, "n_sub_same", 0)
                msg += (f", {ns - getattr(self, 'n_sub_log', 0)} prompt sub-ticks (every {PROMPT_SUB} MoE layers, the host "
                        f"up to {PROMPT_LAG} ahead) landed {nl - getattr(self, 'n_sub_land_log', 0)} promotions, "
                        f"{nsame - getattr(self, 'n_sub_same_log', 0)} of them read in the same forward"
                        f"{' (K31_RES_PROMPT_SAME)' if PROMPT_SAME else ''}")
                ncap, njoin = getattr(self, "n_sub_cap", 0), getattr(self, "n_join", 0)
                if SUB_LAND:
                    msg += f", {ncap - getattr(self, 'n_sub_cap_log', 0)} put off by K31_RES_PROMPT_SUB_LAND={SUB_LAND}"
                if BESIDE:
                    msg += (f", landed beside the next layer's attention (K31_RES_PROMPT_BESIDE): "
                            f"{njoin - getattr(self, 'n_join_log', 0)} plans waited for their own")
                self.n_sub_cap_log, self.n_join_log = ncap, njoin
                self.n_sub_log, self.n_sub_land_log, self.n_sub_same_log = ns, nl, nsame
            msg += self._log_landings(nt, nsub, pl)
            if self.plan_trace:                          # K31_RES_PLAN_TRACE: tick/tokens/scores/hash per decision
                _LOG("K31_RES_PLAN trace: " + " ".join(self.plan_trace))
                self.plan_trace = []
        if getattr(self, "n_paused", 0):
            msg += f", {self.n_paused} ticks held new work while the band served bulk requests (K31_BULK_RES_PAUSE)"
        if self.n_read_err:
            msg += f", {self.n_read_err} failed reads"
        if getattr(self, "n_twice", 0):
            msg += f", {self.n_twice} map entries given two values in one tick since start (written once, the last)"
        from .hook import _DEF
        if _DEF.get("count") is not None:
            nd = int(_DEF["count"].item())
            msg += f", {nd - getattr(self, 'ndef_log', 0)} picks deferred"
            self.ndef_log = nd
        sect = getattr(self, "sect", {})
        if nt and sect:
            msg += " (" + ", ".join(f"{k} {1e6 * (v - self.sect_log.get(k, 0.0)) / nt:.0f}" for k, v in sect.items()) + " us)"
            self.sect_log = dict(sect)
        ndt = getattr(self, "n_tick_dec", 0) - getattr(self, "n_tick_dec_log", 0)
        sd = getattr(self, "sect_dec", {})
        if ndt and sd:                                               # (the decision ticks' own sections, a decision tick)
            sdl = getattr(self, "sect_dec_log", {})
            msg += (f", decision ticks {ndt} (" + ", ".join(f"{k} {1e6 * (v - sdl.get(k, 0.0)) / ndt:.0f}"
                                                         for k, v in sd.items()) + " us a decision tick)")
            self.sect_dec_log = dict(sd)
        self.n_tick_dec_log = getattr(self, "n_tick_dec", 0)
        msg += f", landings hash {getattr(self, 'land_hash', 0) & 0xFFFFFFFFFFFFFFFF:016x}"
        if SCORE_WAIT_LATE or SCORE_AGE != 1:
            msg += f" (K31_RES_SCORE_WAIT={'late' if SCORE_WAIT_LATE else 'early'}, K31_RES_SCORE_AGE={SCORE_AGE})"
        if getattr(self, "batch", False):                            # (K31_RES_TICK_BATCH)
            nb, nr = getattr(self, "n_batch", 0), getattr(self, "n_batch_rows", 0)
            msg += (f", K31_RES_TICK_BATCH: {nb - getattr(self, 'n_batch_log', 0)} merge launches of "
                    f"{nr - getattr(self, 'n_batch_rows_log', 0)} rows")
            self.n_batch_log, self.n_batch_rows_log = nb, nr
        if TICK_CHECK:                                               # (K31_RES_TICK_CHECK: what differed, since start)
            mb = int(self.chk_bad.item()) if getattr(self, "chk_bad", None) is not None else 0
            pb = int(self.chk_map_bad.item()) if getattr(self, "chk_map_bad", None) is not None else 0
            msg += (f", K31_RES_TICK_CHECK: {getattr(self, 'n_chk_merge', 0)} merges checked, {mb} bytes differ; "
                    f"{getattr(self, 'n_chk_maps', 0)} ticks' map entries checked, {pb} differ; "
                    f"{getattr(self.plan, 'n_py_checked', 0)} plan hashes checked, "   # (owner.Plan.check_py's counts)
                    f"{getattr(self.plan, 'n_py_bad', 0)} differ")
        if SPLIT:                                                    # (K31_RES_SPLIT: since the last line)
            st = getattr(self, "split_stats", None) or [0, 0, 0.0, 0, 0, 0.0, 0.0]
            s0 = getattr(self, "split_stats_log", None) or [0, 0, 0.0, 0, 0, 0.0, 0.0]
            d = [a - b for a, b in zip(st, s0)]
            n = max(d[0], 1)
            msg += (f", K31_RES_SPLIT{' (helper)' if SPLIT_HELPER else ''}: {d[0]} decisions made at the next tick, "
                    f"{d[1]} of them waited for {'the helper' if SPLIT_HELPER else 'their scores'} "
                    f"({d[2] / max(d[1], 1):.2f} ms each), the step {d[5] / n:.2f} ms"
                    + (f", ready {d[6] / max(d[0] - d[1], 1):.2f} ms before the join" if SPLIT_HELPER else "") +
                    f", {getattr(self, 'n_split_drop', 0)} dropped since start")
            if SPLIT_CHECK:
                msg += f"; K31_RES_SPLIT_CHECK: {st[3]} decisions stepped again, {st[4]} differ (since start)"
            self.split_stats_log = list(st)
        self.tick_s_log, self.n_tick_log = self.tick_s, self.n_tick
        if BANK_OWN:
            msg += f", the station's own {int((self.bank_slot >= 0).sum())} experts in the bank for good (K31_BANK_OWN)"
        if self.swap_wb:
            msg += (f", {self.n_wb - getattr(self, 'n_wb_log', 0)} evicted records written back to the bank "
                    f"({self.n_wb_evict - getattr(self, 'n_wbe_log', 0)} into a weaker record's slot)")
            self.n_wb_log, self.n_wbe_log = self.n_wb, self.n_wb_evict
        if self.accepted:
            msg += f", {self.n_acc - getattr(self, 'n_acc_log', 0)} accepted tokens credited"
            self.n_acc_log = self.n_acc
        if self.last_stats is not None:
            tot = self.last_stats.sum(0).astype(np.float64)
            if tot[3] > 0:
                msg += (f"; picks since start: resident {100 * tot[0] / tot[3]:.1f}%, staged {100 * tot[1] / tot[3]:.1f}%, "
                        f"cut {100 * tot[2] / tot[3]:.1f}%")
            if tot[5] > 0:                        # K31_MM_COUNT: distinct MegaMoE rows per call, since start and lately
                prev = getattr(self, "mm_log", None)
                d4, d5 = (tot[4] - prev[0], tot[5] - prev[1]) if prev is not None else (tot[4], tot[5])
                msg += (f"; MegaMoE experts per call {tot[4] / tot[5]:.2f} since start"
                        + (f", {d4 / d5:.2f} over the last {int(d5)} calls" if d5 > 0 else ", no calls lately"))
                self.mm_log = (tot[4], tot[5])
                mmf = os.environ.get("K31_MM_COUNT_FILE", "")
                if mmf:                           # per-layer counters (cumulative since serving began), one line a tick
                    try:
                        import json
                        with open(mmf, "a") as f:
                            f.write(json.dumps({"t": time.time(), "layers": [int(x) for x in self.idx],
                                                "rows": self.last_stats[:, 4].tolist(),
                                                "calls": self.last_stats[:, 5].tolist()}) + "\n")
                    except Exception as ex:      # noqa: BLE001
                        msg += f" (K31_MM_COUNT_FILE: {ex})"
        if self.band_cmd is not None:
            msg += (f"; band swaps {self.n_bswap} posted, {self.n_bswap_ok} entered, {self.n_bswap_skip} skipped "
                    f"(ring full), {len(self.band_wait) + len(self.band_pending)} waiting")
            if BAND_FEED > 0:
                msg += (f"; band feed {self.n_feed} posted, {self.n_feed_ok} entered, {self.n_feed_fail} failed, "
                        f"{self.n_feed_refill} victims refilled into the bank")
            if HAND_FEED:
                msg += (f"; hand-feed {self.n_handfree} band slots freed by promotions, {self.n_handfeed} posted, "
                        f"{self.n_handfeed_ok} entered, {sum(len(f) for f in self.band_free)} free")
            if self.n_band_back:
                msg += (f"; band entries not entered: {self.n_band_back} ({self.n_band_unfit} unfit, {self.n_band_err} "
                        f"failed), their slots back on the free list ({sum(len(f) for f in self.band_free)} free now)")
            if self.rec_ring is not None:
                msg += (f"; record ring: {self.n_ring} entries from the bank, {self.n_ring_drive} from the drive, "
                        f"{len(self.ring_copy)} copying" + (f", {self.n_ring_err} copy errors" if self.n_ring_err else ""))
        from .hook import _BAND
        if _BAND.get("gb") is not None:          # the RTX band: picks it served (counted among "cut" above), calls
            b = _BAND["stats"].sum(0).tolist()
            c = _BAND["gb"].counters()
            msg += (f"; RTX band: {100 * b[0] / max(b[2], 1):.1f}% of picks served, {100 * b[1] / max(b[2], 1):.2f}% "
                    f"past a call's 16 experts; calls added {c['n_added']}, timed out {c['n_timeout']}, empty "
                    f"{c['n_empty']}, service down {c['n_down']}, errors {c['n_error']}")
        _LOG(msg)
        if LAYER_DUMP and self.last_stats is not None:
            try:
                arrs = {"stats": np.asarray(self.last_stats), "t": np.array([time.time()])}
                if _BAND.get("stats") is not None:
                    arrs["band"] = _BAND["stats"].cpu().numpy()
                path = os.path.join(LAYER_DIR if os.path.isdir(LAYER_DIR) else "/tmp",
                                    f"res-layers-{os.environ.get('K31_LS', '') or 'x'}.npz")
                np.savez(path + ".tmp.npz", **arrs)
                os.replace(path + ".tmp.npz", path)
            except Exception as ex:  # noqa: BLE001
                _LOG(f"K31 residency: the per-layer counters were not written ({type(ex).__name__}: {ex})")
        self.t_log, self.n_done_log, self.bytes_log = time.time(), self.n_done, self.n_bytes
        self.n_bank_log = self.n_bank
