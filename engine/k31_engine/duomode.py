"""K31_DUO_MODES=1 (with K31_LS and K31_LS_ADMIT): one engine, two modes (docs/release-architecture.md).

  LOCK   the sharded lockstep (lockstep.py): both stations compute every forward, each the experts it owns
  HOME   this station alone: no owner mask, no exchange, a plain engine's code and graphs

Each mode has its own CUDA graphs, captured at start-up: first the HOME set (everything a plain engine captures), then
the LOCK set (vLLM's own capture_model: the drafter's graphs and the workspace lock come with it). hook.py calls
before_forward / after_forward around every forward; the mode picks the set: it is part of the breakable graphs' key
(key) and selects the FULL graphs' dict. lock_now() is what hook.py's forward paths ask (_ls(): the LockStep in LOCK,
None in HOME; always the LockStep without K31_DUO_MODES, as before).

HOME -> LOCK: an epoch (control port): the message counter starts again from a number both stations get, and from the
next forward this station runs LOCK. The front asks only when nothing is in flight.

LOCK -> HOME: when the lockstep has broken (a receive gave up, so the other station is gone or much too late; or the
stations' inputs differed), or the front says that the other station is gone. The kernels count both in the lockstep's
status words (mapped host memory), and lsadmit.py's hooks in vLLM's scheduler look at them (watch) before every batch
is made and before every batch's output is taken. An output is taken only once its forward has finished, so no token
of a broken forward ever goes out. Then everything in flight is dropped and every running request is read again from
its tokens (vLLM's reset_prefix_cache(reset_running_requests=True)): nothing a broken forward wrote into the KV cache or
the linear-attention states is kept. While the lockstep holds this costs nothing.

  K31_DUO_CTL=addr:port the control port (GET /state, POST /home, POST /epoch {"n": .., "seq0": .., "cmd0": ..},
                        POST /cmd {"n": .., "abort": id} or {"n": .., "end": M}: lsadmit.py, POST /grace {"ms": ..})
  K31_DUO_WARM_MS=0     how long every receive waits at least (ms) until POST /grace {"ms": 0}: the first requests
                        compile and load kernels, on each station in its own time, which must not look like a lost
                        station (the front's warm-up requests, then its POST /grace)
  K31_DUO_GRACE_MS=5000 the same for an epoch's first forwards (the stations' first requests arrive a little apart)
"""
import collections
import json
import os
import sys
import threading
import time

ON = os.environ.get("K31_DUO_MODES", "0") == "1"
CTL = os.environ.get("K31_DUO_CTL", "")
GRACE_MS = int(os.environ.get("K31_DUO_GRACE_MS", "5000") or 0)
WARM_MS = int(os.environ.get("K31_DUO_WARM_MS", "0") or 0)
LOCK, HOME = "LOCK", "HOME"
# K31_DUO_FAILOVER_KEEP=N (docs/long-context.md, "Failover"; 0 = off, as before): when the other station is gone (its part
# of a step did not come in time, or the front says so), the running requests are read again from what the prefix cache
# kept, not from their first token: the hashes of each running request's last N blocks (every group's: what the forwards
# still in flight can have written; 3 cover two forwards of up to 8,192 tokens and the tail) leave the cache, the rest
# stays, and the requests are preempted as vLLM's reset would do. A 512K conversation then reads at most N blocks
# (16,384 tokens each) and its answer so far again, not 512K tokens. When the stations' inputs differed (or the
# sampling head's exchange failed), the whole cache is reset as before. Kept blocks are only ever read in HOME, by this
# station: a new lockstep epoch starts from an empty cache on both stations (watch).
KEEP = int(os.environ.get("K31_DUO_FAILOVER_KEEP", "0") or 0)
GONE = ("the other station's part of a step did not come in time", "the other station is gone")
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def drop_inflight(sched) -> int:
    """1.9.1 (H8, read in the image's vLLM 0.1.dev24216+g266e88c05): reset_prefix_cache(reset_running_requests=True)
    preempts the running requests in drop mode (drop_stale_output, num_stale_output_tokens = every in-flight token, so
    update_from_output skips forward n's and n + 1's outputs whole, before the spec-decode counts, the stop checks and
    cache_blocks). A request that vLLM itself preempted for KV room in the batch after the broken forward sits in waiting
    with a share that is stale but not dropped: update_from_output would append that forward's tokens and stream them.
    Every unfinished request with tokens in flight gets vLLM's drop mode here. -> the requests newly marked."""
    n = 0
    for r in list(getattr(sched, "requests", {}).values()):
        k = int(getattr(r, "num_in_flight_tokens", 0) or 0)
        if k <= 0 or r.is_finished():
            continue
        if not (getattr(r, "drop_stale_output", False) and int(getattr(r, "num_stale_output_tokens", 0) or 0) == k):
            n += 1
        r.num_stale_output_tokens = k
        r.drop_stale_output = True
    return n


def keep_tail(sched, tail: int) -> tuple:
    """Preempt every running request (as reset_prefix_cache(reset_running_requests=True) does) but keep the prefix
    cache, less the hashes of each running request's last `tail` blocks in every group. -> (requests, blocks dropped)"""
    km = sched.kv_cache_manager
    drop = set()
    for req in list(sched.running):
        for ids in km.get_block_ids(req.request_id):
            drop.update(i for i in ids[-tail:] if i)            # (0: the null block)
    km.evict_blocks(drop)
    n, ts = 0, time.monotonic()
    while sched.running:                                        # (reverse order: they come back in FIFO order)
        sched._preempt_request(sched.running.pop(), ts, drop_stale_output=True)
        n += 1
    sched.prev_step_scheduled_req_ids.clear()
    return n, len(drop)


class Machine:
    """Which mode each forward runs in, on one station: bookkeeping only (tests/test_duomode_cpu.py). Forwards are
    counted by the lockstep's message counter (`seq`), which advances once per LOCK forward on both stations alike."""

    def __init__(self):
        self.mode = HOME
        self.seq = 0                           # the counter after the last launched LOCK forward
        self.base = 0                          # the counter this epoch started from
        self.epoch = 0
        self.want_epoch = None                 # (n, seq0), applied at the next forward
        self.want_home = False                 # home before the next batch (the other station is gone)
        self.why = ""                          # why this station last left LOCK
        self.n = {"lock": 0, "home": 0, "epochs": 0, "left": 0}

    def launch(self):
        """A forward is about to be launched: (its mode, the counter to start from when it begins an epoch or None)."""
        start = None
        if self.want_epoch is not None:
            self.epoch, start = self.want_epoch
            self.want_epoch = None
            self.want_home = False
            self.mode, self.base, self.seq = LOCK, start, start
            self.n["epochs"] += 1
        if self.mode == LOCK:
            self.seq += 1
        self.n["lock" if self.mode == LOCK else "home"] += 1
        return self.mode, start

    def leave(self, why: str) -> None:
        self.mode, self.want_home, self.why = HOME, False, why
        self.n["left"] += 1

    def state(self) -> dict:
        return {"mode": self.mode, "epoch": self.epoch, "seq": self.seq, "base": self.base,
                "epoch_pending": self.want_epoch, "home_pending": self.want_home, "left_lock": self.why,
                "counts": dict(self.n)}


class Duo:
    """The engine's side: the graph sets, the mode of every forward, the watch on the lockstep."""

    def __init__(self):
        self.m = Machine()
        self.runner = None
        self.ls = None
        self.res = None
        self.vs = None                         # K31_LS_VSPLIT's VSplit (its own messages can be lost too)
        self.sets = None                       # {mode: FULL graphs dict} once captured
        self.draft = None                      # the drafter's (graph manager, {mode: graphs}), if its graphs differ too
        self.force = None                      # capture: the mode being captured
        self.cur = LOCK if not ON else HOME    # the mode of the forward now running (or last run)
        self.ends = collections.deque()        # (seq, end event) of LOCK forwards not yet known complete
        self.dead = None                       # (1.9.1, H7) why this engine cannot go on: every watch raises it
        self.drained = 0                       # (1.9.1, H7) failovers that drained the device before the reset
        self.last_t = 0.0
        self.base0 = (0, 0, 0, 0)              # the status words' counts at the epoch's start (counts())
        # the status words [0]-[4] (receives that gave up, inputs and owner tables unlike, sends that gave up, sends that
        # waited) split by where they were counted: in the lockstep, or after this station left it (the receives in
        # flight then give up and read stale slots: expected, never a fault); duo.sh status shows the two apart
        self.tally = {"lockstep": [0] * 5, "after_leaving": [0] * 5}
        self.mark = None                       # (the words, the bucket) when the current mode began
        self.hold_ms = WARM_MS                 # the receive bound's floor now (POST /grace)
        self.cache_reset = None                # the epoch (n, seq0) whose prefix cache was emptied before it began

    # -------------------------------------------------------------------------------------------- which path
    def lock_now(self) -> bool:
        """Whether this forward (or this capture) runs the lockstep."""
        return (self.force or self.cur) == LOCK

    def key(self, *a, **kw):
        """The breakable graphs' extra key: the mode (a set per mode; one set for prompt chunks, pgraphs.py)."""
        from . import pgraphs
        return pgraphs.key(kw, self.force or self.cur)

    # -------------------------------------------------------------------------------------------- capture
    def capture(self, runner, orig, a, kw):
        """capture_model with a set of graphs per mode: HOME (all of a plain engine's), then vLLM's own capture_model
        in LOCK (the drafter's graphs and the workspace lock come with it)."""
        import torch
        from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
        mgr, dm = runner.cudagraph_manager, self._drafter(runner)
        if mgr is None or not mgr.needs_capture():
            return orig(runner, *a, **kw)
        if not mgr.use_breakable_cg and mgr.cudagraph_mode.has_piecewise_cudagraphs():
            raise RuntimeError("K31_DUO_MODES needs vLLM's breakable CUDA graphs (VLLM_USE_BREAKABLE_CUDAGRAPH=1)")
        if mgr.use_breakable_cg:
            mgr.init_breakable_cg_runner(runner.model, key_fn=self.key)
        t0, free0 = time.time(), torch.cuda.mem_get_info()[0]
        self.force = HOME
        try:
            with freeze_gc_for_cudagraph_capture():
                torch.accelerator.empty_cache()
                buf = runner.pcp_manager.input_buffers if runner.pcp_manager is not None else runner.input_buffers
                mgr.capture(runner.model, runner.model_state, buf, runner.intermediate_tensors, runner.block_tables,
                            runner.attn_groups, runner.kv_cache_config, pcp_manager=runner.pcp_manager,
                            has_lora=runner.lora_config is not None,
                            use_aux_hidden_state_outputs=runner.use_aux_hidden_state_outputs,
                            progress_bar_desc="Capturing HOME CUDA graphs")
                if dm is not None:
                    from vllm.v1.worker.workspace import use_workspace_lane
                    with use_workspace_lane(runner._draft_workspace_lane):
                        runner.speculator.capture()
        finally:
            self.force = None
        home = mgr.graphs
        if dm is not None:
            draft_home, dm.graphs, dm._graphs_captured = dm.graphs, {}, False
        torch.accelerator.empty_cache()
        t1, free1 = time.time(), torch.cuda.mem_get_info()[0]
        mgr.graphs, mgr._graphs_captured = {}, False
        self.force = LOCK
        try:
            out = orig(runner, *a, **kw)
        finally:
            self.force = None
        lock = mgr.graphs
        self.sets = {HOME: home, LOCK: lock}
        mgr.graphs = home
        if dm is not None:
            self.draft = (dm, {HOME: draft_home, LOCK: dm.graphs})
            dm.graphs = draft_home
            from . import draftfew                           # (K31_DRAFT_FEW: its own managers, one per count and set)
            draftfew.set_mode(HOME)
        t2, free2 = time.time(), torch.cuda.mem_get_info()[0]
        gib = 1 << 30
        _LOG(f"K31_DUO_MODES: two graph sets: HOME ({len(home)} FULL) in {t1 - t0:.0f} s, "
             f"{(free0 - free1) / gib:.2f} GiB; LOCK ({len(lock)} FULL) and the drafter's in {t2 - t1:.0f} s, "
             f"{(free1 - free2) / gib:.2f} GiB; {free2 / gib:.2f} GiB of GPU memory free")
        return out

    @staticmethod
    def _drafter(runner):
        """The drafter's graph manager where its graphs depend on the mode (K31_LS_VSPLIT_DRAFT: half of its head, and
        an exchange for the other half, inside them); else None."""
        from . import vsplit
        spec = getattr(runner, "speculator", None)
        return getattr(spec, "query_cudagraph_manager", None) if vsplit.ON and vsplit.DRAFT else None

    # -------------------------------------------------------------------------------------------- serving
    def start(self, runner, ls, res=None, vs=None) -> None:
        """vLLM's start-up is over (after LockStep.start_serving): HOME from here until an epoch; the control port."""
        self.runner, self.ls, self.res, self.vs = runner, ls, res, vs
        self.m = Machine()
        ls.status[10] = self.hold_ms
        self._roll("after_leaving")                          # (HOME until the first epoch: counted apart)
        self._set(HOME)
        _LOG("K31_DUO_MODES: serving in HOME until the front starts the lockstep")
        if CTL:
            self._control(CTL)

    def _words(self) -> list:
        return [int(x) for x in self.ls.status[:5]] if self.ls is not None else [0] * 5

    def _roll(self, bucket: str) -> None:
        """The words counted since the last mode change go to its bucket; from here on they go to `bucket`."""
        w = self._words()
        if self.mark is not None:
            old, b = self.mark
            self.tally[b] = [t + max(0, x - y) for t, x, y in zip(self.tally[b], w, old)]
        self.mark = (w, bucket)

    def tallies(self) -> dict:
        """tally, with the words counted since the last mode change in their bucket."""
        out = {k: list(v) for k, v in self.tally.items()}
        if self.mark is not None and self.ls is not None:
            old, b = self.mark
            out[b] = [t + max(0, x - y) for t, x, y in zip(out[b], self._words(), old)]
        return out

    def _set(self, mode: str) -> None:
        """Whatever runs next runs in `mode`: the graphs, the residency."""
        self.cur = mode
        if self.sets is not None:
            self.runner.cudagraph_manager.graphs = self.sets[mode]
        if self.draft is not None:
            self.draft[0].graphs = self.draft[1][mode]
            from . import draftfew                           # (each smaller draft count's graphs of this set)
            draftfew.set_mode(mode)
        res = self.res
        if res is None:
            return
        from . import resmode
        resmode.set_mode(res, mode == LOCK)                  # whose experts come in; HOME: every one's

    def before_forward(self, so) -> None:
        """Before a forward (execute_model, a step that scheduled tokens): its mode, its graphs, the epoch's start."""
        if self.ls is None or not self.ls.serving:
            return
        m = self.m
        while self.ends and self.ends[0][0] <= m.seq - 1:    # every LOCK forward but the last one is complete now
            self.ends.popleft()[1].synchronize()
        mode, start = m.launch()
        if start is not None:
            self._begin(start)
            _LOG(f"K31_DUO_MODES: LOCK from lockstep forward {m.seq} on (epoch {m.epoch})")
        if mode != self.cur:
            self._set(mode)
        if self.res is not None:
            from . import resmode
            resmode.feed(self.res)
        if mode == LOCK:
            from . import lsadmit
            lsadmit.before_forward(m.seq)                    # this forward's control byte
            if m.seq == m.base + 3:                          # (the epoch's first forward has finished)
                self.ls.status[10] = self.hold_ms

    def after_forward(self, so) -> None:
        """After a forward was launched: its end event."""
        self.last_t = time.time()
        if self.ls is None or not self.ls.serving or self.cur != LOCK:
            return
        import torch
        ev = torch.cuda.Event()
        ev.record()
        self.ends.append((self.m.seq, ev))

    # -------------------------------------------------------------------------------------------- the watch
    def counts(self) -> tuple:
        """The status words the watch reads: receives that gave up [0], sends that gave up [3], inputs unlike [1], and
        since 2.0 plan words unlike [2] (the owner table's checksum xor the residency plan's hash, in every message)."""
        st = self.ls.status
        return int(st[0]), int(st[3]), int(st[1]), int(st[2])

    def broken(self):
        """Why the lockstep cannot go on (None: it can): anything counted since the epoch began. 2.0: plan words that
        differ too. Both stations change theirs at the same forward (lockstep.set_plan), so in the lockstep one never
        differs on its own: every server log of the windows to 12-19 that counted one had also counted a receive that
        gave up or inputs that differed, and those counted after leaving the lockstep (stale slots) are not read here."""
        c, b = self.counts(), self.base0
        if c[0] != b[0] or c[1] != b[1]:
            return "the other station's part of a step did not come in time"
        if c[2] != b[2]:
            s = int(self.ls.status[7]) & 0xFFFFFFFF
            return f"the stations' inputs differed (first in step {s >> 8}, layer tag {s & 255})"
        if c[3] != b[3]:
            return f"the stations' plan words differed ({c[3] - b[3]} messages: their owner tables or residency plans)"
        f = self.vs.wire.failure() if self.vs is not None else None
        return f"the sampling head's exchange failed ({f})" if f is not None else None

    def watch(self, sched) -> None:
        """vLLM's scheduler `sched` is about to make a batch, or to take one's output: if the lockstep has broken (or
        its other station is gone, or the front starts a new epoch), HOME, and every running request read again."""
        if getattr(self, "dead", None) is not None:          # (1.9.1, H7: fail closed for good)
            raise RuntimeError(self.dead)
        m = self.m
        if m.mode != LOCK and m.want_epoch is not None and self.ls is not None and m.want_epoch != self.cache_reset:
            # a lockstep epoch begins at the next forward: both stations start it with an empty prefix cache, since what
            # each cached alone differs (a conversation that one station went on with alone would otherwise find other
            # cached rows on each). Nothing runs then (the front starts an epoch only when nothing is in flight)
            self.cache_reset = m.want_epoch
            try:
                ok = sched.reset_prefix_cache()
            except RuntimeError as ex:
                ok, _ = False, ex
            if ok is False:
                _LOG("K31_DUO_MODES: the prefix cache could not be emptied before the epoch (requests still hold blocks): "
                     "the stations may find different cached rows")
            return
        if m.mode != LOCK or self.ls is None or not self.ls.serving:
            return
        why = self.broken()
        if why is None and m.want_home:
            why = "the other station is gone"
        if why is None and m.want_epoch is not None:
            why = "a new epoch"
        if why is None:
            return
        n = len(getattr(sched, "running", ()))
        m.leave(why)
        self._roll("after_leaving")
        self._set(HOME)
        # 1.9.1 (H7, the reset's step 4): every forward launched in the broken epoch (n + 1 included, and the work beside it
        # on other streams) has finished before any request or cache block is released, so no old forward writes recycled
        # KV blocks or registers a block after the reset. A receive that waits for a gone station ends at its bound.
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():   # (the CPU tests' engine has no device)
                torch.cuda.synchronize()
                self.drained += 1
        except Exception as ex:                              # noqa: BLE001
            self._die(f"the broken epoch's forwards could not be drained after lockstep forward {m.seq} ({why}): "
                      f"{type(ex).__name__}: {ex}", ex)
        self.ends.clear()
        if n and KEEP > 0 and why in GONE:
            try:
                k, d = keep_tail(sched, KEEP)
                _LOG(f"K31_DUO_MODES: HOME after lockstep forward {m.seq}: {why}; {k} running requests are read again "
                     f"from the prefix cache (K31_DUO_FAILOVER_KEEP={KEEP}: {d} blocks of their tails dropped)")
                drop_inflight(sched)                         # (1.9.1, H8: as after the full reset)
                return
            except Exception as ex:                          # noqa: BLE001  (anything odd: the full reset below)
                _LOG(f"K31_DUO_MODES: K31_DUO_FAILOVER_KEEP failed ({type(ex).__name__}: {ex}): the whole prefix cache "
                     "is reset instead")
        _LOG(f"K31_DUO_MODES: HOME after lockstep forward {m.seq}: {why}; {n} running requests are read again")
        # 1.9.1 (H7): always, idle or not. A prompt chunk of the broken epoch may have registered its blocks in the prefix
        # cache for a request that has ended since (aborted, or ended in the batch after); kept, a later request with the
        # same prefix would read the lockstep's rows from a forward that broke. A cache that cannot be emptied is fatal:
        # this station would serve such rows; stopping it is what the front already handles (a lost station).
        try:
            ok = sched.reset_prefix_cache(reset_running_requests=True)
        except Exception as ex:                              # noqa: BLE001
            self._die(f"the prefix cache could not be reset after lockstep forward {m.seq} ({why}): {type(ex).__name__}: "
                      f"{ex}; the engine stops rather than serve its blocks", ex)
        if ok is False:
            self._die(f"the prefix cache could not be reset after lockstep forward {m.seq} ({why}): blocks still held; the "
                      "engine stops rather than serve them")
        k = drop_inflight(sched)
        if k:
            _LOG(f"K31_DUO_MODES: {k} more requests' in-flight outputs of the broken epoch dropped (requests vLLM had "
                 "preempted itself, waiting)")

    def _die(self, what: str, cause=None):
        """1.9.1 (H7): this engine cannot go on (fail closed); every later watch raises the same, so a caller that caught it
        and went on would stop at the next batch."""
        self.dead = f"K31_DUO_MODES: {what}"
        _LOG(self.dead)
        raise RuntimeError(self.dead) from cause

    # -------------------------------------------------------------------------------------------- switches
    def _begin(self, start: int) -> None:
        """An epoch begins with this forward: the message counter, what counts as broken from here on."""
        ls = self.ls
        ls.seq.fill_(int(start))
        ls.status[7] = ls.status[9] = 0
        ls.status[10] = max(GRACE_MS, self.hold_ms)
        if self.vs is not None:
            self.vs.wire.failure()                           # (what failed before the epoch counts no more)
            n = getattr(self.vs.wire, "n", None)
            if isinstance(n, dict):
                for tag in n:
                    n[tag] = 0                               # (both stations start the epoch on slot 0)
        self.base0 = self.counts()
        self._roll("lockstep")
        self.ends.clear()
        if self.res is not None:
            from . import resmode
            resmode.set_mode(self.res, True)
            resmode.begin_epoch(self.res)                    # (the plan: both stations from the same state)

    def home(self) -> dict:
        """Home before the next batch (the other station is gone)."""
        self.m.want_home = True
        return self.state()

    def grace(self, ms: int) -> dict:
        """Every receive waits at least this long from now on (0: the bounds as set): the warm-up's end."""
        self.hold_ms = int(ms)
        if self.ls is not None:
            self.ls.status[10] = self.hold_ms
        return self.state()

    def epoch(self, n: int, seq0: int, cmd0: int = 1) -> dict:
        """An epoch at the next forward; cmd0: the front's first command of it (lsadmit.py)."""
        from . import lsadmit
        if lsadmit.STATE is not None:
            lsadmit.STATE.adm.reset(int(cmd0) - 1)
        self.m.want_epoch = (int(n), int(seq0))
        return self.state()

    def state(self) -> dict:
        d = self.m.state()
        d["role"] = getattr(self.ls, "role", None)
        d["serving"] = bool(self.ls is not None and self.ls.serving)
        d["status"] = self.ls.status.tolist() if self.ls is not None else None
        d["tally"] = self.tallies() if self.ls is not None else None   # (status [0]-[4]: in the lockstep / after leaving it)
        d["last_forward_s"] = round(time.time() - self.last_t, 3) if self.last_t else None
        d["warm_ms"] = self.hold_ms
        from . import lsadmit
        d["admit"] = lsadmit.state()
        return d

    def _control(self, addr: str) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        host, port = addr.rsplit(":", 1)
        duo = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path.split("?")[0] in ("/state", "/health"):
                    return self._send(200, duo.state())
                return self._send(404, {"error": "GET /state"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                    p = self.path.split("?")[0]
                    if p == "/home":
                        return self._send(200, duo.home())
                    if p == "/epoch":
                        return self._send(200, duo.epoch(body["n"], body["seq0"], body.get("cmd0", 1)))
                    if p == "/grace":
                        return self._send(200, duo.grace(body["ms"]))
                    if p == "/cmd":                          # an abort of the front's, or the end of an earlier
                        from . import lsadmit                # front's requests (lsadmit.py)
                        if "end" in body:
                            return self._send(200, lsadmit.end(body["n"], body["end"]))
                        return self._send(200, lsadmit.abort(body["n"], body["abort"]))
                    return self._send(404, {"error": "POST /home, /epoch, /grace, /cmd"})
                except (KeyError, ValueError, TypeError) as ex:
                    return self._send(400, {"error": f"{type(ex).__name__}: {ex}"})

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer((host, int(port)), H)
        threading.Thread(target=srv.serve_forever, name="k31-duo-control", daemon=True).start()
        _LOG(f"K31_DUO_MODES: the control port on {addr}")


DUO = Duo()


def lock_now() -> bool:
    """hook.py's _ls(): whether the LockStep is in use now."""
    return DUO.lock_now() if ON else True
