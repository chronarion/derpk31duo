"""K31_LS_ADMIT=1 (with K31_DUO_MODES=1): the N-station lockstep (default N = 2) with several conversations: which
requests start and stop at which forward, and what runs in one step, decided alike on every station
(docs/release-architecture.md section 13).

Commands. The front numbers its commands 1, 2, 3, ... and gives every one to every engine: an `add` is the request
itself (its id is k31cN-..., N the command), an `abort` comes through the control port (POST /cmd). Each station
reports, in the control byte of every message of a forward (the plan word's top byte, lockstep.py), the highest N up to
which it has received every command (a request counts once it waits ready to run: its grammar compiled). Then:

  busy (something runs): before forward n, a station applies every command up to the smallest of the N numbers that all
       stations reported in forward n - 2. Every station knows all N numbers by then (forward n - 2 has finished: vLLM
       keeps two steps in flight), so every station applies the same commands before the same forward. No leader, no
       extra message.
  idle (nothing runs or may start): the next commands in order, up to and including one add, as soon as they are
       here: all stations get idle after the same forward and start the same request next, whichever hears first.

Prompt steps and decode steps. While any conversation decodes, a prompt chunk runs alone: first a step of prompt rows
only, then K31_LS_DECODE_BETWEEN (16) steps of decode rows only. Decode rows then always take upstream's exact top-k
(dsa_fused.py: decode-only steps), and a long prompt leaves the other conversations most of their speed. With only
prompts or only decodes every step takes what there is. K31_LS_PROMPT_ROWS=N (0: no limit of its own): a prompt chunk
that other conversations wait for has at most N rows; one that nobody waits for, the engine's largest chunk.

Drafts (K31_LS_DRAFT_CAP=1): a step verifies the drafts made in the step before it, for that step's number of
conversations (vLLM's num_speculative_tokens_per_batch_size, K31_DRAFTS_BY). When the batch grows, the next step would
verify the older, larger counts: shapes outside the table, without their decode graphs (window LC3: 37 rows of 8
requests in a 40-row graph, the first five-call joint step; the stations parted there). So every request of a decode
step verifies at most the table's count for the requests that step runs; the drafts beyond it are dropped. Every station
cuts alike (the same requests, the same table).

Orphans (K31_LS_ORPHANS=1, default): in the lockstep an engine never ends a numbered request on its own. vLLM's API
server ends a request whose client went away (the front's connection to this station dropped, or the front itself died)
and asks the engine core to abort it, at a moment that is this station's own; the other stations would go on with it
and the batches would part. Here such a request is only marked (an orphan) and goes on in step on every station, its
outputs unread, until a numbered command ends it: the front's abort, or an `end` command (POST /cmd {"n": .., "end": M})
that ends every request numbered M or lower at one forward on every station, and makes every number below its own count
as received (a new front sends it for an earlier front's requests). A request numbered M or lower that arrives later, or
any numbered request older than an epoch's first command, is ended on arrival: it never runs. Out of the lockstep the
marked requests are ended at once.

Stop strings: the front takes them off its requests and sends an abort when its text shows one (a stop string found by
an engine's API server would end the request at a different step on each station). The engines stop on token-level
conditions alone (EOS, stop_token_ids, max_tokens), which all stations reach at the same forward. A request an abort
command ends gets its last message (finish reason "abort") from the engine core, as vLLM's own aborts of every request
do.

A prompt step that runs no rows (the KV cache has no room for its prompt): the decodes run instead, by a second call of
vLLM's schedule in the same step. vLLM's schedule puts what it has gathered for the worker into the output it returns
and starts afresh (the requests that ended or were preempted since the last step, the encoder entries it evicted, the
blocks to zero); 1.0 to 1.5 returned only the second output, so the first one's were lost: a request that ended while a
prompt waited for room kept its slot in the model runner (when the lost slots and the running requests passed
--max-num-seqs, the next new request stopped every engine: "No free indices"), a request preempted in that call kept its
slot until it came back, an evicted image's encoder output stayed in GPU memory. Now the first output's content goes
into the second by a rule for every field of vLLM's SchedulerOutput (CARRY); an output holding anything the rules cannot
merge (a KV connector's orders, copy-on-write copies: none in the duo) goes out alone as an empty step, and the next
call for the same forward runs the decodes. Every station does the same. The batches are 1.5's
(tests/test_lsadmit_drop_cpu.py)."""
from collections.abc import Sequence
import os
import re
import sys
import threading

ON = os.environ.get("K31_LS_ADMIT", "0") == "1"
BETWEEN = int(os.environ.get("K31_LS_DECODE_BETWEEN", "16") or 0)
PROMPT_ROWS = int(os.environ.get("K31_LS_PROMPT_ROWS", "0") or 0)
DRAFT_CAP = os.environ.get("K31_LS_DRAFT_CAP", "0") == "1"
ORPHANS = os.environ.get("K31_LS_ORPHANS", "1") == "1"
REPORT_STEP = 31                         # (Admission.report)
CMD = re.compile(r"^(?:chatcmpl-|cmpl-)?k31c(\d+)-")
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731


def command(rid: str):
    """The command number of a request id, None for a request the front did not number."""
    m = CMD.match(str(rid))
    return int(m.group(1)) if m else None


class Admission:
    """The commands on one station in an N-station lockstep (pure bookkeeping; tests/test_lsadmit_cpu.py runs 2,
    tests/test_lsadmit_nway_cpu.py runs N >= 2)."""

    def __init__(self, n_ranks: int = 2):
        n_ranks = int(n_ranks)
        if n_ranks < 2:
            raise ValueError(f"Admission: n_ranks={n_ranks} (expected >= 2)")
        self.n_ranks = n_ranks
        self.n_peers = n_ranks - 1
        self.lock = threading.Lock()           # (receive may be called from the control port's thread)
        self.reset()

    @property
    def peer_last(self) -> int:
        return self.peers_last[0]

    @peer_last.setter
    def peer_last(self, v: int) -> None:
        self.peers_last[0] = v

    def reset(self, first: int = 0) -> None:
        """An epoch: commands up to `first` are done on every station."""
        with self.lock:
            self.have = self.applied = first   # received up to / applied up to (every command)
            self.got = set()                   # received beyond `have`
            self.kind = {}                     # command -> ("add" | "abort" | "end", request id)
            self.own = {}                      # forward -> the number this station reported in it
            self.peers = [{} for _ in range(self.n_peers)]     # per peer: forward -> number reported
            self.peer = self.peers[0]          # (N = 2 alias: first peer's dict)
            self.peers_last = [first] * self.n_peers
            self.own_last = first              # the count this station reported last
            self.end_upto = first              # requests numbered this or lower end on arrival (an earlier front's)

    def receive(self, n: int, kind: str, rid: str = "") -> None:
        with self.lock:
            if n <= self.have or n in self.got:
                return
            if kind == "end":                  # every number below it counts as received: an earlier front's commands
                for k in range(self.have + 1, n):  # that this station never got (no-ops; their requests end on arrival)
                    if k not in self.got:
                        self.got.add(k)
                        self.kind[k] = ("abort", "")
            self.got.add(n)
            self.kind[n] = (kind, rid)
            while self.have + 1 in self.got:
                self.have += 1
                self.got.discard(self.have)

    def report(self, f: int) -> int:
        """The control byte (its low 7 bits) of forward f's messages: what this station has received so far, but at most
        REPORT_STEP more than it reported last: peers rebuild the count from 7 bits, which holds only while it moves
        by less than 128 between two bytes they read (a burst of refused requests could move it further; with 31 it
        still holds when a peer misses three forwards' bytes in a row). The rest goes out in the next forwards."""
        with self.lock:
            v = min(self.have, self.own_last + REPORT_STEP)
            self.own_last = v
            self.own[f] = v
            self.own.pop(f - 64, None)
            return v & 0x7F

    def _heard_one(self, f: int, byte, p: int) -> None:
        if byte is None:
            return
        self.peers_last[p] += ((byte & 0x7F) - self.peers_last[p]) & 0x7F
        self.peers[p][f] = self.peers_last[p]
        self.peers[p].pop(f - 64, None)

    def heard(self, f: int, byte) -> None:
        """Peer control byte(s) in forward f:
        - None: nothing heard.
        - int: single peer (N = 2).
        - Sequence of length N - 1: one control byte (or None) per peer."""
        if byte is None:
            return
        with self.lock:
            if isinstance(byte, Sequence) and not isinstance(byte, str):
                if len(byte) != self.n_peers:
                    raise ValueError(f"Admission.heard: got {len(byte)} peer bytes for n_peers={self.n_peers}")
                for p, b in enumerate(byte):
                    self._heard_one(f, b, p)
                return
            if self.n_peers != 1:
                raise ValueError(f"Admission.heard: scalar byte requires n_peers=1 (got {self.n_peers}); pass a sequence")
            self._heard_one(f, byte, 0)

    def step(self, f: int, busy: bool) -> list:
        """Before forward f's batch is made: the commands to apply now, in order: [(n, kind, request id)].
        When `busy`, advances to min(own[f - 2], *(p[f - 2] for p in peers)) across all N - 1 peers."""
        with self.lock:
            lim = self.applied
            if busy:
                k = f - 2
                if k in self.own and all(k in p for p in self.peers):
                    lim = max(lim, min(self.own[k], *(p[k] for p in self.peers)))
            else:
                n = self.applied
                while n < self.have:
                    n += 1
                    lim = n
                    if self.kind[n][0] == "add":
                        break
            out = [(n, *self.kind.pop(n)) for n in range(self.applied + 1, lim + 1)]
            self.applied = lim
            return out

    def allowed(self, rid: str) -> bool:
        """Whether a waiting request may start (its command applied; unnumbered requests never, in the lockstep)."""
        n = command(rid)
        with self.lock:
            return n is not None and n <= self.applied


def what(prefill: int, decode: int, waiting: int, between: int, n: int = None) -> str:
    """The kind of the next step: "all", or "prompt" / "decode" alone when both kinds have rows to run. `between`: the
    decode-only steps since the last prompt step."""
    n = BETWEEN if n is None else n
    if not decode or not (prefill or waiting) or n <= 0:
        return "all"
    return "prompt" if between >= n else "decode"


class State:
    """Per engine: the admission, where the forward counter and peer byte(s) come from, and the step rule's
    count. `source()` gives (next forward, peer byte or N - 1 peer bytes of the one two before it) in the lockstep,
    None otherwise (then vLLM schedules as it would)."""

    def __init__(self, source, watch=lambda sched: None, n_ranks: int = 2):
        self.adm = Admission(n_ranks=n_ranks)
        self.source = source
        self.watch = watch
        self.between = 1 << 30                 # (a first prompt needs no decode steps before it)
        self.sched = None                      # vLLM's scheduler (its queues' lengths: state())
        self.ended = []                        # requests that abort commands ended, not yet told to their clients
        self.n = {"prompt": 0, "decode": 0, "adds": 0, "aborts": 0, "untagged": 0, "orphans": 0, "ends": 0, "late": 0,
                  "no_room": 0, "carried": 0, "alone": 0}
        self.orphans = set()                   # requests that vLLM's API server asked to abort while in the lockstep
        self.retry = None                      # the forward whose prompt step went out alone: its decodes come next


def _aborted():
    import importlib
    try:
        return importlib.import_module("vllm.v1.request").RequestStatus.FINISHED_ABORTED
    except ImportError:                                  # (tests without vLLM)
        return "aborted"


def ready(req) -> bool:
    """A waiting request that can be scheduled. One with structured output waits for its grammar first: vLLM notices
    that the grammar is compiled only when it schedules the request, which it cannot while its command is not in, so
    the grammar is asked here (compiled, or refused: an Exception; vLLM then ends the request with an error)."""
    if "GRAMMAR" not in str(getattr(req, "status", "")):
        return True
    so = getattr(req, "structured_output_request", None)
    return so is not None and so.grammar is not None


# What the output of a prompt step that ran no rows holds for the model runner, by field of vLLM's SchedulerOutput
# (vllm/v1/core/sched/output.py; tests/test_lsadmit_drop_cpu.py fails when the image's class has a field not named
# here):
#   union  ids the model runner lets go of (V2: finish_requests frees sorted(finished | preempted)): both sets joined
#   first  lists the model runner applies before anything of the step runs (encoder entries freed, blocks zeroed): the
#          first output's, then the second's
#   last   made by each call for its own batch: the second call's
#   empty  vLLM fills them only for requests that run, and none ran (if one is not empty, the output goes out alone)
#   alone  a KV or encoder connector's orders, copy-on-write copies (none in the duo): never merged; an output holding
#          any goes out alone. So does an output with a field this table does not name.
CARRY = {
    "finished_req_ids": "union", "preempted_req_ids": "union",
    "free_encoder_mm_hashes": "first", "new_block_ids_to_zero": "first",
    "scheduled_encoder_input_stats": "last", "num_spec_tokens_to_schedule": "last", "num_common_prefix_blocks": "last",
    "skip_drafts": "last",
    "scheduled_new_reqs": "empty", "scheduled_cached_reqs": "empty", "num_scheduled_tokens": "empty",
    "total_num_scheduled_tokens": "empty", "scheduled_spec_decode_tokens": "empty", "scheduled_encoder_inputs": "empty",
    "encoder_input_updates": "empty", "has_structured_output_requests": "empty",
    "pending_structured_output_tokens": "empty", "num_invalid_spec_tokens": "empty", "has_sync_kv_loads": "empty",
    "kv_connector_block_state": "empty",
    "kv_cache_block_copies": "alone", "kv_connector_metadata": "alone", "aux_output_connector_metadata": "alone",
    "ec_connector_metadata": "alone", "ec_manager_metadata": "alone",
}
_FIELDS: dict = {}


def _fields(out) -> tuple:
    t = type(out)
    f = _FIELDS.get(t)
    if f is None:
        import dataclasses
        f = _FIELDS[t] = tuple(x.name for x in dataclasses.fields(t)) if dataclasses.is_dataclass(t) else \
            tuple(vars(out))
    return f


def _empty(v) -> bool:
    if v is None or isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v == 0
    ids = getattr(v, "req_ids", None)                      # (CachedRequestData)
    if ids is not None and not isinstance(v, (list, tuple, set, frozenset, dict)):
        return len(ids) == 0
    try:
        return len(v) == 0
    except TypeError:
        return False


def mergeable(out) -> bool:
    """Whether the output of a prompt step that ran no rows can go into the decodes' output (CARRY)."""
    return all(CARRY.get(name) in ("union", "first", "last") or _empty(getattr(out, name, None))
               for name in _fields(out))


def carry(first, out) -> bool:
    """`first`'s content for the model runner into `out` (CARRY's union and first rules); whether it had any."""
    did = False
    for name, rule in CARRY.items():
        v = getattr(first, name, None)
        if rule not in ("union", "first") or _empty(v):
            continue
        w = getattr(out, name, None)
        setattr(out, name, set(v) | set(w or ()) if rule == "union" else list(v) + list(w or ()))
        did = True
    return did


def schedule(self, st: State, orig, a, kw):
    """Scheduler.schedule with this module's rules. `self`: vLLM's scheduler (or a model of it)."""
    st.watch(self)                             # (a broken lockstep: home, before this batch is made)
    src = st.source()
    if src is None:                            # not in the lockstep: vLLM's own batch
        st.retry = None
        if st.orphans:                         # (marked in the lockstep: this station's own business now)
            hit = [x for x in st.orphans if x in getattr(self, "requests", {})]
            st.orphans.clear()
            if hit:
                st.ended += self.finish_requests(hit, _aborted()) or []
        return orig(self, *a, **kw)
    f, peer = src
    adm = st.adm
    st.sched = self
    adm.heard(f - 2, peer)
    late = [r.request_id for r in self.waiting if (command(r.request_id) or 1 << 62) <= adm.end_upto]
    if late:                                   # an earlier front's requests that came after their end: never run
        st.n["late"] += len(late)
        st.orphans.difference_update(late)
        st.ended += self.finish_requests(late, _aborted()) or []
    for r in list(self.waiting):               # the requests here: their commands received
        n = command(r.request_id)
        if n is None:
            if not st.n["untagged"]:
                _LOG(f"K31_LS_ADMIT: request {r.request_id} has no command number (k31cN-...): it never starts in the "
                     f"lockstep")
            st.n["untagged"] += 1
            continue
        if ready(r):
            adm.receive(n, "add", r.request_id)
    # (a request that may start but has not yet, e.g. held back by a decode step that turned out empty, is no idle: the
    # idle rule could then start the next command's request too, on the station that has heard it already)
    busy = len(self.running) > 0 or any(adm.allowed(r.request_id) for r in self.waiting)
    for n, kind, rid in adm.step(f, busy):
        if kind == "abort":
            st.n["aborts"] += 1
            hit = [x for x in getattr(self, "requests", {}) if rid and _is(x, rid)]
            if hit:
                st.orphans.difference_update(hit)
                st.ended += self.finish_requests(hit, _aborted()) or []
        elif kind == "end":                    # every request numbered M or lower, at this forward on both stations
            m = int(rid)
            st.n["ends"] += 1
            adm.end_upto = max(adm.end_upto, m)
            hit = [x for x in getattr(self, "requests", {}) if (command(x) or 1 << 62) <= m]
            _LOG(f"K31_LS_ADMIT: command {n} ends the requests numbered {m} or lower before lockstep forward {f}: "
                 f"{len(hit)} ({len([x for x in hit if x in st.orphans])} of them marked by this station's API server)")
            if hit:
                st.orphans.difference_update(hit)
                st.ended += self.finish_requests(hit, _aborted()) or []
        else:
            st.n["adds"] += 1
    run = list(self.running)
    P = [r for r in run if r.is_prefill_chunk]
    D = [r for r in run if not r.is_prefill_chunk]
    w = self.waiting
    may = [r for r in w if adm.allowed(r.request_id) and ready(r)]
    kind = what(len(P), len(D), len(may), st.between)
    if kind == "prompt" and st.retry == f:         # this forward's prompt step went out alone (an empty step): the
        kind = "decode"                            # decodes now, as the second call below would have run them
        out = _run(self, st, orig, a, kw, kind, run, [], run, w, [])
    else:
        out = _run(self, st, orig, a, kw, kind, run, P, D, w, may)
    st.retry = None
    if kind == "prompt" and not _tokens(out):      # no prompt rows could run (no room): the decodes instead
        st.n["no_room"] += 1
        if not mergeable(out):                     # (it goes out as it is; the next call for this forward: the decodes)
            st.n["alone"] += 1
            st.retry = f
            return out
        first, kind = out, "decode"
        out = _run(self, st, orig, a, kw, kind, list(self.running), [], list(self.running), self.waiting, [])
        if carry(first, out):                      # (what vLLM gave the first output for the model runner)
            st.n["carried"] += 1
    if _tokens(out):
        st.n[kind if kind in st.n else "decode"] += 1
        if kind == "prompt" or (kind == "all" and (P or may)):
            st.between = 0
        elif kind == "decode":
            st.between += 1
        else:                                    # only decodes: a new prompt need not wait
            st.between = 1 << 30
    return out


def _is(engine_id: str, rid: str) -> bool:
    """Whether vLLM's engine id (chatcmpl-k31c12-x-1a2b3c4d, cmpl-k31c12-x-0-1a2b3c4d) is the front's request k31c12-x."""
    x = re.sub(r"^(?:chatcmpl-|cmpl-)", "", str(engine_id))
    return command(rid) is not None and (x == str(rid) or x.startswith(f"{rid}-"))


def _tokens(out) -> int:
    return int(getattr(out, "total_num_scheduled_tokens", 0) or 0)


def cap_drafts(self, st: State, reqs: list) -> int:
    """K31_LS_DRAFT_CAP: the drafts each of `reqs` (a decode step's requests) verifies, cut to the table's count for
    len(reqs) requests (vLLM's dynamic_sd_lookup). Returns how many requests were cut."""
    lk = getattr(self, "dynamic_sd_lookup", None)
    if not DRAFT_CAP or not lk or not reqs:
        return 0
    cap = int(lk[min(len(reqs), len(lk) - 1)])
    cut = 0
    for r in reqs:
        s = getattr(r, "spec_token_ids", None)
        if s is not None and len(s) > cap:
            r.spec_token_ids = list(s[:cap])        # (async scheduling shares one placeholder list: a new one here)
            cut += 1
    if cut:
        st.n["capped"] = st.n.get("capped", 0) + 1
        if st.n["capped"] in (1, 10, 100) or st.n["capped"] % 1000 == 0:
            _LOG(f"K31_LS_DRAFT_CAP: {st.n['capped']} decode steps had requests with more drafts than the table gives "
                 f"{len(reqs)} conversations ({cap}): cut")
    return cut


def _run(self, st: State, orig, a, kw, kind: str, run: list, P: list, D: list, w, may: list):
    """vLLM's schedule with only the requests this step may take; everything else as it was afterwards."""
    show = {"prompt": P, "decode": D}.get(kind, run)
    shown, ok = {id(r) for r in show}, {id(r) for r in may}
    # in the order of their commands: two requests sent together may reach the stations' queues in either order
    start = [] if kind == "decode" else sorted((r for r in w if id(r) in ok), key=lambda r: command(r.request_id))
    held = [r for r in w if kind == "decode" or id(r) not in ok]
    hidden = [r for r in run if id(r) not in shown]
    q = type(w)()                                             # (vLLM's first-come-first-served queue)
    for r in start:
        q.add_request(r)
    self.running, self.waiting = list(show), q
    if kind == "decode" or (kind == "all" and not P and not start):
        from . import drafts                                  # (a request vLLM leaves out of this step is not counted)
        cap_drafts(self, st, [r for r in show if not r.is_prefill_chunk and not drafts.skipped(r)])
    most = getattr(self, "max_num_scheduled_tokens", 0)
    if kind == "prompt" and 0 < PROMPT_ROWS < most:
        self.max_num_scheduled_tokens = PROMPT_ROWS
    try:
        return orig(self, *a, **kw)
    finally:
        if most:
            self.max_num_scheduled_tokens = most
        for r in held:                                        # (after what did not start, and any request vLLM
            self.waiting.add_request(r)                       # preempted, which it puts first)
        order = {id(r): i for i, r in enumerate(run)}
        old = [r for r in self.running if id(r) in order]
        new = [r for r in self.running if id(r) not in order]
        self.running = sorted(old + hidden, key=lambda r: order[id(r)]) + new


# ---------------------------------------------------------------------------------------------------- the engine
def engine_source():
    """(next forward, peer's control byte of the forward two before it) in the lockstep (duomode.py), else None."""
    from . import duomode
    d = duomode.DUO
    if not duomode.ON or d.ls is None or not d.ls.serving:
        return None
    if d.m.mode != duomode.LOCK:
        e = d.m.want_epoch                                   # (the epoch's first forward: the first command alone)
        return None if e is None else (e[1] + 1, None)
    f = d.m.seq + 1
    for s, ev in list(d.ends):                               # forward f - 2 has finished (normally: no wait)
        if s <= f - 2:
            ev.synchronize()
    if hasattr(d.ls, "peer_bytes"):
        peer = d.ls.peer_bytes(f - 2)
    elif hasattr(d.ls, "peer_byte"):
        peer = d.ls.peer_byte(f - 2)
    else:
        peer = None
    return f, peer


STATE = None


def before_forward(seq: int) -> None:
    """The lockstep's forward `seq` is about to be launched (duomode.Duo.before_forward): its control byte."""
    if STATE is None:
        return
    from . import duomode
    ls = duomode.DUO.ls
    if hasattr(ls, "set_ctl"):
        ls.set_ctl(STATE.adm.report(seq), 0x7F)


def abort(n: int, rid: str) -> dict:
    """The control port's POST /cmd {"n": .., "abort": request id}."""
    STATE.adm.receive(int(n), "abort", str(rid))
    return state()


def end(n: int, m: int) -> dict:
    """The control port's POST /cmd {"n": .., "end": M}: every request numbered M or lower ends at the forward that
    applies command n (M < n); every number below n counts as received."""
    if not int(m) < int(n):
        raise ValueError(f"end {m} must be below the command's number {n}")
    STATE.adm.receive(int(n), "end", str(int(m)))
    return state()


def state() -> dict:
    if STATE is None:
        return {"on": False}
    q = STATE.sched
    reqs = getattr(q, "requests", None) or {} if q is not None else {}
    return {"on": True, "have": STATE.adm.have, "applied": STATE.adm.applied, "end_upto": STATE.adm.end_upto,
            "counts": dict(STATE.n), "requests": len(reqs), "orphans": len([x for x in STATE.orphans if x in reqs])}


def patch(module, log=_LOG, n_ranks: int = None) -> None:
    global STATE
    cls = getattr(module, "Scheduler", None)
    if cls is None or getattr(cls, "_k31_admit", False):
        return
    from . import duomode
    nr = int(os.environ.get("K31_LS_RANKS", "2") or 2) if n_ranks is None else int(n_ranks)
    STATE = State(engine_source, duomode.DUO.watch, n_ranks=nr)
    orig, take = cls.schedule, cls.update_from_output

    def sched(self, *a, **kw):
        return schedule(self, STATE, orig, a, kw)

    def update_from_output(self, *a, **kw):                  # a batch's forward has finished: did the lockstep hold?
        STATE.watch(self)
        return take(self, *a, **kw)
    cls.schedule, cls.update_from_output = sched, update_from_output
    cls._k31_admit = True
    log(f"K31_LS_ADMIT: in the lockstep, requests start and stop by the front's numbered commands; a prompt step, "
        f"then {BETWEEN} decode steps, while anything decodes")


def _locked() -> bool:
    """Whether this station runs the lockstep now, or starts it at its next forward."""
    from . import duomode
    d = duomode.DUO
    return duomode.ON and d.ls is not None and d.ls.serving and (d.m.mode == duomode.LOCK or d.m.want_epoch is not None)


def orphan_split(request_ids) -> tuple:
    """vLLM's API server asks to abort these: (those to mark as orphans, those to abort now)."""
    if STATE is None or not ORPHANS or not _locked():
        return [], list(request_ids)
    keep = [x for x in request_ids if command(x) is not None]
    return keep, [x for x in request_ids if command(x) is None]


def patch_core(module) -> None:
    """vllm.v1.engine.core: after each step, the requests that abort commands ended get their last message; in the
    lockstep the API server's own aborts of numbered requests only mark them (orphans, the module's docstring)."""
    cls = getattr(module, "EngineCoreProc", None)
    if cls is None or getattr(cls, "_k31_admit", False):
        return
    orig = cls._process_engine_step

    def step(self, *a, **kw):
        out = orig(self, *a, **kw)
        if STATE is not None and STATE.ended:
            ended, STATE.ended = STATE.ended, []
            self._send_abort_outputs(ended)
        return out
    cls._process_engine_step = step
    cls._k31_admit = True
    base = getattr(module, "EngineCore", None)
    if base is None or getattr(base, "_k31_orphans", False):
        return
    orig_abort = base.abort_requests

    def abort_requests(self, request_ids):
        keep, now = orphan_split(request_ids)
        if keep:
            new = [x for x in keep if x not in STATE.orphans]
            STATE.orphans.update(keep)
            STATE.n["orphans"] += len(new)
            if new and STATE.n["orphans"] <= 20:
                _LOG(f"K31_LS_ADMIT: the API server ended {len(new)} numbered request(s) in the lockstep "
                     f"({', '.join(x[:32] for x in new[:3])}): they go on in step, unread, until a numbered command ends them")
        if now:
            return orig_abort(self, now)
    base.abort_requests = abort_requests
    base._k31_orphans = True
