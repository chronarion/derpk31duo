"""K31_DRAFTS_BY=K1,K2,K3,K4: how many drafts a decode step verifies while 1, 2, 3, 4 conversations decode (the last one
also for more). A conversation's rows cost more the more of them there are, and the later drafts are the least likely to
be right: with several conversations fewer drafts each can give more tokens a second in all.

vLLM has the mechanism (speculative config num_speculative_tokens_per_batch_size; k31.sh writes the table there, so that
decode graphs exist for every count in it). What it lacks is done here, before the scheduler makes a step's batch:
- one count for all: a request has drafts for as many conversations as decoded in its own last step, which need not be
  the next step's (a conversation whose prompt has just been read brings the count for one). Requests of different counts
  in one step match no graph; every decoding request is trimmed to the step's count, or to the least any of them has.
- the table as a runtime flag (flags.py: K31_DRAFTS_BY in the control file), for measurements: only counts that the
  start-up's table has, and switched while nothing runs (in the lockstep both stations must switch at the same step).
The lockstep's stations make the same batches, so they trim alike."""
import os
import sys

from . import flags

ON = bool(os.environ.get("K31_DRAFTS_BY", "").strip())
# K31_DRAFTS_PLAIN=n (the copy build, docs/copy-drafts.md): with one conversation decoding, a request whose prompt holds no
# tool result (toolmark.py) drafts at most n (today's 4) while the table's count (7: DSpark's trained block, 8-row steps)
# serves agent requests, decided from the prompt's tokens, alike on both stations. Unset: the table alone.
PLAIN = int(os.environ.get("K31_DRAFTS_PLAIN", "0") or 0)
# K31_DRAFTS_SEG=1 (the copy build's segment rows): an agent request, too, drafts at most PLAIN while it reasons (its answer
# opened K3.1's think block and has not closed it), from the tokens the scheduler has. Under async scheduling those are two
# steps behind the GPU's, but a reasoning block is long, so the late switch costs little (copyreplay/pop/poplag.py, policy
# segX2). Both are runtime flags as well (flags.py: K31_DRAFTS_PLAIN=0 lifts the cap, for the 8-row closeness check); the
# drafter's one-conversation graphs for PLAIN drafts exist only for the start-up's value (draftfew.py).
SEG = os.environ.get("K31_DRAFTS_SEG", "0") not in ("", "0")
# K31_DRAFTS_HIST=1 (rows by confidence, stage 1; docs/rows-confidence.md): with one conversation decoding, a request that
# PLAIN caps (no tool result; with SEG, one that reasons) drafts the table's count (DSpark's 7: an 8-row step) while the last
# verified step the scheduler has seen of it was full: one conversation decoding, and every draft it verified kept
# (K31_DRAFTS_HIST_MIN=k: at least min(drafts, k)). Both of the scheduler's reads take it: vLLM's lookup (the drafter's
# count in the step being scheduled, so the next step's drafts) and the trim (this step's rows). Under async scheduling
# schedule(t) has seen the outputs up to step t-2 and schedule(t-1) up to t-3, so a step verifies 8 rows after two full
# steps in a row (t-3, t-2); when t-3 was full and t-2 was not, the drafter drafts 7 and the step is trimmed back to 5 rows.
# The count is fixed before any of the step's draws, from verified steps alone (round 24 section 3.3: the served
# distribution does not change), and both stations' schedulers see the same verified steps at the same schedule (as SEG's
# think block). Set at start-up (0 too: the runtime flag of the same name may turn it on), the scheduler's outputs are read
# for it; unset, nothing is installed. Its log line counts the one-conversation steps by rows and kept drafts, after a full
# step and not, and the drafter's steps at 7 that were trimmed.
# K31_DRAFTS_HIST=2: the same without the trim. vLLM's lookup asks for 7 after the last two seen steps were full (at
# schedule(t-1): t-4 and t-3), and the trim never cuts what the drafter made: 8 rows after t-4 and t-3 full, a step older,
# and no drafting at 7 that is thrown away (tools/rows/rowsreplay.py's histV2).
HIST_SET = "K31_DRAFTS_HIST" in os.environ
HIST = int(os.environ.get("K31_DRAFTS_HIST", "0") or 0)
HIST_MIN = int(os.environ.get("K31_DRAFTS_HIST_MIN", "0") or 0)
HIST_LOG = int(os.environ.get("K31_DRAFTS_HIST_LOG", "2000") or 0)   # (one-conversation steps between log lines; 0: none)
THINK_OPEN = (163587, 39964, 163589)                 # K3.1's <|open|>think<|sep|> (the generation prompt's last tokens)
THINK_CLOSE = (163588, 39964, 163589)                # <|close|>think<|sep|>
_AGENT: dict = {}                    # request id -> whether its prompt holds a tool result
_REASON: dict = {}                   # request id -> [output tokens read, whether its answer is inside the think block]
_HIST: dict = {}                     # request id -> its last verified step: [drafts verified, kept, one conversation,
                                     #   the step before it full]
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"text": None, "table": None}
# the history's counters: (rows, after a full step) -> kept drafts' counts; steps whose drafter drafted more than the
# rule then let the step verify ("trimmed"); the drafter's counts asked for one conversation by the rule
_HS: dict = {"n": 0, "kept": {}, "trimmed": 0, "asked": {}, "off": ""}


def table(v) -> list:
    """"4,3,2" -> [4, 3, 2]."""
    t = [int(x) for x in str(v).split(",") if x.strip()]
    if not t or min(t) < 1:
        raise ValueError(f"K31_DRAFTS_BY={v}: counts of at least 1")
    return t


def count(t: list, n: int) -> int:
    """The drafts per conversation with n conversations decoding."""
    return t[min(max(n, 1), len(t)) - 1]


def steps(t: list, most_reqs: int, most: int) -> list:
    """The decode steps that the table makes, as (conversations, rows of each): with n of them, 1 + its count, or fewer:
    where the drafts were made while another number of conversations decoded (trim), or one of them is near its last
    token. (Without any draft: not here.)"""
    return [(n, q) for n in range(1, most_reqs + 1) for q in range(2, 2 + min(most, count(t, n)))]


def skipped(r) -> bool:
    """Whether vLLM's scheduler leaves out this running request in the step it is about to make: under async scheduling,
    one whose step in flight already reaches its max_tokens (scheduler.py: "Avoid scheduling an extra step"). It is not
    one of the step's conversations, so the drafts table must not count it."""
    try:
        return r.num_output_placeholders > 0 and \
            r.num_computed_tokens + 2 - r.num_output_placeholders >= r.num_prompt_tokens + r.max_tokens
    except (AttributeError, TypeError):
        return False


def agent(r) -> bool:
    """Whether a request's prompt holds a tool result (cached by its id)."""
    rid = getattr(r, "request_id", None)
    v = _AGENT.get(rid)
    if v is None:
        from .toolmark import has_tool_result
        v = _AGENT[rid] = has_tool_result(getattr(r, "prompt_token_ids", None))
        if len(_AGENT) > 4096:
            _AGENT.clear()
    return v


def plain() -> int:
    """K31_DRAFTS_PLAIN now (the runtime flag, else the start-up's)."""
    return flags.num("K31_DRAFTS_PLAIN", PLAIN)


def seg() -> bool:
    """K31_DRAFTS_SEG now."""
    return flags.get("K31_DRAFTS_SEG", "1" if SEG else "0") not in ("", "0")


def reasoning(r) -> bool:
    """Whether a request's answer is inside K3.1's think block, by the tokens the scheduler has: its prompt ends with the
    block's opening (the generation prompt with thinking on) and no closing came since (the last of the two markers seen
    decides). Kept on the request (else by its id); each call reads only the tokens that came since the last one."""
    st = getattr(r, "_k31_reason", None)
    if st is None:
        rid = getattr(r, "request_id", None)
        st = _REASON.get(rid)
        if st is None:
            p = getattr(r, "prompt_token_ids", None)
            st = [0, p is not None and len(p) >= 3 and tuple(p[-3:]) == THINK_OPEN]
            try:
                r._k31_reason = st
            except AttributeError:
                if len(_REASON) > 4096:
                    _REASON.clear()
                _REASON[rid] = st
    out = getattr(r, "output_token_ids", None)
    n = len(out) if out is not None else 0
    if n > st[0]:
        w = list(out[max(0, st[0] - 2):n])           # (a marker may begin in the tokens read last time)
        for j in range(len(w) - 2):
            m = (w[j], w[j + 1], w[j + 2])
            if m == THINK_CLOSE:
                st[1] = False
            elif m == THINK_OPEN:
                st[1] = True
        st[0] = n
    return st[1]


def hist() -> int:
    """K31_DRAFTS_HIST now (installed at start-up only): 0 off, 1 the rule with the trim, 2 without it."""
    if not HIST_SET or _HS["off"]:
        return 0
    m = flags.num("K31_DRAFTS_HIST", HIST)
    return m if m in (1, 2) else 0


def segment() -> None:
    """K31_DRAFTS_HIST_TAG (a runtime flag, measurements only): when it changes, the counters so far are logged under the
    old tag and start again, so that a window reads each of its parts' steps apart (lc-a.sh's part rows)."""
    tag = flags.get("K31_DRAFTS_HIST_TAG", "")
    if tag != _HS.get("tag", ""):
        if _HS["n"] or _HS["trimmed"]:
            _LOG(f"K31_DRAFTS_HIST segment '{_HS.get('tag', '')}': " + hist_line())
        _HS.update(tag=tag, n=0, kept={}, trimmed=0, asked={})


def _hist_state(r):
    st = getattr(r, "_k31_hist", None)
    return st if st is not None else _HIST.get(getattr(r, "request_id", None))


def _full(st) -> bool:
    """Whether a recorded step [drafts, kept, alone, the step before full] was full: one conversation, every draft (or
    HIST_MIN) kept."""
    if st is None or not st[2] or st[0] <= 0:
        return False
    m = flags.num("K31_DRAFTS_HIST_MIN", HIST_MIN)
    return st[1] >= (st[0] if m <= 0 else min(st[0], m))


def last_full(r) -> bool:
    """Whether the last verified step of this request that the scheduler has seen was full."""
    return _full(_hist_state(r))


def last_two_full(r) -> bool:
    """Whether the last two verified steps of this request that the scheduler has seen were full."""
    st = _hist_state(r)
    return _full(st) and bool(st[3])


def capped(r) -> bool:
    """Whether PLAIN caps this one conversation's drafts (no tool result; with SEG, reasoning)."""
    return not agent(r) or (seg() and reasoning(r))


def lifted(r, for_trim: bool = False) -> bool:
    """Whether K31_DRAFTS_HIST lifts PLAIN's cap for this capped request now: mode 1 after a full last seen step (vLLM's
    lookup and the trim alike); mode 2 after two (the lookup), and the trim never cuts what the drafter made."""
    m = hist()
    if m == 1:
        return last_full(r)
    if m == 2:
        return for_trim or last_two_full(r)
    return False


def count_for(t: list, dec: list, for_trim: bool = False) -> int:
    """The step's count for these decoding requests: the table's; with one request, at most PLAIN for one without a tool
    result, and with SEG for one that is reasoning, unless K31_DRAFTS_HIST lifts the cap (for_trim: the trim's call)."""
    k = count(t, len(dec))
    p = plain()
    if p and len(dec) == 1 and capped(dec[0]) and not lifted(dec[0], for_trim):
        k = min(k, p)
    return k


def trim(running, t: list):
    """Every decoding request of `running` to one count of drafts; returns it (None: nothing decodes with drafts)."""
    dec = [r for r in running if not r.is_prefill_chunk and not skipped(r)]
    have = [len(r.spec_token_ids) for r in dec if len(r.spec_token_ids) > 0]
    if not have:
        return None
    k = min(count_for(t, dec, for_trim=True), *have)
    for r in dec:
        if len(r.spec_token_ids) > k:
            if len(dec) == 1 and HIST_SET:
                _HS["trimmed"] += 1
            r.spec_token_ids = r.spec_token_ids[:k]
    return k


def _outcome(so, mro, num_sampled: int = 1):
    """A finished step's ({request id: (drafts verified, drafts kept)}, how many requests it verified drafts of), from
    vLLM's scheduler output (scheduled_spec_decode_tokens) and the runner's (sampled_token_ids: kept + 1 a request);
    (None, n) when the runner's output has no sampled tokens."""
    spec = getattr(so, "scheduled_spec_decode_tokens", None) or {}
    if not spec:
        return {}, 0
    idx = getattr(mro, "req_id_to_index", None)
    tok = getattr(mro, "sampled_token_ids", None)
    if idx is None or tok is None:
        return None, len(spec)
    out = {}
    for rid, d in spec.items():
        i = idx.get(rid)
        if i is None or i >= len(tok):
            continue
        n = sum(1 for x in tok[i] if int(x) >= 0)        # (vLLM counts len(); a placeholder -1 would not count)
        if (n > 0 or num_sampled == 0) and len(d) > 0:      # (vLLM: kept = tokens - num_sampled_tokens_per_step)
            out[rid] = (len(d), min(max(n - num_sampled, 0), len(d)))
    return out, len(spec)


def note(requests, so, mro, num_sampled: int = 1) -> None:
    """K31_DRAFTS_HIST: a finished step's outcome kept on each of its requests (before vLLM's update_from_output)."""
    try:
        got, many = _outcome(so, mro, num_sampled)
    except (AttributeError, TypeError, KeyError, IndexError) as ex:
        got, many = None, 0
        why = f"{type(ex).__name__}: {ex}"
    else:
        why = "the runner's output has no sampled tokens"
    if got is None:
        if not _HS["off"]:
            _HS["off"] = why
            _LOG(f"WARNING K31_DRAFTS_HIST: off ({why}): one conversation drafts as without it")
        return
    alone = many == 1
    for rid, (d, k) in got.items():
        r = requests.get(rid) if hasattr(requests, "get") else None
        prev = _hist_state(r) if r is not None else _HIST.get(rid)
        pf = _full(prev)                                 # (the step before it, for mode 2 and the counters)
        st = [d, k, alone, pf]
        try:
            r._k31_hist = st
        except AttributeError:
            if len(_HIST) > 4096:
                _HIST.clear()
            _HIST[rid] = st
        if alone:
            key = (d + 1, pf)
            c = _HS["kept"].setdefault(key, [0] * (d + 1))
            c[k] += 1
            _HS["n"] += 1
            if HIST_LOG and _HS["n"] % HIST_LOG == 0:
                _LOG(f"K31_DRAFTS_HIST={hist()} '{_HS.get('tag', '')}': " + hist_line())


def hist_line() -> str:
    """The history's counters: one-conversation steps by rows and the step before (full or not), each with its steps by
    drafts kept (0, 1, ...); the drafter's counts asked for one conversation; the steps trimmed after drafting more."""
    parts = []
    for (rows, pf), c in sorted(_HS["kept"].items()):
        parts.append(f"{rows} rows after a {'full' if pf else 'not full'} step: {sum(c)} steps, kept 0-{len(c) - 1}: "
                     + " ".join(str(x) for x in c))
    asked = ", ".join(f"{k}: {v}" for k, v in sorted(_HS["asked"].items()))
    return (f"{_HS['n']} one-conversation steps; " + "; ".join(parts) +
            f"; the drafter asked for {asked or 'nothing'} by one-conversation schedules; {_HS['trimmed']} steps trimmed")


def _table():
    v = flags.get("K31_DRAFTS_BY", "")
    if v != _S["text"]:
        _S["text"] = v
        try:
            _S["table"] = table(v) if v.strip() else None
        except ValueError as ex:
            _LOG(f"{ex}: ignored")
        else:
            _LOG(f"K31_DRAFTS_BY: drafts with 1, 2, ... conversations decoding: {_S['table']}")
    return _S["table"]


def patch(module) -> None:
    """vllm.v1.core.sched.scheduler."""
    cls = getattr(module, "Scheduler", None)
    if cls is None or getattr(cls, "_k31_drafts", False):
        return
    orig = cls.schedule

    def schedule(self, *a, **kw):
        t = _table()
        if HIST_SET:
            segment()
        if t is not None:
            look = getattr(self, "dynamic_sd_lookup", None)
            if look is not None:                         # what vLLM takes for the steps' next drafts
                most = self.num_spec_tokens
                look = [0] + [min(most, count(t, n)) for n in range(1, len(look))]
                if plain() and len(look) > 1:            # (one conversation: its own count, K31_DRAFTS_PLAIN / _SEG / _HIST)
                    dec = [r for r in self.running if not r.is_prefill_chunk and not skipped(r)]
                    if len(dec) == 1:
                        look[1] = min(most, count_for(t, dec))
                        if HIST_SET:
                            _HS["asked"][look[1]] = _HS["asked"].get(look[1], 0) + 1
                    elif not dec:                        # (a step of prompts alone: an answer's first drafts are PLAIN's,
                        look[1] = min(most, plain())     #  so that no chat answer starts with an 8-row step)
                self.dynamic_sd_lookup = look
            trim(self.running, t)
        return orig(self, *a, **kw)
    cls.schedule = schedule
    if HIST_SET and hasattr(cls, "update_from_output"):  # K31_DRAFTS_HIST: each finished step's kept drafts, a request
        take = cls.update_from_output

        def update_from_output(self, *a, **kw):
            so = a[0] if a else kw.get("scheduler_output")
            mro = a[1] if len(a) > 1 else kw.get("model_runner_output")
            note(getattr(self, "requests", None) or {}, so, mro, int(getattr(self, "num_sampled_tokens_per_step", 1)))
            return take(self, *a, **kw)
        cls.update_from_output = update_from_output
        _LOG(f"K31_DRAFTS_HIST={HIST}{f' (K31_DRAFTS_HIST_MIN={HIST_MIN})' if HIST_MIN else ''}: one conversation that "
             f"K31_DRAFTS_PLAIN caps drafts the table's count after a full step (the scheduler's last seen; 2: after two, no "
             f"trim); the runtime flag of the same name switches it (0, 1, 2)")
    cls._k31_drafts = True
