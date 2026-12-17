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
THINK_OPEN = (163587, 39964, 163589)                 # K3.1's <|open|>think<|sep|> (the generation prompt's last tokens)
THINK_CLOSE = (163588, 39964, 163589)                # <|close|>think<|sep|>
_AGENT: dict = {}                    # request id -> whether its prompt holds a tool result
_REASON: dict = {}                   # request id -> [output tokens read, whether its answer is inside the think block]
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"text": None, "table": None}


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


def count_for(t: list, dec: list) -> int:
    """The step's count for these decoding requests: the table's; with one request, at most PLAIN for one without a tool
    result, and with SEG for one that is reasoning."""
    k = count(t, len(dec))
    p = plain()
    if p and len(dec) == 1 and (not agent(dec[0]) or (seg() and reasoning(dec[0]))):
        k = min(k, p)
    return k


def trim(running, t: list):
    """Every decoding request of `running` to one count of drafts; returns it (None: nothing decodes with drafts)."""
    dec = [r for r in running if not r.is_prefill_chunk and not skipped(r)]
    have = [len(r.spec_token_ids) for r in dec if len(r.spec_token_ids) > 0]
    if not have:
        return None
    k = min(count_for(t, dec), *have)
    for r in dec:
        if len(r.spec_token_ids) > k:
            r.spec_token_ids = r.spec_token_ids[:k]
    return k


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
        if t is not None:
            look = getattr(self, "dynamic_sd_lookup", None)
            if look is not None:                         # what vLLM takes for the steps' next drafts
                most = self.num_spec_tokens
                look = [0] + [min(most, count(t, n)) for n in range(1, len(look))]
                if plain() and len(look) > 1:            # (one conversation: its own count, K31_DRAFTS_PLAIN / _SEG)
                    dec = [r for r in self.running if not r.is_prefill_chunk and not skipped(r)]
                    if len(dec) == 1:
                        look[1] = min(most, count_for(t, dec))
                    elif not dec:                        # (a step of prompts alone: an answer's first drafts are PLAIN's,
                        look[1] = min(most, plain())     #  so that no chat answer starts with an 8-row step)
                self.dynamic_sd_lookup = look
            trim(self.running, t)
        return orig(self, *a, **kw)
    cls.schedule = schedule
    cls._k31_drafts = True
