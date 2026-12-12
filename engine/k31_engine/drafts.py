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


def trim(running, t: list):
    """Every decoding request of `running` to one count of drafts; returns it (None: nothing decodes with drafts)."""
    dec = [r for r in running if not r.is_prefill_chunk and not skipped(r)]
    have = [len(r.spec_token_ids) for r in dec if len(r.spec_token_ids) > 0]
    if not have:
        return None
    k = min(count(t, len(dec)), *have)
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
                self.dynamic_sd_lookup = [0] + [min(most, count(t, n)) for n in range(1, len(look))]
            trim(self.running, t)
        return orig(self, *a, **kw)
    cls.schedule = schedule
    cls._k31_drafts = True
