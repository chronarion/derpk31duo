"""K31_RES_PROMPT_PRICE's "last decision" signal, from vLLM's scheduler output alone (no GPU, no model state).

A prompt decision is its prompt's last when the forward it reads leaves fewer than K31_RES_PROMPT_ROWS rows of that
prompt: the rest (a short piece, the rows after the last 64-token boundary) is read without a prompt decision, so the
swaps decided there are what the answer's rows find. owner.Plan keeps the rounds of one swap a layer for that decision
(the price order would trade the answer's experts for prompt rows). Both stations schedule the same requests in the same
forwards (the lockstep), so both compute the same flag; the plan's word shows any difference at the next exchange.

PromptEnds(rows).update(scheduler_output) -> bool, once per forward, before the residency's tick:
  - a new request (scheduled_new_reqs) brings its prompt's length (len(prompt_token_ids)) and its computed tokens (the
    prefix-cache hit); a running one (scheduled_cached_reqs) its computed tokens, the length remembered from its first
    piece;
  - the flag is set when a request reads `rows` or more in this forward (a piece that decides) and fewer than `rows` of
    its prompt are left after it; a request whose length is unknown (resumed after preemption without its first piece
    seen) counts as last: the rule kept for the answer is the safe side;
  - finished requests are forgotten.
"""


class PromptEnds:
    def __init__(self, rows: int):
        self.rows = int(rows)
        self.n = {}                                  # request id -> prompt tokens
        self.n_last = self.n_unknown = 0

    def update(self, so) -> bool:
        comp = {}
        for r in getattr(so, "scheduled_new_reqs", None) or ():
            ids = getattr(r, "prompt_token_ids", None)
            if ids is not None:
                self.n[r.req_id] = len(ids)
            comp[r.req_id] = int(getattr(r, "num_computed_tokens", 0) or 0)
        cached = getattr(so, "scheduled_cached_reqs", None)
        if cached is not None:
            for rid, c in zip(getattr(cached, "req_ids", None) or (), getattr(cached, "num_computed_tokens", None) or ()):
                comp[rid] = int(c)
        last = False
        nst = getattr(so, "num_scheduled_tokens", None) or {}
        for rid, k in (nst.items() if isinstance(nst, dict) else ()):
            k = int(k)
            if k < self.rows:                        # (not a piece that decides)
                continue
            n = self.n.get(rid)
            if n is None:
                self.n_unknown += 1
                last = True
            elif n - (comp.get(rid, 0) + k) < self.rows:
                last = True
        for rid in getattr(so, "finished_req_ids", None) or ():
            self.n.pop(rid, None)
        self.n_last += int(last)
        return last
