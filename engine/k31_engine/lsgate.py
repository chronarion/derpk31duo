"""Requests admitted in whole groups, so that two engines in lockstep run the same batches (a measurement's stand-in for
the release's in-band admission; docs/release-architecture.md section 12).

A request's group: its id `k31gN-TAG-I` (the client's `request_id`: vLLM's engine id is then `chatcmpl-k31gN-TAG-I-xxxxxxxx`)
puts it in group TAG of N requests; with K31_LS_GATE=N (an environment or runtime flag, flags.py) every other request
is in one untagged group of N. A group is admitted in one scheduler step, its requests in the order of their ids, only
when nothing runs and all N of it wait (the first such group in order of arrival); until then its requests wait, as do
all gated requests while anything runs. Ungated requests are admitted as usual. Both engines get every request in the
same order (the mirror), so both admit the same group before the same forward: the first one after the last finished.
   tests/test_lsgate_cpu.py"""
import re
import sys

TAG = re.compile(r"^(?:chatcmpl-|cmpl-)?(k31g(\d+)-[^-]+)-")


def _size(flags) -> int:
    try:
        return int(flags.get("K31_LS_GATE", "0") or 0)
    except ValueError:
        return 0


def group(rid: str, untagged: int):
    """(group key, size) of a request id, None when it is not gated."""
    m = TAG.match(str(rid))
    if m:
        return m.group(1), int(m.group(2))
    return ("", untagged) if untagged > 0 else None


def admit(waiting: list, running: int, untagged: int):
    """(schedulable now, held) of the waiting requests (both in the order they wait)."""
    gates = [group(getattr(r, "request_id", r), untagged) for r in waiting]
    ok = [r for r, g in zip(waiting, gates) if g is None]
    if running:
        return ok, [r for r, g in zip(waiting, gates) if g is not None]
    for g in gates:
        if g is None:
            continue
        key, n = g
        members = [r for r, h in zip(waiting, gates) if h is not None and h[0] == key]
        if len(members) >= max(1, n):
            take = sorted(members, key=lambda r: str(getattr(r, "request_id", r)))[:max(1, n)]
            return ok + take, [r for r in waiting if r not in take and r not in ok]
    return ok, [r for r, g in zip(waiting, gates) if g is not None]


def patch(module, log=lambda m: sys.stderr.write(f"K31 {m}\n")) -> None:
    from . import flags
    cls = getattr(module, "Scheduler", None)
    if cls is None or getattr(cls, "_k31_gate", False):
        return
    orig, make = cls.schedule, module.create_request_queue

    def schedule(self, *a, **kw):
        w = self.waiting
        n = _size(flags)
        if not w or (n <= 0 and not any(TAG.match(str(r.request_id)) for r in w)):
            return orig(self, *a, **kw)
        reqs = list(w)
        take, held = admit(reqs, len(self.running), n)
        if not held and take == reqs:                  # (all of them, already in order)
            return orig(self, *a, **kw)
        q = make(self.policy)
        for r in take:
            q.add_request(r)
        self.waiting = q
        try:
            return orig(self, *a, **kw)
        finally:                                   # (what was not scheduled, then the held ones, in their order)
            for r in held:
                self.waiting.add_request(r)
            if take and not getattr(self, "_k31_gate_n", 0):
                log(f"K31_LS_GATE: {len(take)} requests admitted together ({take[0].request_id}...)")
            self._k31_gate_n = getattr(self, "_k31_gate_n", 0) + bool(take)
    cls.schedule = schedule
    cls._k31_gate = True
