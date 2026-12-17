"""The simulation's executor (duo/sim): stands in for the GPU under vLLM's real API server, engine core and scheduler.
A forward takes as long as it is told to (SIM_MS a decode step, SIM_PROMPT_MS + SIM_PROMPT_US a token for a prompt
step) and gives made-up tokens, the same on both stations for the same request and seed; a decode step accepts 1-5.

With K31_DUO_MODES=1 and K31_LS_ADMIT=1 it runs the lockstep's bookkeeping as the engine does (k31_engine/duomode.py's
Machine and control port, lsadmit.py in vLLM's scheduler): every LOCK forward's number, control byte and batch go to the
other station over UDP (SIM_PEER), and the forward completes only when the other's have come, or the bound is over (the
lockstep is broken: duomode.py's watch). A batch that differs from the other station's counts as an input mismatch, as
on the GPU."""
import hashlib
import json
import os
import queue
import re
import socket
import sys
import threading
import time
from concurrent.futures import Future

import torch
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes

MS = float(os.environ.get("SIM_MS", "20")) / 1e3
PMS = float(os.environ.get("SIM_PROMPT_MS", "150")) / 1e3
PUS = float(os.environ.get("SIM_PROMPT_US", "100")) / 1e6
BLOCK = int(os.environ.get("SIM_BLOCK", "256"))
JITTER = float(os.environ.get("SIM_JITTER_MS", "2")) / 1e3      # this station's own variation per forward
LOG = lambda m: sys.stderr.write(f"SIM {m}\n")                                                  # noqa: E731
RID = re.compile(r"(k31c\d+-[0-9a-f]{12}|k31h-[0-9a-f]{12})")


class _Event:
    def __init__(self, fn):
        self.fn = fn

    def synchronize(self):
        self.fn()

    wait = synchronize


def parse_link_fails(spec: str) -> set:
    """Parse comma-separated pairwise link specs (e.g. 'A-B' or 'A-B,C-A') into unordered role pairs."""
    out = set()
    for item in (spec or "").split(","):
        parts = [p.strip() for p in item.split("-") if p.strip()]
        if len(parts) == 2 and parts[0] != parts[1]:
            out.add(frozenset(parts))
    return out


class FakeLS:
    """What duomode.py and lsadmit.py use of lockstep.LockStep (N >= 2 simulated stations over UDP)."""

    def __init__(self, role: str):
        self.role, self.serving = role, True
        self.seq = torch.zeros(1, dtype=torch.int64)
        self.status = torch.zeros(16, dtype=torch.int32)
        self.ctl = 0
        self.link_file = os.environ.get("SIM_LINK_FILE", "")
        self.link_fail_env = os.environ.get("SIM_LINK_FAIL", "")
        raw_peers = os.environ.get("SIM_PEERS", "") or os.environ["SIM_PEER"]
        self.peers = [(h.strip(), int(p.strip())) for item in raw_peers.split(",") if item.strip()
                      for h, p in (item.rsplit(":", 1),)]
        raw_roles = os.environ.get("SIM_PEER_ROLES", "")
        if raw_roles.strip():
            self.peer_roles = [x.strip() for x in raw_roles.split(",") if x.strip()]
        elif len(self.peers) == 1:
            self.peer_roles = ["B" if role == "A" else "A"]
        else:
            self.peer_roles = [f"P{i}" for i in range(len(self.peers))]
        self.peer_idx = {r: i for i, r in enumerate(self.peer_roles)}
        self.peers_recv = {}                   # forward -> {peer_idx: (control byte, batch signature)}
        self.peer = {}                         # forward -> (control byte, batch signature) of peer 0 (N = 2 compat)
        self.mine = {}
        self.checked = set()
        self.cond = threading.Condition()
        self.to = self.peers[0]
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", int(os.environ["SIM_PORT"])))
        self.out = queue.Queue()
        threading.Thread(target=self._recv, daemon=True).start()
        threading.Thread(target=self._send, daemon=True).start()

    def _dropped_links(self) -> set:
        """Pairwise links currently cut (from SIM_LINK_FILE when configured, else SIM_LINK_FAIL)."""
        if self.link_file:
            if not os.path.exists(self.link_file):
                return set()
            try:
                with open(self.link_file) as f:
                    text = f.read().strip()
            except OSError:
                return set()
            return parse_link_fails(text or self.link_fail_env or "A-B")
        return parse_link_fails(self.link_fail_env)

    def _send(self):
        """This station's messages leave when its own share of the forward is done (a station that dies before: lost)."""
        while True:
            item = self.out.get()
            if item is None:
                break
            at, msg = item
            time.sleep(max(0.0, at - time.monotonic()))
            dropped = self._dropped_links()
            for peer_role, to in zip(self.peer_roles, self.peers):
                if frozenset((self.role, peer_role)) in dropped:
                    continue
                try:
                    self.sock.sendto(msg, to)
                except OSError:
                    break

    def _recv(self):
        while True:
            try:
                raw = self.sock.recv(65536)
            except OSError:
                break
            d = json.loads(raw)
            sender = d.get("r")
            if sender and frozenset((self.role, sender)) in self._dropped_links():
                continue
            with self.cond:
                idx = self.peer_idx.get(sender, 0)
                s = d["s"]
                self.peers_recv.setdefault(s, {})[idx] = (d["b"], d["sig"])
                if idx == 0:
                    self.peer[s] = (d["b"], d["sig"])
                self._match(s)
                self.cond.notify_all()

    def close(self):
        self.out.put(None)
        try:
            self.sock.close()
        except OSError:
            pass

    def _match(self, s):
        if s not in self.mine:
            return
        for idx, (_b, sig) in self.peers_recv.get(s, {}).items():
            if (s, idx) in self.checked:
                continue
            self.checked.add((s, idx))
            if sig != self.mine[s]:
                if int(self.status[1]) == 0:
                    self.status[7] = (s * 256 + 1) & 0x7FFFFFFF
                    who = self.peer_roles[idx] if idx < len(self.peer_roles) else str(idx)
                    LOG(f"forward {s}: this station's batch {self.mine[s]}, station {who}'s {sig}")
                self.status[1] += 1

    def send(self, s, sig, at):
        with self.cond:
            self.mine[s] = sig
            self.out.put((at, json.dumps({"r": self.role, "s": s, "b": self.ctl, "sig": sig}).encode()))
            self._match(s)

    def wait(self, s, until) -> bool:
        want = len(self.peers)
        with self.cond:
            while len(self.peers_recv.get(s, ())) < want:
                t = until - time.monotonic()
                if t <= 0:
                    return False
                self.cond.wait(t)
            return True

    def set_ctl(self, bits, mask=0xFF):
        self.ctl = ((self.ctl & ~mask) | (bits & mask)) & 0xFF

    def set_last(self, on):
        self.set_ctl(0x80 if on else 0, 0x80)

    def peer_byte(self, f):
        v = self.peers_recv.get(int(f), {}).get(0)
        return None if v is None else v[0]

    def peer_bytes(self, f):
        rec = self.peers_recv.get(int(f), {})
        return tuple(rec[i][0] if i in rec else None for i in range(len(self.peers)))


class Req:
    def __init__(self, data):
        toks = data.prefill_token_ids or data.prompt_token_ids
        self.total = len(toks)
        self.left = self.total - data.num_computed_tokens       # prompt rows still to run
        self.out = self.total - len(data.prompt_token_ids)      # tokens generated so far
        sp = data.sampling_params
        self.seed = int(hashlib.sha256(f"{sp.seed}:{data.prompt_token_ids[-64:]}".encode()).hexdigest()[:12], 16)
        self.grammar = getattr(sp, "structured_outputs", None) is not None

    def rnd(self, i, n):
        return int(hashlib.sha256(f"{self.seed}:{i}".encode()).hexdigest()[:8], 16) % n


class SimExecutor(Executor):
    def _init_executor(self):
        self.reqs = {}
        self.ready = 0.0                                        # when the last forward launched will be done
        self.pend = None
        self.n = 0
        from vllm.tokenizers import get_tokenizer
        tok = get_tokenizer(self.model_config.tokenizer, trust_remote_code=True,
                            tokenizer_mode=self.model_config.tokenizer_mode)
        self.words = [tok.encode(f" {w}")[-1] for w in ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda "
                                                        "mu nu xi omicron pi rho sigma tau upsilon phi chi psi").split()]
        self.end_think = None
        for t in ("</think>", "<|/think|>"):
            x = tok.encode(t)
            if len(x) == 1:
                self.end_think = x[0]
        self.eos = tok.eos_token_id
        self.duo = None
        if os.environ.get("K31_LS_ADMIT") == "1":
            import vllm.v1.core.sched.scheduler as S
            import vllm.v1.engine.core as C
            from k31_engine import duomode, lsadmit
            from k31_engine import drafts
            if drafts.ON:                      # (as hook.py's _patch_scheduler: the drafts' trim innermost, then the
                drafts.patch(S)                # admission around it; without it the simulation's steps are not the GPU's)
            fls = FakeLS(os.environ["SIM_ROLE"])
            lsadmit.patch(S, LOG, n_ranks=1 + len(fls.peers))
            lsadmit.patch_core(C)
            self.dm = duomode
            self.duo = d = duomode.DUO
            d.ls = fls
            d.cur = duomode.HOME
            d.ls.status[10] = d.hold_ms
            if duomode.CTL:
                d._control(duomode.CTL)
        LOG(f"executor: eos {self.eos}, end of thinking {self.end_think}, duo {self.duo is not None}")

    # ------------------------------------------------------------------------------------------- start-up
    def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False, **_):
        m = method if isinstance(method, str) else getattr(method, "__name__", str(method))
        r = None
        if m == "get_kv_cache_spec":
            r = {"layers.0": FullAttentionSpec(block_size=BLOCK, num_kv_heads=8, head_size=64, dtype=torch.float16)}
        elif m == "get_supported_kv_cache_layouts":
            r = ["LBNHC"]
        elif m == "get_supported_tasks":
            r = ("generate",)
        elif m == "determine_available_memory":
            r = int(os.environ.get("SIM_KV_BYTES", str(2048 * 150_000)))      # (2 KB a token)
        elif m == "compile_or_warm_up_model":
            r = CompilationTimes(language_model=0.0, encoder=0.0)
        if non_block:
            f = Future()
            f.set_result([r])
            return f
        return [r]

    def check_health(self):
        return

    def shutdown(self):
        if self.__dict__.get("rec"):
            self._write_rec()

    def take_draft_token_ids(self):
        return None

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True

    # ------------------------------------------------------------------------------------------- a step
    def execute_model(self, so, non_block=False):
        n = so.total_num_scheduled_tokens
        for rid in so.finished_req_ids:
            self.reqs.pop(rid, None)
        if n <= 0:
            return self._done(ModelRunnerOutput([], {}), non_block)
        if self.duo is not None:
            self.duo.before_forward(so)
        for d in so.scheduled_new_reqs:
            self.reqs[d.req_id] = Req(d)
        rows, prompt, out, starts = [], 0, [], []
        spec = getattr(so, "scheduled_spec_decode_tokens", None) or {}
        for rid, k in so.num_scheduled_tokens.items():
            r = self.reqs[rid]
            m = RID.search(rid)
            rows.append((m.group(1) if m else rid, k, r.out, r.left))
            if r.left > 0:
                starts.append((min(k, r.left), r.total - r.left))
                prompt += k
                r.left -= min(k, r.left)
                out.append(self._tokens(r, 1) if r.left == 0 else [])
            else:
                out.append(self._tokens(r, 1 + r.rnd(1000003 + r.out, 1 + len(spec.get(rid, ())))))
        ids = list(so.num_scheduled_tokens)
        if not prompt:                           # (the shapes of the decode steps: conversations x rows each)
            ks = sorted(k for _r, k, *_x in rows)
            sh = self.__dict__.setdefault("shapes", {})
            key = f"{len(ks)} x {ks[0]}" if ks[0] == ks[-1] else f"mixed {ks}"
            sh[key] = sh.get(key, 0) + 1
            if self.n % 1000 == 0:
                print(f"SIM decode steps: {dict(sorted(sh.items(), key=lambda x: -x[1]))}", file=sys.stderr, flush=True)
        self._record(rows, prompt, starts)
        dur = (PMS + PUS * prompt if prompt else MS) + JITTER * ((self.n * 7919) % 100) / 100
        self.n += 1
        now = time.monotonic()
        self.ready = max(now, self.ready) + dur
        fw = {"ready": self.ready, "ids": ids, "out": out, "lock": None, "prompt": prompt > 0}
        if self.duo is not None and self.duo.cur == self.dm.LOCK:
            s = self.duo.m.seq
            fw["lock"] = s
            self.duo.ls.send(s, hashlib.sha256(repr(rows).encode()).hexdigest()[:12] if len(rows) > 3 else repr(rows),
                             self.ready)
            self.duo.ends.append((s, _Event(lambda: self._complete(fw))))
        elif self.duo is not None:
            self.duo.ls.seq += 0
        if self.duo is not None:
            self.duo.last_t = time.time()
        self.pend = fw
        return self._done(None, non_block)

    def _record(self, rows, prompt, starts):
        """SIM_SHAPES=1 (default): every step's shape, by mode (LOCK / HOME), with the forward it was first seen at, logged
        at first sight and written to SIM_OUT/shapes-ROLE.json every 200 steps: decode steps as "n x rows" or "mixed
        [...]" and whether the drafts table makes them (drafts.steps: a FULL graph on the GPU), prompt steps by their
        rows (a piece of at most 40 rows runs the piecewise graphs) and whether such a small piece starts past 2,048
        tokens of context (the decode path's kernels on a prompt's rows at long context)."""
        if os.environ.get("SIM_SHAPES", "1") != "1":
            return
        rec = self.__dict__.setdefault("rec", {"decode": {}, "prompt": {}, "small_late": {}, "first": {}})
        mode = "LOCK" if self.duo is not None and self.duo.cur == self.dm.LOCK else "HOME"
        if not prompt:
            ks = sorted(k for _r, k, *_x in rows)
            key = f"{len(ks)} x {ks[0]}" if ks[0] == ks[-1] else f"mixed {ks}"
            tab = self.__dict__.get("tab")
            if tab is None:
                by = os.environ.get("K31_DRAFTS_BY", "")
                if by.strip():
                    from k31_engine import drafts
                    tab = self.tab = set(drafts.steps(drafts.table(by), 8, int(self.vllm_config.num_speculative_tokens or 0)))
                else:
                    tab = self.tab = set()
            inside = ks[0] == ks[-1] and ((len(ks), ks[0]) in tab or ks[0] == 1)
            key = f"{mode} {key}{'' if inside else ' (outside the table)'}"
            box = rec["decode"]
        else:
            n = sum(k for _r, k, _o, left in rows if left > 0)
            reqs = sum(1 for _r, _k, _o, left in rows if left > 0)
            key = f"{mode} {n} rows, {reqs} request(s)" if n <= 64 else f"{mode} {'<=4096' if n <= 4096 else '<=8192'} rows, {reqs} request(s)"
            box = rec["prompt"]
            for k, at in starts:
                if k <= 40 and at > 2048:
                    kk = f"{mode} {k} rows from token {at}"
                    rec["small_late"][kk] = rec["small_late"].get(kk, 0) + 1
        box[key] = box.get(key, 0) + 1
        if key not in rec["first"]:
            rec["first"][key] = self.n
            LOG(f"shape first seen at step {self.n}: {key}")
        if self.n % 50 == 0:
            self._write_rec()

    def _write_rec(self):
        try:
            role = os.environ.get("SIM_ROLE", "x")
            path = os.path.join(os.environ.get("SIM_OUT", "/out"), f"shapes-{role}.json")
            with open(path + ".tmp", "w") as f:
                json.dump(self.rec, f, indent=1, sort_keys=True)
            os.replace(path + ".tmp", path)
        except OSError:
            pass

    def _tokens(self, r, k):
        t = []
        for _ in range(k):
            i = r.out
            if self.end_think is not None and i == 8:
                t.append(self.end_think)
            else:
                t.append(self.words[r.rnd(i, len(self.words))])
            r.out += 1
        return t

    def _complete(self, fw):
        """Until the forward is done: its own time, then (LOCK) the other station's message or the bound."""
        if fw.get("done"):
            return
        t = fw["ready"] - time.monotonic()
        if t > 0:
            time.sleep(t)
        if fw["lock"] is not None:
            ls = self.duo.ls
            b = float(os.environ.get("SIM_LS_MS" if not fw["prompt"] else "SIM_EAGER_MS", "1000")) / 1e3
            b = max(b, int(ls.status[10]) / 1e3)
            if not ls.wait(fw["lock"], fw["ready"] + b):
                ls.status[0] += 1
                ls.status[9] = fw["lock"] & 0x7FFFFFFF
                self.ready = time.monotonic()
        fw["done"] = True

    def sample_tokens(self, grammar_output, non_block=False):
        fw, self.pend = self.pend, None
        if fw is None:
            return self._done(None, non_block)
        if grammar_output is not None:
            self._grammar(fw, grammar_output)
        out = ModelRunnerOutput(fw["ids"], {x: i for i, x in enumerate(fw["ids"])}, sampled_token_ids=fw["out"])
        f = _Out(self, fw, out)
        return f if non_block else f.result()

    def _grammar(self, fw, g):
        """One token that the request's grammar allows, instead of the made-up ones."""
        import numpy as np
        stride = 1 + int(self.vllm_config.num_speculative_tokens or 0)
        for k, rid in enumerate(g.structured_output_request_ids):
            i = fw["ids"].index(rid)
            row = np.asarray(g.grammar_bitmask[k * stride])
            if not fw["out"][i] or bool((row == -1).all()):    # (nothing sampled, or no constraint yet)
                continue
            ok = np.unpackbits(row.astype(np.int32).view(np.uint8), bitorder="little").nonzero()[0]
            r = self.reqs[rid]
            r.out -= len(fw["out"][i]) - 1
            fw["out"][i] = [int(ok[r.rnd(r.out, len(ok))])]

    @staticmethod
    def _done(x, non_block):
        if not non_block:
            return x
        f = Future()
        f.set_result(x)
        return f


class _Out(Future):
    def __init__(self, ex, fw, out):
        super().__init__()
        self.ex, self.fw, self.out = ex, fw, out

    def result(self, timeout=None):
        if not super().done():
            self.ex._complete(self.fw)
            self.set_result(self.out)
        return super().result()
