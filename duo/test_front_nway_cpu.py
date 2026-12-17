"""N = 3 front + 3-station lockstep & failover simulator, CPU only (needs aiohttp, numpy, PIL; no GPU/vLLM):
  1. 3-station Front (A, B, C): startup & warm-up holdback, identical epochs, broadcast of sequenced commands/seeds/
     aborts/stops/400-refusals, lockstep equivalence across all 3 copies (catching divergence on B or on C), linked
     image fetched once and delivered identically to A/B/C, concurrency cap, tuple "to", pick() rotation (N=2, N=3),
     CLI --homes/--roles validation, both-down GET fallback.
  2. Mismatch recovery: all 3 engines leave LOCK -> HOMES -> new request waits at gate() -> all 3 re-enter LOCK;
     mismatch followed by loss of A keeps A's active read stream open while closing B and C.
  3. Non-primary failover: C dies mid-answer -> A finishes uninterrupted with diverging HOME tokens, B's duplicate copy
     closed promptly, A & B receive /home -> HOMES-AB -> immediate load-balanced serving across A & B.
  4. Single-splice failover with diverging HOME:
     - A dies mid-stream & mid-non-stream -> clean splice A -> B, C's duplicate copy closed promptly, intact LOCK prefix
       + B's HOME continuation (never mixed with C).
     - A dies -> spliced to B -> then B dies -> clean error (NEVER silent HTTP 200 stitched with diverged C), then
       SOLO-C serves new requests.
  5. 3-way UDP lockstep + lsadmit.Admission(3) + owner.Owners(n_ranks=3) + owner.Plan end-to-end coherence, timeout
     detection, and single-cable (A-B) failure in the 3-station triangle.
  6. duo/status.py rendering of 3-station /duo/health states (LOCK, HOMES-AB, SOLO-C, DOWN).
   python3 -I duo/test_front_nway_cpu.py      ("FRONT NWAY: ALL PASS")"""
import asyncio
import base64
import io
import json
import os
import queue
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types

import aiohttp
from aiohttp import web
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "engine"))
import front as F  # noqa: E402
from k31_engine import lsadmit, owner as O  # noqa: E402

fails = 0


def check(name, cond, info=""):
    global fails
    fails += not cond
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)


def words(d: dict) -> list:
    rng = random.Random(f"{d.get('seed')}{json.dumps(d['messages'])}")
    return [f"w{rng.randint(0, 999)} " for _ in range(d.get("max_tokens", 60))]


class Engine:
    def __init__(self, name):
        self.name = name
        self.mode, self.seq = "HOME", 5
        self.reqs = []
        self.cmds = []
        self.aborted = set()
        self.dead = False
        self.health_down = False
        self.running = 0
        self.peak = 0
        self.slow = 0.004
        self.warm_ms = 60000
        self.unfinished = 0
        self.graces = []
        self.homes = 0
        self.wrong = set()
        self.closed = set()
        self.finished = set()
        self.written = {}
        self.epoch = None

    async def start(self, port):
        app = web.Application(client_max_size=1 << 30)
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/state", self.state)
        for p in ("/epoch", "/home", "/cmd", "/grace"):
            app.router.add_post(p, self.control)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", port)
        await self.site.start()

    async def kill(self):
        self.dead = True
        await self.runner.cleanup()

    async def health(self, _r):
        return web.Response(status=503 if (self.dead or self.health_down) else 200)

    async def models(self, _r):
        return web.json_response({"station": self.name})

    async def state(self, _r):
        return web.json_response({"mode": self.mode, "seq": self.seq, "epoch_pending": None,
                                  "warm_ms": self.warm_ms, "admit": {"requests": self.unfinished}})

    async def control(self, r):
        d = await r.json()
        if r.path == "/epoch":
            self.mode = "LOCK"
            self.epoch = d
        elif r.path == "/home":
            self.mode = "HOME"
            self.homes += 1
        elif r.path == "/grace":
            self.warm_ms = d["ms"]
            self.graces.append((len(self.reqs), d["ms"]))
        else:
            self.cmds.append(d)
            if "abort" in d:
                self.aborted.add(d["abort"])
        return web.json_response({"ok": True})

    async def chat(self, r):
        d = await r.json()
        rid = d.get("request_id", "home")
        self.reqs.append((rid, d.get("seed"), d))
        content = d["messages"][0]["content"]
        if isinstance(content, str) and content.startswith("bad"):
            return web.json_response({"error": "bad"}, status=400)
        ws = words(d)
        if isinstance(content, str) and content in self.wrong:
            ws[-1] = f"wrong-{self.name} "
        locked = self.mode == "LOCK"
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            if not d.get("stream"):
                out_ws = []
                for i, w in enumerate(ws):
                    if self.dead:
                        r.transport.abort()
                        return web.Response(status=500)
                    if r.transport is None or r.transport.is_closing():
                        self.closed.add(rid)
                        return web.Response(status=499)
                    if locked and self.mode == "HOME":       # this station is on its own from here
                        w = f"h{self.name}{i:02d} "
                    out_ws.append(w)
                    self.written[rid] = i + 1
                    await asyncio.sleep(self.slow)
                self.finished.add(rid)
                return web.json_response({"id": rid, "choices": [{"index": 0, "message": {"role": "assistant",
                                         "content": "".join(out_ws)}, "finish_reason": "length"}]})
            out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await out.prepare(r)
            for i, w in enumerate(ws):
                if self.dead:
                    r.transport.abort()
                    return out
                if rid in self.aborted and not hasattr(self, "_stop" + rid):
                    setattr(self, "_stop" + rid, i + 3)
                if getattr(self, "_stop" + rid, 1 << 30) <= i:
                    break
                if locked and self.mode == "HOME":           # this station is on its own from here
                    w = f"h{self.name}{i:02d} "
                ev = {"id": f"chatcmpl-{rid}", "object": "chat.completion.chunk", "created": 1, "model": "k",
                      "choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}]}
                try:
                    await out.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                except (ConnectionError, RuntimeError):
                    self.closed.add(rid)
                    return out
                self.written[rid] = i + 1
                await asyncio.sleep(self.slow)
            fin = {"id": f"chatcmpl-{rid}", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            try:
                await out.write(b"data: " + json.dumps(fin).encode() + b"\n\n")
                await out.write(b"data: [DONE]\n\n")
                await out.write_eof()
            except (ConnectionError, RuntimeError):
                self.closed.add(rid)
                return out
            self.finished.add(rid)
            return out
        finally:
            self.running -= 1


def coherent_home_text(text: str, base_ws: list, home_role: str) -> bool:
    """True iff `text` is a prefix of `base_ws` (from LOCK) followed by `h<home_role><ii> ` (after entering HOME),
    with exact token count, no missing/duplicated indices, and no tokens from any other station."""
    toks = [t + " " for t in text.split(" ") if t]
    if len(toks) != len(base_ws):
        return False
    switched = False
    for i, tok in enumerate(toks):
        if not switched:
            if tok == base_ws[i]:
                continue
            if tok == f"h{home_role}{i:02d} ":
                switched = True
                continue
            return False
        if tok != f"h{home_role}{i:02d} ":
            return False
    return True


async def ask(sess, url, d, stop_after=None):
    async with sess.post(url + "/v1/chat/completions", json=d) as r:
        if not d.get("stream"):
            j = await r.json()
            m = (j.get("choices") or [{}])[0].get("message") or {}
            return r.status, m.get("content"), (j.get("choices") or [{}])[0].get("finish_reason"), j
        text, fin, evs = "", None, []
        async for line in r.content:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            evs.append(ev)
            for c in ev.get("choices") or []:
                text += c["delta"].get("content") or ""
                fin = c.get("finish_reason") or fin
            if stop_after is not None and len(evs) >= stop_after:
                r.close()
                break
        return r.status, text, fin, evs


async def start_cluster(base_port: int, warm: bool = False):
    engs = {s: Engine(s) for s in "ABC"}
    ports = {"A": base_port + 1, "B": base_port + 2, "C": base_port + 3}
    for s, e in engs.items():
        if not warm:
            e.warm_ms = 0
        await e.start(ports[s])
    urls = [f"http://127.0.0.1:{ports[s]}" for s in "ABC"]
    f = F.Front(engines=urls, ctls=urls, max_seqs=4, warm=warm)
    f.sess = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))
    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", f.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", base_port).start()
    w = asyncio.ensure_future(f.watch())
    return engs, f, runner, w, f"http://127.0.0.1:{base_port}"


async def stop_cluster(engs, f, runner, w):
    w.cancel()
    await f.sess.close()
    await runner.cleanup()
    for e in engs.values():
        if not e.dead:
            await e.kill()


def test_udp_nway_sim():
    """3-way UDP lockstep exchange + lsadmit.Admission(3) + owner.Owners(3) + owner.Plan (FakeLS wire protocol)."""
    ports = {}
    socks = {}
    for r in "ABC":
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sk.bind(("127.0.0.1", 0))
        ports[r] = sk.getsockname()[1]
        socks[r] = sk

    layers = list(range(1, 13))
    rng0 = np.random.default_rng(31)
    order = [rng0.permutation(O.E).tolist() for _ in layers]
    slots = np.full(len(layers), 24)
    table = O.decay_table(16)

    class UdpStation:
        def __init__(self, role):
            self.role = role
            self.rank = ord(role) - ord("A")
            self.peer_roles = [x for x in "ABC" if x != role]
            self.peer_idx = {r: i for i, r in enumerate(self.peer_roles)}
            self.peers = [("127.0.0.1", ports[r]) for r in self.peer_roles]
            self.sock = socks[role]
            self.sock.settimeout(0.5)
            self.adm = lsadmit.Admission(n_ranks=3)
            self.own = O.Owners(layers, n_ranks=3)
            self.plan = O.Plan(self.own, O.plan_start(self.own, order, slots), 0.1, P=3, D=3, max_pending=16)
            self.score = np.zeros((len(layers), O.E), dtype=np.int64)
            self.recv = {}
            self.mine = {}
            self.mismatches = 0
            self.cond = threading.Condition()
            self.stop = False
            self.q = queue.Queue()
            self.t_rx = threading.Thread(target=self._rx, daemon=True)
            self.t_tx = threading.Thread(target=self._tx, daemon=True)
            self.t_rx.start()
            self.t_tx.start()

        def _tx(self):
            while not self.stop:
                try:
                    delay, payload = self.q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if delay > 0:
                    time.sleep(delay)
                for to in self.peers:
                    self.sock.sendto(payload, to)

        def _rx(self):
            while not self.stop:
                try:
                    raw = self.sock.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    break
                d = json.loads(raw)
                with self.cond:
                    idx = self.peer_idx[d["r"]]
                    s = d["s"]
                    self.recv.setdefault(s, {})[idx] = (d["b"], d["sig"])
                    if s in self.mine and d["sig"] != self.mine[s]:
                        self.mismatches += 1
                    self.cond.notify_all()

        def send(self, f, ctl, sig, delay):
            with self.cond:
                self.mine[f] = sig
                for _i, (_b, psig) in self.recv.get(f, {}).items():
                    if psig != sig:
                        self.mismatches += 1
            self.q.put((delay, json.dumps({"r": self.role, "s": f, "b": ctl, "sig": sig}).encode()))

        def wait(self, f, timeout=2.0):
            end = time.monotonic() + timeout
            with self.cond:
                while len(self.recv.get(f, ())) < len(self.peers):
                    rem = end - time.monotonic()
                    if rem <= 0:
                        return False
                    self.cond.wait(rem)
                return True

        def peer_bytes(self, f):
            rec = self.recv.get(f, {})
            return tuple(rec[i][0] if i in rec else None for i in range(len(self.peers)))

        def close(self):
            self.stop = True
            self.sock.close()

    sts = [UdpStation(r) for r in "ABC"]
    applied = {r: [] for r in "ABC"}
    plan_hashes = {r: [] for r in "ABC"}
    rng = np.random.default_rng(77)
    all_ok = True
    try:
        for f in range(1, 25):
            # Asymmetric command arrival across A, B, C
            for st, lim in zip(sts, (min(40, f * 3), min(40, f * 2), min(40, max(0, (f - 2) * 2)))):
                for c in range(1, lim + 1):
                    st.adm.receive(c, "add", f"k31c{c}-u")
            if f >= 3:
                for st in sts:
                    st.adm.heard(f - 2, st.peer_bytes(f - 2))
                    applied[st.role].append([n for n, *_ in st.adm.step(f, True)])
            # Identical forward routing picks & deterministic plan tick
            picks = rng.integers(0, O.E, size=(len(layers), 4, 16))
            wts = rng.random((len(layers), 4, 16)).astype(np.float32)
            for idx, st in enumerate(sts):
                ctl = st.adm.report(f)
                prev_sc = st.score.copy()
                st.plan.step(4, prev_sc if st.plan.need_scores() else None)
                plan_hashes[st.role].append(st.plan.last_hash)
                O.score_step(st.score, picks, wts, 4, table)
                sig = f"{st.own.checksum():016x}:{st.plan.last_hash:016x}:{st.adm.applied}"
                st.send(f, ctl, sig, delay=0.001 * idx)
            for st in sts:
                all_ok &= st.wait(f, timeout=2.0)

        check("UDP 3-way sim: all 24 forwards complete with 0 mismatches, identical commands & plan hashes",
              all_ok and all(st.mismatches == 0 for st in sts)
              and applied["A"] == applied["B"] == applied["C"]
              and plan_hashes["A"] == plan_hashes["B"] == plan_hashes["C"]
              and sts[0].adm.applied == 40,
              f"mismatches={[st.mismatches for st in sts]}, applied={sts[0].adm.applied}")

        # Timeout detection when rank C drops
        sts[2].stop = True
        sts[0].send(25, sts[0].adm.report(25), "ok", delay=0.0)
        sts[1].send(25, sts[1].adm.report(25), "ok", delay=0.0)
        t_a = sts[0].wait(25, timeout=0.15)
        t_b = sts[1].wait(25, timeout=0.15)
        check("UDP 3-way sim: when rank C stops sending, A and B detect timeout", not t_a and not t_b)
    finally:
        for st in sts:
            st.close()


def test_status_nway():
    """duo/status.py renders 3-station /duo/health cleanly across LOCK, HOMES-AB, SOLO-C, DOWN."""
    clean = {"lockstep": [0, 0, 0, 0, 0], "after_leaving": [0, 0, 0, 0, 0]}

    def mk(state, down=()):
        eng = {s: {"seq": 1000, "status": [0] * 16, "tally": clean} for s in "ABC"}
        return {"state": state, "ready": True, "down": list(down), "in_flight": 1, "engines": eng, "log": [],
                "counters": {"requests": 10, "failed": 0, "same": 10, "differ": 0, "left_lockstep": 0}}

    def run_st(h, role="A"):
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "status.py")], input=json.dumps(h), text=True,
                           capture_output=True, env=dict(os.environ, ROLE=role, URL="http://127.0.0.1:8113"), timeout=15)
        return r.returncode, r.stdout

    rc1, o1 = run_st(mk("LOCK"))
    rc2, o2 = run_st(mk("HOMES-AB", down=("C",)))
    rc3, o3 = run_st(mk("SOLO-C", down=("A", "B")), role="C")
    rc4, o4 = run_st(mk("DOWN", down=("A", "B", "C")))
    check("status.py renders 3-station LOCK, HOMES-AB, SOLO-C, DOWN cleanly",
          rc1 == rc2 == rc3 == rc4 == 0
          and "all 3 stations as one" in o1 and "station B" in o1 and "station C" in o1
          and "stations AB apart: C down" in o2 and "station C          down" in o2
          and "this station alone: A, B down" in o3
          and "all stations are down" in o4,
          f"rcs={(rc1, rc2, rc3, rc4)}")


def test_front_unit():
    """Unit checks for Front: pick() order (N=2, N=3), CLI --homes/--roles validation, multi-char roles."""
    f2 = F.Front("http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:1", "http://127.0.0.1:2")
    seq2 = [f2.pick() for _ in range(6)]
    check("pick() N=2 starts with A and alternates A,B,A,B (matching 1.4)",
          seq2 == ["A", "B", "A", "B", "A", "B"], str(seq2))

    f3 = F.Front(engines=["http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:3"],
                 ctls=["http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:3"])
    seq3 = [f3.pick() for _ in range(6)]
    check("pick() N=3 starts with A and rotates A,B,C,A,B,C",
          seq3 == ["A", "B", "C", "A", "B", "C"], str(seq3))

    f3.down.add("A")
    f3.turn = 0
    seq3_bc = [f3.pick() for _ in range(4)]
    check("pick() N=3 with A down rotates B,C,B,C", seq3_bc == ["B", "C", "B", "C"], str(seq3_bc))

    # Multi-char role names & single multi-char home
    fm = F.Front(engines=["http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:3"],
                 ctls=["http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:3"],
                 roles=("alpha", "beta", "gamma"), homes="alpha")
    check("Front supports multi-char single home role", fm.may_home == ("alpha",), str(fm.may_home))

    # CLI validation: bad --homes gives clean exit code 2 (no traceback)
    front_py = os.path.join(HERE, "front.py")
    p_bad = subprocess.run([sys.executable, "-I", front_py, "--a", "http://127.0.0.1:1", "--b", "http://127.0.0.1:2",
                            "--a-ctl", "http://127.0.0.1:1", "--b-ctl", "http://127.0.0.1:2", "--homes", "Z"],
                           capture_output=True, text=True, timeout=10)
    p_empty = subprocess.run([sys.executable, "-I", front_py, "--a", "http://127.0.0.1:1", "--b", "http://127.0.0.1:2",
                              "--a-ctl", "http://127.0.0.1:1", "--b-ctl", "http://127.0.0.1:2", "--homes", ""],
                             capture_output=True, text=True, timeout=10)
    check("front.py CLI rejects bad/empty --homes cleanly with exit code 2 (no traceback)",
          p_bad.returncode == 2 and "Traceback" not in p_bad.stderr and "error:" in p_bad.stderr
          and p_empty.returncode == 2 and "Traceback" not in p_empty.stderr and "error:" in p_empty.stderr,
          f"rcs={(p_bad.returncode, p_empty.returncode)}")

    # --roles given without --homes defaults --homes to --roles (2-station --a/--b form)
    f_xy = F.Front("http://127.0.0.1:1", "http://127.0.0.1:2", "http://127.0.0.1:1", "http://127.0.0.1:2",
                   homes=None, roles=("X", "Y"))
    check("Front --a/--b with custom --roles and omitted --homes defaults may_home to roles",
          f_xy.roles == ("X", "Y") and f_xy.may_home == ("X", "Y"))


def test_sim_and_lcfront_unit():
    """Unit tests for duo/sim/sim.py, duo/lcfront.py, and FakeLS single-cable failure (A-B in 3-station triangle)."""
    sys.path.insert(0, os.path.join(HERE, "sim"))
    import lcfront as LCF  # noqa: E402
    import sim as SIM  # noqa: E402

    # sim.py 2-rank & 3-rank builders
    r2 = SIM.roles_for(2)
    p2, c2, u2 = SIM.ports_for(r2)
    r3 = SIM.roles_for(3)
    p3, c3, u3 = SIM.ports_for(r3)
    fcmd2 = SIM.front_cmd(r2, p2, c2, homes="AB", test_hooks=False)
    fcmd3 = SIM.front_cmd(r3, p3, c3, homes="ABC", test_hooks=True)
    env3_c = SIM.engine_env("C", r3, c3, u3, base_env={}, out="/tmp/simout")
    lcmd3_a = SIM.lcfront_cmd("http://127.0.0.1:28150", "/tmp/simout", "arrivals,kill", r3, p3, c3,
                              env={"SIM_KILL": "A", "SIM_LINK_FAIL": "B-C"})
    check("sim.py builders: N=2 uses --a/--b, N=3 uses --engines/--ctls/--roles and wires SIM_KILL=A & SIM_LINK_FAIL",
          "--a" in fcmd2 and "--engines" not in fcmd2
          and "--engines" in fcmd3 and "--roles" in fcmd3 and "A,B,C" in fcmd3 and "--test-hooks" in fcmd3
          and env3_c["K31_LS_RANKS"] == "3" and env3_c["SIM_PEER_ROLES"] == "A,B"
          and env3_c["SIM_LINK_FILE"] == "/tmp/simout/linkfail"
          and "--kill-role" in lcmd3_a and lcmd3_a[lcmd3_a.index("--kill-role") + 1] == "A"
          and "--link-fail" in lcmd3_a and lcmd3_a[lcmd3_a.index("--link-fail") + 1] == "B-C"
          and "--roles" in lcmd3_a and lcmd3_a[lcmd3_a.index("--roles") + 1] == "A,B,C")

    with tempfile.TemporaryDirectory() as td:
        kf = os.path.join(td, "kill")
        open(kf, "w").write("A\n")
        t_file = SIM.read_kill_target(kf, r3, default="B")
        open(kf, "w").close()
        t_dflt = SIM.read_kill_target(kf, r3, default="C")
        bad_kill = False
        try:
            SIM.read_kill_target(kf, r3, default="Z")
        except ValueError:
            bad_kill = True
        check("sim.read_kill_target reads file role, falls back on empty file, rejects invalid role",
              t_file == "A" and t_dflt == "C" and bad_kill)

    # lcfront.py roles_of, post_kill_state, and 3-station lockstep() validation
    LCF.ARGS = types.SimpleNamespace(roles="", log="", tag="TEST")
    check("lcfront roles_of & post_kill_state handle N=2 and N=3 cleanly",
          LCF.roles_of({"engines": {"C": {}, "A": {}, "B": {}}}) == ["A", "B", "C"]
          and LCF.post_kill_state(["A", "B"], "B") == "SOLO-A"
          and LCF.post_kill_state(["A", "B"], "A") == "SOLO-B"
          and LCF.post_kill_state(["A", "B", "C"], "A") == "HOMES-BC"
          and LCF.post_kill_state(["A", "B", "C"], "C") == "HOMES-AB")

    LCF.ARGS = types.SimpleNamespace(roles="A,B,C", log="", tag="TEST")
    LCF.BAD.clear()
    LCF.RES.clear()
    orig_health, orig_sleep = LCF.health, LCF.time.sleep
    LCF.time.sleep = lambda _s: None
    try:
        good_h = {"state": "LOCK", "epoch": 1, "down": [], "log": [],
                  "counters": {"left_lockstep": 0, "same": 5, "differ": 0},
                  "engines": {r: {"status": [0] * 16, "admit": {"counts": {"decode": 10}}} for r in "ABC"}}
        LCF.health = lambda: good_h
        LCF.lockstep("ok3", must=True)
        ok_good = not LCF.BAD
        bad_h = dict(good_h, engines={r: good_h["engines"][r] for r in "AB"})  # C missing
        LCF.health = lambda: bad_h
        LCF.lockstep("missingC", must=True)
        ok_miss = len(LCF.BAD) == 1
        bad_c = dict(good_h, engines=dict(good_h["engines"], C={"status": [1, 0, 0, 0, 0] + [0] * 11,
                                                                "admit": {"counts": {"decode": 10}}}))
        LCF.health = lambda: bad_c
        LCF.lockstep("timeoutC", must=True)
        ok_to = len(LCF.BAD) == 2
        check("lcfront.lockstep checks all N stations (passes clean 3-station, fails on missing C or C timeout)",
              ok_good and ok_miss and ok_to, f"BAD={LCF.BAD}")
    finally:
        LCF.health, LCF.time.sleep = orig_health, orig_sleep
        LCF.BAD.clear()

    # Real FakeLS (duo/sim/site/k31sim/exec.py) 3-station triangle single-cable failure (A-B cut; B-C & C-A stay up)
    sim_site = os.path.join(HERE, "sim", "site")
    with tempfile.TemporaryDirectory() as td:
        lf = os.path.join(td, "linkfail")
        probe = f"""
import os, socket, sys, time, types
t = types.ModuleType('torch')
t.int32, t.int64 = 1, 2
t.zeros = lambda n, dtype=None: [0] * n
sys.modules['torch'] = t
for nm in ('vllm', 'vllm.v1', 'vllm.v1.executor', 'vllm.v1.executor.abstract', 'vllm.v1.kv_cache_interface',
           'vllm.v1.outputs', 'vllm.v1.worker', 'vllm.v1.worker.worker_base'):
    sys.modules[nm] = types.ModuleType(nm)
sys.modules['vllm.v1.executor.abstract'].Executor = object
sys.modules['vllm.v1.kv_cache_interface'].FullAttentionSpec = object
sys.modules['vllm.v1.outputs'].ModelRunnerOutput = object
sys.modules['vllm.v1.worker.worker_base'].CompilationTimes = object
sys.path.insert(0, {sim_site!r})
import k31sim.exec as E

assert E.parse_link_fails('A-B, C-A') == {{frozenset(('A', 'B')), frozenset(('C', 'A'))}}

# Allocate 3 free UDP ports
ports = {{}}
socks = []
for r in 'ABC':
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sk.bind(('127.0.0.1', 0))
    ports[r] = sk.getsockname()[1]
    socks.append(sk)
for sk in socks:
    sk.close()

os.environ['SIM_LINK_FILE'] = {lf!r}
fls = {{}}
for r in 'ABC':
    peers = [p for p in 'ABC' if p != r]
    os.environ['SIM_PORT'] = str(ports[r])
    os.environ['SIM_PEER'] = f"127.0.0.1:{{ports[peers[0]]}}"
    os.environ['SIM_PEERS'] = ",".join(f"127.0.0.1:{{ports[p]}}" for p in peers)
    os.environ['SIM_PEER_ROLES'] = ",".join(peers)
    fls[r] = E.FakeLS(r)
try:
    # Forwards 1..3: all 3 links up -> all succeed with 0 mismatches
    for s in (1, 2, 3):
        now = time.monotonic()
        for r in 'ABC':
            fls[r].set_ctl(s)
            fls[r].send(s, f'sig-{{s}}', now)
        for r in 'ABC':
            assert fls[r].wait(s, time.monotonic() + 2.0), f'failed normal forward {{s}} on {{r}}'
            assert fls[r].peer_bytes(s) == (s, s)

    # Cut single cable A-B (B-C and C-A stay up!)
    with open({lf!r}, 'w') as f:
        f.write('A-B')
    now = time.monotonic()
    for r in 'ABC':
        fls[r].send(4, 'sig-4', now)
    c_ok = fls['C'].wait(4, time.monotonic() + 1.0)
    a_ok = fls['A'].wait(4, time.monotonic() + 0.15)
    b_ok = fls['B'].wait(4, time.monotonic() + 0.15)
    assert c_ok and not a_ok and not b_ok, (a_ok, b_ok, c_ok)
    # A and B saw C (not each other) on forward 4
    assert fls['A'].peer_bytes(4)[0] is None and fls['A'].peer_bytes(4)[1] is not None
    assert fls['B'].peer_bytes(4)[0] is None and fls['B'].peer_bytes(4)[1] is not None

    # Forward 5: A and B entered HOME (stop sending), so C also times out cleanly
    fls['C'].send(5, 'sig-5', time.monotonic())
    assert not fls['C'].wait(5, time.monotonic() + 0.15)

    # Restore cable A-B -> forward 6 succeeds across all 3 stations again
    os.remove({lf!r})
    now = time.monotonic()
    for r in 'ABC':
        fls[r].send(6, 'sig-6', now)
    for r in 'ABC':
        assert fls[r].wait(6, time.monotonic() + 2.0), f'failed recovered forward 6 on {{r}}'
    print('OK')
finally:
    for x in fls.values():
        x.close()
"""
        p = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=30)
        check("FakeLS 3-station triangle single-cable failure (A-B cut, B-C & C-A up): clean timeout & recovery",
              p.returncode == 0 and "OK" in p.stdout, p.stderr[-300:])


async def main():
    test_front_unit()
    test_sim_and_lcfront_unit()
    test_udp_nway_sim()
    test_status_nway()

    s = aiohttp.ClientSession()
    m = lambda t: [{"role": "user", "content": t}]                                       # noqa: E731

    async def until(cond, secs=12.0):
        t = asyncio.get_running_loop().time() + secs
        while not cond() and asyncio.get_running_loop().time() < t:
            await asyncio.sleep(0.05)
        return cond()

    # ------------------------------------------------------------ Cluster 1: lockstep, equivalence, mismatch, C dies
    engs, f, runner, w, url = await start_cluster(19300, warm=True)
    A, B, C = engs["A"], engs["B"], engs["C"]
    C.unfinished = 1
    await asyncio.sleep(1.3)
    st, *_ = await ask(s, url, {"messages": m("early"), "max_tokens": 5})
    check("3-station startup: old request on C holds lockstep back (503)", f.state == "START" and st == 503)
    C.unfinished = 0
    await until(lambda: f.ready, 25)
    check("3-station lockstep starts with warm-up across A, B, C",
          f.state == "LOCK" and f.ready and A.mode == B.mode == C.mode == "LOCK"
          and A.epoch == B.epoch == C.epoch and A.graces == B.graces == C.graces == [(25, 0)],
          (f.state, A.epoch, A.graces, B.graces, C.graces))

    # Streamed, non-streamed, null seed
    st, text, fin, _ = await ask(s, url, {"messages": m("hello3"), "stream": True, "max_tokens": 40})
    d0 = A.reqs[-1][2]
    check("3-station streamed answer whole & all 3 got identical id and seed",
          st == 200 and text == "".join(words(d0)) and fin == "length"
          and A.reqs[-1][:2] == B.reqs[-1][:2] == C.reqs[-1][:2])
    st, text, fin, _ = await ask(s, url, {"messages": m("nullseed3"), "max_tokens": 20, "seed": None})
    check("3-station null seed: all 3 get front's assigned seed",
          st == 200 and A.reqs[-1][1] is not None and A.reqs[-1][:2] == B.reqs[-1][:2] == C.reqs[-1][:2])

    # Stop strings & refused 400 & client disconnect broadcast to all 3
    ds = {"messages": m("stop3"), "stream": True, "max_tokens": 60, "seed": 4}
    full = "".join(words(ds))
    target = full.split(" ")[25] + " " + full.split(" ")[26][:2]
    st, text, fin, _ = await ask(s, url, dict(ds, stop=target))
    rid = A.reqs[-1][0]
    await asyncio.sleep(0.4)
    check("3-station stop string cuts stream and aborts on A, B, and C",
          text == full[:full.find(target)] and fin == "stop"
          and all(any(c.get("abort") == rid for c in e.cmds) for e in (A, B, C)))
    n0 = f.cmd
    st, *_ = await ask(s, url, {"messages": m("bad3"), "stream": True, "max_tokens": 5})
    check("3-station refused 400 spends command number on A, B, and C",
          st == 400 and all(any(c.get("n") == n0 + 1 for c in e.cmds) for e in (A, B, C)))
    st, *_ = await ask(s, url, {"messages": m("leave3"), "stream": True, "max_tokens": 150}, stop_after=6)
    await asyncio.sleep(0.4)
    rid = A.reqs[-1][0]
    check("3-station client disconnect aborts on A, B, and C",
          all(any(c.get("abort") == rid for c in e.cmds) for e in (A, B, C)))

    # 3-way equivalence check: catches divergence on B AND on C
    await until(lambda: not f.live, 10)
    same0, diff0 = f.n["same"], f.n["differ"]
    await ask(s, url, {"messages": m("eq3"), "max_tokens": 10, "seed": 11})
    B.wrong.add("diffB")
    await ask(s, url, {"messages": m("diffB"), "max_tokens": 10, "seed": 12, "stream": True})
    C.wrong.add("diffC")
    await ask(s, url, {"messages": m("diffC"), "max_tokens": 10, "seed": 13, "stream": True})
    await until(lambda: not f.live, 10)
    check("3-station lockstep equivalence detects divergence on B or C",
          (f.n["same"] - same0, f.n["differ"] - diff0) == (1, 2),
          (f.n["same"] - same0, f.n["differ"] - diff0))

    # Linked image fetched once, identical data URL to A, B, C
    img_hits = [0]
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 120, 220)).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    img_app = web.Application()

    async def serve_img(_r):
        img_hits[0] += 1
        return web.Response(body=png_bytes, content_type="image/png")

    img_app.router.add_get("/pic.png", serve_img)
    ir = web.AppRunner(img_app)
    await ir.setup()
    await web.TCPSite(ir, "127.0.0.1", 19309).start()
    im_msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1:19309/pic.png"}}]}]
    st, *_ = await ask(s, url, {"messages": im_msg, "max_tokens": 5, "seed": 21})
    want_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode()
    check("3-station linked image fetched once and identical data URL sent to A, B, C",
          st == 200 and img_hits[0] == 1
          and A.reqs[-1][2]["messages"] == B.reqs[-1][2]["messages"] == C.reqs[-1][2]["messages"]
          and A.reqs[-1][2]["messages"][0]["content"][0]["image_url"]["url"] == want_url)
    await ir.cleanup()

    # Concurrency cap (max_seqs=4 across 8 concurrent requests)
    for e in (A, B, C):
        e.peak = 0
    rs = await asyncio.gather(*(ask(s, url, {"messages": m(f"conc{i}"), "stream": True, "max_tokens": 40, "seed": i})
                                for i in range(8)))
    check("3-station 8 concurrent requests: all whole, peak <= 4 on all 3 engines",
          all(t == "".join(words({"messages": m(f"conc{i}"), "max_tokens": 40, "seed": i})) for i, (_s, t, *_x) in enumerate(rs))
          and max(e.peak for e in (A, B, C)) <= 4,
          [e.peak for e in (A, B, C)])

    # Mismatch -> HOMES -> gate() holds -> re-lock epoch + 1 (and diverging HOME tokens on A, B/C closed)
    await until(lambda: not f.live, 10)
    for e in (A, B, C):
        e.slow = 0.01
    e0 = f.n["epochs"]
    d_run3 = {"messages": m("run3"), "stream": True, "max_tokens": 180, "seed": 5}
    t1 = asyncio.ensure_future(ask(s, url, d_run3))
    await asyncio.sleep(0.3)
    rid_run3 = A.reqs[-1][0]
    to_is_tuple = isinstance(f.live[rid_run3]["to"], tuple) and f.live[rid_run3]["to"] == ("A", "B", "C")
    A.mode = B.mode = C.mode = "HOME"
    await until(lambda: f.state == "HOMES", 5)
    n_tot = len(A.reqs) + len(B.reqs) + len(C.reqs)
    t2 = asyncio.ensure_future(ask(s, url, {"messages": m("wait3"), "max_tokens": 10, "seed": 6}))
    await asyncio.sleep(0.4)
    held = len(A.reqs) + len(B.reqs) + len(C.reqs) == n_tot
    _s1, txt1, *_ = await t1
    _s2, txt2, *_ = await t2
    check("3-station mismatch: running finishes on A (B/C closed), new waits at gate, all 3 re-enter LOCK",
          to_is_tuple and held and coherent_home_text(txt1, words(d_run3), "A")
          and rid_run3 in B.closed and rid_run3 in C.closed and rid_run3 not in A.closed
          and txt2 == "".join(words({"messages": m("wait3"), "max_tokens": 10, "seed": 6}))
          and f.state == "LOCK" and f.n["epochs"] == e0 + 1 and C.reqs[-1][0].startswith("k31c"),
          (to_is_tuple, held, f.state, f.n["epochs"] - e0, rid_run3 in B.closed, rid_run3 in C.closed))

    # Mismatch then later loss of A: A's currently-read stream is NOT closed; B and C ARE closed; client finishes cleanly on A
    await until(lambda: not f.live, 10)
    for e in (A, B, C):
        e.slow = 0.015
    d_ma = {"messages": m("mismatch-then-a-lost"), "stream": True, "max_tokens": 180, "seed": 27}
    t_ma = asyncio.ensure_future(ask(s, url, d_ma))
    await asyncio.sleep(0.3)
    rid_ma = A.reqs[-1][0]
    A.mode = B.mode = C.mode = "HOME"
    await until(lambda: f.state == "HOMES", 5)
    A.health_down = True
    await until(lambda: f.state == "HOMES-BC", 5)
    st_ma, txt_ma, fin_ma, evs_ma = await t_ma
    A.health_down = False
    check("3-station mismatch then loss of A: A's active stream NOT closed, B/C closed, client finishes cleanly on A",
          st_ma == 200 and fin_ma == "length" and not any("error" in ev for ev in evs_ma)
          and coherent_home_text(txt_ma, words(d_ma), "A")
          and rid_ma not in A.closed and rid_ma in B.closed and rid_ma in C.closed
          and rid_ma not in B.finished and rid_ma not in C.finished,
          (st_ma, fin_ma, rid_ma in A.closed, rid_ma in B.closed, rid_ma in C.closed))
    await until(lambda: not f.live, 10)
    # Re-lock before non-primary death test (simulate A paired again)
    for e in (A, B, C):
        e.slow = 0.01
    await stop_cluster(engs, f, runner, w)

    # ------------------------------------------------------------ Cluster 1b: non-primary C dies mid-answer
    engs1b, f1b, runner1b, w1b, url1b = await start_cluster(19310, warm=False)
    A1b, B1b, C1b = engs1b["A"], engs1b["B"], engs1b["C"]
    await until(lambda: f1b.state == "LOCK" and f1b.ready, 10)
    for e in (A1b, B1b, C1b):
        e.slow = 0.015
    hA0, hB0 = A1b.homes, B1b.homes
    d_c = {"messages": m("c-dies"), "stream": True, "max_tokens": 140, "seed": 31}
    tc = asyncio.ensure_future(ask(s, url1b, d_c))
    await asyncio.sleep(0.3)
    rid_c = A1b.reqs[-1][0]
    await C1b.kill()
    st, txt, fin, _ = await tc
    await until(lambda: f1b.state == "HOMES-AB", 5)
    check("3-station C dies mid-answer: A finishes coherently, B's duplicate copy closed, A & B told /home, state HOMES-AB",
          st == 200 and coherent_home_text(txt, words(d_c), "A") and fin == "length"
          and rid_c in B1b.closed and rid_c not in B1b.finished
          and f1b.state == "HOMES-AB" and A1b.homes > hA0 and B1b.homes > hB0,
          (f1b.state, A1b.homes - hA0, B1b.homes - hB0, rid_c in B1b.closed, B1b.written.get(rid_c)))
    nA0, nB0 = len(A1b.reqs), len(B1b.reqs)
    t_lb = asyncio.get_running_loop().time()
    for i in range(4):
        st, txt, *_ = await ask(s, url1b, {"messages": m(f"home-ab-{i}"), "max_tokens": 8, "seed": 40 + i})
        assert st == 200
    dt_lb = asyncio.get_running_loop().time() - t_lb
    check("3-station HOMES-AB: new requests serve immediately (no gate stall) and load-balance across A & B",
          dt_lb < 5.0 and len(A1b.reqs) > nA0 and len(B1b.reqs) > nB0
          and not A1b.reqs[-1][0].startswith("k31c") and not B1b.reqs[-1][0].startswith("k31c"),
          f"dt={dt_lb:.2f}s, A+={len(A1b.reqs) - nA0}, B+={len(B1b.reqs) - nB0}")
    await stop_cluster(engs1b, f1b, runner1b, w1b)

    # ------------------------------------------------------------ Cluster 2a: single station loss (A dies -> splice B, C closed)
    engs2a, f2a, runner2a, w2a, url2a = await start_cluster(19320, warm=False)
    A2a, B2a, C2a = engs2a["A"], engs2a["B"], engs2a["C"]
    await until(lambda: f2a.state == "LOCK" and f2a.ready, 10)
    for e in (A2a, B2a, C2a):
        e.slow = 0.015
    ds1 = {"messages": m("splice-stream"), "stream": True, "max_tokens": 140, "seed": 77}
    ds2 = {"messages": m("splice-whole"), "max_tokens": 90, "seed": 78}
    t_s = asyncio.ensure_future(ask(s, url2a, ds1))
    t_w = asyncio.ensure_future(ask(s, url2a, ds2))
    await asyncio.sleep(0.4)
    rid_s1 = A2a.reqs[0][0]
    rid_s2 = A2a.reqs[1][0]
    await A2a.kill()
    st1, txt1, fin1, evs1 = await t_s
    st2, txt2, fin2, _ = await t_w
    await until(lambda: f2a.state == "HOMES-BC", 5)
    check("3-station A dies (diverging HOME): clean splice A -> B, C closed promptly, zero mixed/garbled tokens",
          st1 == 200 and fin1 == "length" and not any("error" in ev for ev in evs1)
          and coherent_home_text(txt1, words(ds1), "B") and "hB" in txt1 and "hC" not in txt1
          and st2 == 200 and coherent_home_text(txt2, words(ds2), "B") and "hC" not in txt2
          and rid_s1 in C2a.closed and rid_s1 not in C2a.finished and C2a.written.get(rid_s1, 999) < 140
          and rid_s2 not in C2a.finished
          and f2a.state == "HOMES-BC" and f2a.n["spliced"] == 1,
          (f2a.state, f2a.n["spliced"], rid_s1 in C2a.closed, C2a.written.get(rid_s1), "hB" in txt1, "hC" in txt1))
    await stop_cluster(engs2a, f2a, runner2a, w2a)

    # ------------------------------------------------------------ Cluster 2b: second station loss (A dies -> splice B -> B dies -> clean error, NO splice to diverged C!)
    engs2, f2, runner2, w2, url2 = await start_cluster(19330, warm=False)
    A2, B2, C2 = engs2["A"], engs2["B"], engs2["C"]
    await until(lambda: f2.state == "LOCK" and f2.ready, 10)
    for e in (A2, B2, C2):
        e.slow = 0.02
    ds3 = {"messages": m("double-fail-stream"), "stream": True, "max_tokens": 160, "seed": 81}
    ds4 = {"messages": m("double-fail-whole"), "max_tokens": 120, "seed": 82}
    t_s = asyncio.ensure_future(ask(s, url2, ds3))
    t_w = asyncio.ensure_future(ask(s, url2, ds4))
    await asyncio.sleep(0.4)
    rid_d1 = A2.reqs[0][0]
    await A2.kill()
    await until(lambda: f2.state == "HOMES-BC" and f2.n["spliced"] >= 1, 5)
    await asyncio.sleep(0.3)
    await B2.kill()
    st1, txt1, fin1, evs1 = await t_s
    st2, txt2, fin2, _ = await t_w
    await until(lambda: f2.state == "SOLO-C", 5)
    has_err_ev = any("error" in ev for ev in evs1)
    check("3-station second death (A -> B -> B dies): clean error, NEVER silent HTTP 200 stitched with diverged C",
          has_err_ev and fin1 is None and "hC" not in txt1
          and st2 == 502 and rid_d1 in C2.closed and rid_d1 not in C2.finished
          and f2.state == "SOLO-C" and f2.n["spliced"] == 1 and f2.n["failed"] >= 1,
          (has_err_ev, fin1, "hC" in txt1, st2, f2.state, f2.n["spliced"], f2.n["failed"]))
    nC0 = len(C2.reqs)
    st3, txt3, *_ = await ask(s, url2, {"messages": m("solo-c"), "stream": True, "max_tokens": 10, "seed": 99})
    check("3-station SOLO-C: subsequent request served by C alone, uncommanded",
          st3 == 200 and txt3 == "".join(words({"messages": m("solo-c"), "max_tokens": 10, "seed": 99}))
          and len(C2.reqs) == nC0 + 1 and not C2.reqs[nC0][0].startswith("k31c"))
    await stop_cluster(engs2, f2, runner2, w2)

    # ------------------------------------------------------------ Cluster 3: N=2 parity (mismatch + A lost, both-down GET fallback)
    engs_p = {k: Engine(k) for k in "AB"}
    for k, port in (("A", 19341), ("B", 19342)):
        engs_p[k].warm_ms = 0
        await engs_p[k].start(port)
    fp = F.Front("http://127.0.0.1:19341", "http://127.0.0.1:19342", "http://127.0.0.1:19341", "http://127.0.0.1:19342", 4)
    fp.sess = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))
    app_p = web.Application(client_max_size=1 << 30)
    app_p.router.add_route("*", "/{tail:.*}", fp.handle)
    rp = web.AppRunner(app_p)
    await rp.setup()
    await web.TCPSite(rp, "127.0.0.1", 19340).start()
    wp = asyncio.ensure_future(fp.watch())
    urlp = "http://127.0.0.1:19340"
    await until(lambda: fp.state == "LOCK" and fp.ready, 10)
    for e in engs_p.values():
        e.slow = 0.015
    d_p = {"messages": m("n2-mismatch-a-lost"), "stream": True, "max_tokens": 160, "seed": 55}
    tp = asyncio.ensure_future(ask(s, urlp, d_p))
    await asyncio.sleep(0.3)
    rid_p = engs_p["A"].reqs[-1][0]
    engs_p["A"].mode = engs_p["B"].mode = "HOME"
    await until(lambda: fp.state == "HOMES", 5)
    engs_p["A"].health_down = True
    await until(lambda: fp.state == "SOLO-B", 5)
    st_p, txt_p, fin_p, evs_p = await tp
    check("N=2 mismatch then loss of A: A's active stream NOT closed (matching 1.4), B closed",
          st_p == 200 and fin_p == "length" and not any("error" in ev for ev in evs_p)
          and coherent_home_text(txt_p, words(d_p), "A")
          and rid_p not in engs_p["A"].closed and rid_p in engs_p["B"].closed,
          (st_p, fin_p, rid_p in engs_p["A"].closed, rid_p in engs_p["B"].closed))
    # Both stations marked down: GET routes to B (roles[-1], matching 1.4)
    engs_p["B"].health_down = True
    await until(lambda: fp.state == "DOWN", 5)
    async with s.get(urlp + "/v1/models") as gr:
        gj = await gr.json()
    check("N=2 both-down GET fallback goes to B (matching 1.4)", gr.status == 200 and gj.get("station") == "B", str(gj))
    await stop_cluster(engs_p, fp, rp, wp)

    await s.close()
    print("FRONT NWAY: " + ("ALL PASS" if not fails else f"{fails} FAILED"), flush=True)
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    asyncio.run(main())
