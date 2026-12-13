"""N = 3 front + 3-station lockstep & failover simulator, CPU only (needs aiohttp, numpy, PIL; no GPU/vLLM):
  1. 3-station Front (A, B, C): startup & warm-up holdback, identical epochs, broadcast of sequenced commands/seeds/
     aborts/stops/400-refusals, lockstep equivalence across all 3 copies (catching divergence on B or on C), linked
     image fetched once and delivered identically to A/B/C, concurrency cap.
  2. Mismatch recovery: all 3 engines leave LOCK -> HOMES -> new request waits at gate() -> all 3 re-enter LOCK.
  3. Non-primary failover: C dies mid-answer -> A finishes uninterrupted, A & B receive /home -> HOMES-AB -> immediate
     load-balanced serving across A & B (no gate stall).
  4. Primary + cascading failover: A dies mid-stream & mid-non-stream -> seamless splice to B -> HOMES-BC; then B also
     dies mid-answer -> seamless splice to C -> SOLO-C -> subsequent requests served by C alone.
  5. 3-way UDP lockstep + lsadmit.Admission(3) + owner.Owners(n_ranks=3) + owner.Plan end-to-end coherence & timeout
     detection (mirrors duo/sim/site/k31sim/exec.py FakeLS wire protocol).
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
import threading
import time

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
        self.running = 0
        self.peak = 0
        self.slow = 0.004
        self.warm_ms = 60000
        self.unfinished = 0
        self.graces = []
        self.homes = 0
        self.wrong = set()
        self.epoch = None

    async def start(self, port):
        app = web.Application(client_max_size=1 << 30)
        app.router.add_get("/health", self.health)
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
        return web.Response(status=503 if self.dead else 200)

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
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            if not d.get("stream"):
                for _ in range(len(ws)):
                    if self.dead:
                        r.transport.abort()
                        return web.Response(status=500)
                    await asyncio.sleep(self.slow)
                return web.json_response({"id": rid, "choices": [{"index": 0, "message": {"role": "assistant",
                                         "content": "".join(ws)}, "finish_reason": "length"}]})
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
                ev = {"id": f"chatcmpl-{rid}", "object": "chat.completion.chunk", "created": 1, "model": "k",
                      "choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}]}
                try:
                    await out.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                except (ConnectionError, RuntimeError):
                    return out
                await asyncio.sleep(self.slow)
            fin = {"id": f"chatcmpl-{rid}", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            await out.write(b"data: " + json.dumps(fin).encode() + b"\n\n")
            await out.write(b"data: [DONE]\n\n")
            await out.write_eof()
            return out
        finally:
            self.running -= 1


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


async def main():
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

    # Mismatch -> HOMES -> gate() holds -> re-lock epoch + 1
    await until(lambda: not f.live, 10)
    for e in (A, B, C):
        e.slow = 0.01
    e0 = f.n["epochs"]
    t1 = asyncio.ensure_future(ask(s, url, {"messages": m("run3"), "stream": True, "max_tokens": 180, "seed": 5}))
    await asyncio.sleep(0.3)
    A.mode = B.mode = C.mode = "HOME"
    await until(lambda: f.state == "HOMES", 5)
    n_tot = len(A.reqs) + len(B.reqs) + len(C.reqs)
    t2 = asyncio.ensure_future(ask(s, url, {"messages": m("wait3"), "max_tokens": 10, "seed": 6}))
    await asyncio.sleep(0.4)
    held = len(A.reqs) + len(B.reqs) + len(C.reqs) == n_tot
    _s1, txt1, *_ = await t1
    _s2, txt2, *_ = await t2
    check("3-station mismatch: running finishes on A, new waits at gate, all 3 re-enter LOCK",
          held and txt1 == "".join(words({"messages": m("run3"), "max_tokens": 180, "seed": 5}))
          and txt2 == "".join(words({"messages": m("wait3"), "max_tokens": 10, "seed": 6}))
          and f.state == "LOCK" and f.n["epochs"] == e0 + 1 and C.reqs[-1][0].startswith("k31c"),
          (held, f.state, f.n["epochs"] - e0))

    # Non-primary death: C dies mid-answer -> A finishes uninterrupted -> HOMES-AB -> immediate load-balancing on A & B
    await until(lambda: not f.live, 10)
    hA0, hB0 = A.homes, B.homes
    d_c = {"messages": m("c-dies"), "stream": True, "max_tokens": 100, "seed": 31}
    tc = asyncio.ensure_future(ask(s, url, d_c))
    await asyncio.sleep(0.3)
    await C.kill()
    st, txt, fin, _ = await tc
    await until(lambda: f.state == "HOMES-AB", 5)
    check("3-station C dies mid-answer: A finishes uninterrupted, A & B told /home, state HOMES-AB",
          st == 200 and txt == "".join(words(d_c)) and fin == "length"
          and f.state == "HOMES-AB" and A.homes > hA0 and B.homes > hB0,
          (f.state, A.homes - hA0, B.homes - hB0))
    nA0, nB0 = len(A.reqs), len(B.reqs)
    t_lb = asyncio.get_running_loop().time()
    for i in range(4):
        st, txt, *_ = await ask(s, url, {"messages": m(f"home-ab-{i}"), "max_tokens": 8, "seed": 40 + i})
        assert st == 200
    dt_lb = asyncio.get_running_loop().time() - t_lb
    check("3-station HOMES-AB: new requests serve immediately (no gate stall) and load-balance across A & B",
          dt_lb < 5.0 and len(A.reqs) > nA0 and len(B.reqs) > nB0
          and not A.reqs[-1][0].startswith("k31c") and not B.reqs[-1][0].startswith("k31c"),
          f"dt={dt_lb:.2f}s, A+={len(A.reqs) - nA0}, B+={len(B.reqs) - nB0}")
    await stop_cluster(engs, f, runner, w)

    # ------------------------------------------------------------ Cluster 2: primary A dies -> splice B; then B dies -> splice C!
    engs2, f2, runner2, w2, url2 = await start_cluster(19320, warm=False)
    A2, B2, C2 = engs2["A"], engs2["B"], engs2["C"]
    await until(lambda: f2.state == "LOCK" and f2.ready, 10)
    for e in (A2, B2, C2):
        e.slow = 0.02
    ds1 = {"messages": m("cascade-stream"), "stream": True, "max_tokens": 140, "seed": 77}
    ds2 = {"messages": m("cascade-whole"), "max_tokens": 90, "seed": 78}
    t_s = asyncio.ensure_future(ask(s, url2, ds1))
    t_w = asyncio.ensure_future(ask(s, url2, ds2))
    await asyncio.sleep(0.5)
    await A2.kill()
    await until(lambda: f2.state == "HOMES-BC", 5)
    await asyncio.sleep(0.4)
    await B2.kill()
    st1, txt1, fin1, _ = await t_s
    st2, txt2, fin2, _ = await t_w
    await until(lambda: f2.state == "SOLO-C", 5)
    check("3-station cascading splice A -> B -> C (stream + whole): 100% intact text, zero lost/dup chars",
          st1 == 200 and txt1 == "".join(words(ds1)) and fin1 == "length"
          and st2 == 200 and txt2 == "".join(words(ds2))
          and f2.state == "SOLO-C" and f2.n["spliced"] >= 2,
          (f2.state, f2.n["spliced"], len(txt1), len("".join(words(ds1)))))
    nC0 = len(C2.reqs)
    st3, txt3, *_ = await ask(s, url2, {"messages": m("solo-c"), "stream": True, "max_tokens": 10, "seed": 99})
    check("3-station SOLO-C: subsequent request served by C alone, uncommanded",
          st3 == 200 and txt3 == "".join(words({"messages": m("solo-c"), "max_tokens": 10, "seed": 99}))
          and len(C2.reqs) == nC0 + 1 and not C2.reqs[nC0][0].startswith("k31c"))
    await stop_cluster(engs2, f2, runner2, w2)
    await s.close()
    print("FRONT NWAY: " + ("ALL PASS" if not fails else f"{fails} FAILED"), flush=True)
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    asyncio.run(main())
