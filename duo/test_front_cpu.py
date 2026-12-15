"""front.py against two stand-in engines, on the CPU (no GPU; run in the image, which has aiohttp):
   docker run --rm --network none -v <repo>:/r:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 -I /r/duo/test_front_cpu.py
Each stand-in streams the same words for the same request (as two engines in lockstep do), answers its control port,
ends a request some chunks after an abort command, and can be killed. Checked: the lockstep starts; every request goes
to both engines with one id and seed, its text whole; stop strings cut it in both stream and non-stream answers and abort
it on both engines; when A dies mid-answer the text goes on from B with nothing missing or twice; requests then go to B;
a refused request leaves no hole in the numbers; a client that goes away aborts (also one that waits for a whole
answer); at most MAX_SEQS at once; the warm-up comes first and ends the engines' long waits; requests the lockstep
cannot run are refused; after a mismatch new requests wait until the lockstep starts again; the copies are compared.
("FRONT: ALL PASS")"""
import asyncio
import json
import os
import random
import sys

import aiohttp
from aiohttp import web

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front as F  # noqa: E402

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
        self.reqs = []                         # (id, seed)
        self.cmds = []
        self.aborted = set()
        self.dead = False
        self.running = 0
        self.peak = 0
        self.slow = 0.005
        self.closed = set()                    # ids whose client (the front) closed the connection
        self.warm_ms = 60000
        self.unfinished = 0
        self.graces = []
        self.wrong = set()                     # prompts this engine answers differently

    async def start(self, port):
        app = web.Application()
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
        elif r.path == "/grace":
            self.warm_ms = d["ms"]
            self.graces.append((len(self.reqs), d["ms"]))
        else:
            self.cmds.append(d)
            self.aborted.add(d["abort"])
        return web.json_response({"ok": True})

    async def chat(self, r):
        d = await r.json()
        rid = d.get("request_id", "home")
        self.reqs.append((rid, d.get("seed"), d))
        if d["messages"][0]["content"].startswith("bad"):
            return web.json_response({"error": "bad"}, status=400)
        ws = words(d)
        if d["messages"][0]["content"] in self.wrong:
            ws[-1] = "different "
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            if not d.get("stream"):
                await asyncio.sleep(self.slow * len(ws))
                return web.json_response({"id": rid, "choices": [{"index": 0, "message": {"role": "assistant",
                                         "content": "".join(ws)}, "finish_reason": "length"}]})
            out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await out.prepare(r)
            n = len(ws)
            think = n // 3 if d.get("reasoning_effort") else 0
            for i, w in enumerate(ws):
                if self.dead:
                    r.transport.abort()
                    return out
                if rid in self.aborted and not hasattr(self, "_stop" + rid):
                    setattr(self, "_stop" + rid, i + 3)
                if getattr(self, "_stop" + rid, 1 << 30) <= i:
                    break
                k = "reasoning_content" if i < think else "content"
                ev = {"id": f"chatcmpl-{rid}", "object": "chat.completion.chunk", "created": 1, "model": "k",
                      "choices": [{"index": 0, "delta": {k: w}, "finish_reason": None}]}
                try:
                    await out.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                except (ConnectionError, RuntimeError):
                    self.closed.add(rid)
                    return out
                await asyncio.sleep(self.slow)
            fin = {"id": f"chatcmpl-{rid}", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            await out.write(b"data: " + json.dumps(fin).encode() + b"\n\n")
            if (d.get("stream_options") or {}).get("include_usage"):
                await out.write(b"data: " + json.dumps({"id": rid, "choices": [], "usage":
                                                       {"prompt_tokens": 3, "completion_tokens": n}}).encode() + b"\n\n")
            await out.write(b"data: [DONE]\n\n")
            await out.write_eof()
            return out
        finally:
            self.running -= 1


async def ask(sess, url, d, stop_after=None):
    """(status, text, reasoning, finish, raw events) of one request through the front."""
    async with sess.post(url + "/v1/chat/completions", json=d) as r:
        if not d.get("stream"):
            j = await r.json()
            m = (j.get("choices") or [{}])[0].get("message") or {}
            return r.status, m.get("content"), m.get("reasoning_content"), (j.get("choices") or [{}])[0].get(
                "finish_reason"), j
        text, reas, fin, evs = "", "", None, []
        async for line in r.content:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            evs.append(ev)
            for c in ev.get("choices") or []:
                text += c["delta"].get("content") or ""
                reas += c["delta"].get("reasoning_content") or ""
                fin = c.get("finish_reason") or fin
            if stop_after is not None and len(evs) >= stop_after:
                r.close()
                break
        return r.status, text, reas, fin, evs


async def main():
    A, B = Engine("A"), Engine("B")
    await A.start(19101)
    await B.start(19102)
    f = F.Front("http://127.0.0.1:19101", "http://127.0.0.1:19102", "http://127.0.0.1:19101", "http://127.0.0.1:19102", 4,
                warm=True)
    A.unfinished = 1                                         # (an earlier front's request, still being ended)
    f.sess = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))
    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", f.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 19100).start()
    url = "http://127.0.0.1:19100"
    w = asyncio.ensure_future(f.watch())
    s = aiohttp.ClientSession()

    async def health():
        async with s.get(url + "/duo/health") as r:
            return await r.json()

    async def until(cond, secs=10.0):
        t = asyncio.get_running_loop().time() + secs
        while not cond() and asyncio.get_running_loop().time() < t:
            await asyncio.sleep(0.05)
        return cond()
    m = lambda t: [{"role": "user", "content": t}]                                       # noqa: E731
    await asyncio.sleep(1.5)
    h = await health()
    st, *_ = await ask(s, url, {"messages": m("early"), "max_tokens": 5})
    check("an engine's old request holds the lockstep back; a client gets 503", h["state"] == "START" and not h["ready"]
          and st == 503, (h["state"], st))
    A.unfinished = 0
    await until(lambda: f.ready, 20)
    h = await health()
    check("the lockstep starts", h["state"] == "LOCK" and h["ready"] and A.mode == B.mode == "LOCK", h["state"])
    check("both engines given the same epoch", A.epoch == B.epoch, A.epoch)
    check("the warm-up first (25 requests on both), then the engines' long waits end", A.graces == [(25, 0)] and
          B.graces == [(25, 0)] and A.warm_ms == 0, (A.graces, B.graces))
    st, *_ = await ask(s, url, {"messages": m("two"), "max_tokens": 5, "n": 2})
    st2, *_ = await ask(s, url, {"messages": m("beam"), "max_tokens": 5, "use_beam_search": True})
    async with s.post(url + "/v1/responses", json={"input": "x"}) as r:
        st3 = r.status
    async with s.post(url + "/v1/completions", json={"prompt": ["a", "b"]}) as r:
        st4 = r.status
    check("what the lockstep cannot run is refused", (st, st2, st3, st4) == (400, 400, 404, 400) and len(A.reqs) == 25,
          (st, st2, st3, st4))
    # the thinking effort "medium" (pi's and Hermes' default), which Kimi K3.1's chat template refuses: "high" on both
    st, *_ = await ask(s, url, {"messages": m("effort"), "max_tokens": 5, "reasoning_effort": "medium",
                                "chat_template_kwargs": {"thinking_effort": "medium"}})
    got = [(e.reqs[-1][2].get("reasoning_effort"),
            (e.reqs[-1][2].get("chat_template_kwargs") or {}).get("thinking_effort")) for e in (A, B)]
    h = await health()
    check("thinking effort medium: both engines get high, in both fields, and it is counted", st == 200 and
          got == [("high", "high"), ("high", "high")] and h["counters"].get("effort_mapped") == 1, (st, got))
    st, *_ = await ask(s, url, {"messages": m("effort low"), "max_tokens": 5, "reasoning_effort": "low"})
    check("thinking effort low: as sent", st == 200 and A.reqs[-1][2].get("reasoning_effort") == "low" and
          (await health())["counters"].get("effort_mapped") == 1, A.reqs[-1][2].get("reasoning_effort"))

    st, text, reas, fin, _ = await ask(s, url, {"messages": m("hello"), "stream": True, "max_tokens": 50})
    d = A.reqs[-1][2]
    check("a streamed answer is whole", text == "".join(words(d)) and fin == "length", (len(text), fin))
    check("both engines got it with one id and seed", A.reqs[-1][:2] == B.reqs[-1][:2], A.reqs[-1][:2])
    st, text, reas, fin, _ = await ask(s, url, {"messages": m("plain"), "max_tokens": 20, "seed": 9})
    check("a non-streaming answer", text == "".join(words({"messages": m("plain"), "max_tokens": 20, "seed": 9})))
    st, text, reas, fin, _ = await ask(s, url, {"messages": m("null seed"), "max_tokens": 20, "seed": None})
    check("an explicit null seed: both engines get the front's own seed", A.reqs[-1][1] is not None and
          A.reqs[-1][:2] == B.reqs[-1][:2], A.reqs[-1][:2])

    # stop strings
    d = {"messages": m("stop me"), "stream": True, "max_tokens": 80, "seed": 4}
    full = "".join(words(d))
    target = full.split(" ")[40] + " " + full.split(" ")[41][:3]
    st, text, reas, fin, evs = await ask(s, url, dict(d, stop=target))
    want = full[:full.find(target)]
    rid = A.reqs[-1][0]
    check("a stop string cuts a stream", text == want and fin == "stop", (repr(text[-30:]), repr(want[-30:]), fin))
    await asyncio.sleep(0.5)
    check("the stop aborts it on both engines", any(c["abort"] == rid for c in A.cmds) and
          any(c["abort"] == rid for c in B.cmds), (A.cmds, B.cmds))
    check("the engines were not asked to stop themselves", "stop" not in A.reqs[-1][2])
    st, text, reas, fin, _ = await ask(s, url, dict(d, stop=[target], stream=False))
    check("a stop string cuts a non-streaming answer", text == want and fin == "stop", (repr(text[-30:]), fin))
    st, text, reas, fin, _ = await ask(s, url, dict(d, stop=["zzz nope"], reasoning_effort="high"))
    check("a stop string that never comes: the whole answer", reas + text == full, (len(reas), len(text)))

    # a refused request leaves no hole: its number is used up as an empty command
    n0 = f.cmd
    st, *_ = await ask(s, url, {"messages": m("bad request"), "stream": True, "max_tokens": 5})
    check("a refused request: 400", st == 400, st)
    check("its command number is used up on both engines", any(c["n"] == n0 + 1 for c in A.cmds) and
          any(c["n"] == n0 + 1 for c in B.cmds), (n0 + 1, A.cmds[-1:]))

    # a client that goes away
    st, text, *_ = await ask(s, url, {"messages": m("leaving"), "stream": True, "max_tokens": 200}, stop_after=10)
    await asyncio.sleep(0.6)
    rid = A.reqs[-1][0]
    check("a client that goes away: aborted on both engines", any(c["abort"] == rid for c in A.cmds) and
          any(c["abort"] == rid for c in B.cmds))

    # a client that goes away before a whole (non-streaming) answer
    A.slow = B.slow = 0.02
    n0 = len(A.reqs)
    t = asyncio.ensure_future(ask(s, url, {"messages": m("leaving early"), "max_tokens": 300}))
    await asyncio.sleep(0.3)
    t.cancel()
    rid = A.reqs[n0][0]
    ok = await until(lambda: any(c["abort"] == rid for c in A.cmds) and any(c["abort"] == rid for c in B.cmds), 4)
    check("a client that leaves before a whole answer: aborted on both engines", ok)
    await until(lambda: not f.live, 10)

    # a mismatch: both engines home; new requests wait, the lockstep starts again
    A.slow = B.slow = 0.01
    same0, e0 = f.n["same"], f.n["epochs"]
    t1 = asyncio.ensure_future(ask(s, url, {"messages": m("running"), "stream": True, "max_tokens": 300, "seed": 5}))
    await asyncio.sleep(0.4)
    A.mode = B.mode = "HOME"
    await until(lambda: f.state == "HOMES", 5)
    n0 = len(A.reqs) + len(B.reqs)
    t2 = asyncio.ensure_future(ask(s, url, {"messages": m("waits"), "max_tokens": 10, "seed": 6}))
    await asyncio.sleep(0.5)
    held = len(A.reqs) + len(B.reqs) == n0
    st, text, *_ = await t1
    st2, text2, *_ = await t2
    check("a mismatch: the running answer ends on A, the new one waits for the lockstep", held and
          text == "".join(words({"messages": m("running"), "max_tokens": 300, "seed": 5})) and
          text2 == "".join(words({"messages": m("waits"), "max_tokens": 10, "seed": 6})) and f.state == "LOCK" and
          f.n["epochs"] == e0 + 1 and A.reqs[-1][0].startswith("k31c"), (held, f.state, f.n["epochs"] - e0))

    # the copies compared
    await until(lambda: not f.live, 10)
    same0, diff0 = f.n["same"], f.n["differ"]
    await ask(s, url, {"messages": m("alike"), "max_tokens": 10, "seed": 6})
    await ask(s, url, {"messages": m("alike"), "max_tokens": 10, "seed": 6, "stream": True})
    B.wrong.add("unlike")
    await ask(s, url, {"messages": m("unlike"), "max_tokens": 10, "seed": 6, "stream": True})
    await until(lambda: not f.live, 10)
    check("the two copies of an answer are compared", (f.n["same"] - same0, f.n["differ"] - diff0) == (2, 1),
          (f.n["same"] - same0, f.n["differ"] - diff0))

    # at most 4 at once
    A.slow = B.slow = 0.003
    A.peak = 0
    rs = await asyncio.gather(*(ask(s, url, {"messages": m(f"c{i}"), "stream": True, "max_tokens": 60, "seed": i})
                                for i in range(7)))
    ok = all(t == "".join(words({"messages": m(f"c{i}"), "max_tokens": 60, "seed": i})) for i, (_s, t, *_x) in
             enumerate(rs))
    check("7 at once: all whole, at most 4 running", ok and A.peak <= 4, A.peak)

    # A dies mid-answer: the client's answer goes on from B, exactly
    A.slow = B.slow = 0.02
    d = {"messages": m("long one"), "stream": True, "max_tokens": 120, "seed": 77}
    task = asyncio.ensure_future(ask(s, url, d))
    d2 = {"messages": m("another"), "max_tokens": 60, "seed": 78}
    task2 = asyncio.ensure_future(ask(s, url, d2))
    await asyncio.sleep(0.9)
    await A.kill()
    st, text, reas, fin, evs = await task
    check("A dies mid-answer: the text goes on from B, whole", text == "".join(words(d)) and fin == "length",
          (len(text), len("".join(words(d))), fin))
    st, text2, *_ = await task2
    check("... and a non-streaming one too", text2 == "".join(words(d2)), (text2 or "")[:40])
    await asyncio.sleep(1.5)
    h = await health()
    check("the front serves on one station", h["state"] == "SOLO-B" and h["counters"]["spliced"] >= 1, (h["state"],
          h["counters"]))
    n = len(B.reqs)
    st, text, reas, fin, _ = await ask(s, url, {"messages": m("after"), "stream": True, "max_tokens": 10, "seed": 1})
    check("a new request goes to B alone, uncommanded", text == "".join(words({"messages": m("after"), "max_tokens": 10,
          "seed": 1})) and not B.reqs[n][0].startswith("k31c"), B.reqs[n][0] if len(B.reqs) > n else None)
    w.cancel()
    print("FRONT: ALL PASS" if not fails else f"FRONT: {fails} FAILED", flush=True)
    os._exit(1 if fails else 0)


asyncio.run(main())
