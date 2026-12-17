"""The front: one OpenAI-compatible service over N >= 2 stations' engines (default two: A and B; docs/release-architecture.md section 13).

Normal state, the lockstep: every completion request is a numbered command (engine/k31_engine/lsadmit.py). The front
sends it to every engine under one id (k31cN-...) and one seed; the client gets the primary station's (A's) answer.
Every other station's copy is the same token by token and is read along: if the primary dies mid-answer, the client's
answer splices once onto the first surviving home-capable copy at the same character, and every other copy of every
running request is closed immediately (once stations leave the lockstep they run as independent homes and diverge, so a
request splices at most once). Stop strings stay with the front (an engine's API server would end a request at a
different step on each station): it takes them off the request, finds them in the text, and sends every engine an abort
command; a client that goes away sends the same command. The engines stop only on tokens, which every station reaches at
the same forward.

When a station dies, or the stations' inputs ever differ (all engines leave the lockstep), surviving engines go on as
homes (engine/k31_engine/duomode.py): running answers keep only the copy being read (or the single splice target if its
station died) and new requests go to one station each. After a mismatch new requests wait (up to HOLD_S) for the running
ones to end, then the lockstep starts again. After a death the surviving station(s) serve without it (docs/operations.md).

Before the first request, with --warm: a few requests of its own (the engines compile and load kernels on their first
requests, each in its own time; their receives wait longer until then: K31_DUO_WARM_MS, POST /grace).

  python3 -I front.py --port 8113 --a URL --b URL --a-ctl URL --b-ctl URL [--host 127.0.0.1] [--max 8] [--homes AB]
                      [--warm]        (two-station CLI; --homes: stations that may serve alone, default all roles)
  python3 -I front.py --port 8113 --engines URL1,URL2,... --ctls CTL1,CTL2,... [--roles A,B,C,...] [--homes A,B,C]
  GET /duo/health: the state, the engines' states, the counters

Served: POST /v1/chat/completions and /v1/completions (one prompt, one answer each), POST /tokenize and /detokenize,
every GET (from one engine).

Thinking effort: "medium" (pi's and Hermes Agent's default) is sent to both engines as "high" (EFFORT_MEDIUM_AS); Kimi
K3.1's chat template takes low, high and max, and failed a "medium" request with HTTP 500.

Images (engines started with VISION=1): an image a request links to (http or https) is fetched once, here, and goes to
every engine inside the request as a data URL, so all stations read the same bytes (each fetching it could see different
ones, or fail alone). At most DUO_IMAGE_MAX_MB (20) an image, DUO_IMAGE_FETCH_S (20) seconds to fetch it; a link that
cannot be fetched is refused with HTTP 400. DUO_TEST_SKEW=1 (tests only): a request with the header X-Duo-Test-Skew
gives the second engine (B) a copy of its first image with one pixel changed, so that the stations' inputs differ on
purpose."""
import argparse
import asyncio
import base64
import io
import json
import os
import time
import uuid

import aiohttp
from aiohttp import web

HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}
TEXT = ("reasoning_content", "reasoning", "content")          # a delta's text fields, in the order they are generated
GEN = ("/v1/chat/completions", "/v1/completions")
PASS_POST = ("/tokenize", "/detokenize", "/v1/tokenize", "/v1/detokenize")
HOLD_S = 60.0                # after a mismatch: how long new requests wait for the running ones before they start apart
IMAGE_MAX = int(float(os.environ.get("DUO_IMAGE_MAX_MB", "20")) * (1 << 20))
IMAGE_FETCH_S = float(os.environ.get("DUO_IMAGE_FETCH_S", "20"))
TEST_SKEW = os.environ.get("DUO_TEST_SKEW", "0") == "1"
# The thinking effort "medium" (pi's and Hermes Agent's default) goes to both engines as this. Kimi K3.1's chat template
# (the checkpoint's encoding_k3.py) takes low, high and max; vLLM's renderer lets "medium" through and the template's
# assertion then failed the request with HTTP 500 on both stations.
EFFORT_MEDIUM_AS = "high"


class Refused(RuntimeError):
    """An error event in an engine's stream before any token: the engine is alive and refused the request itself
    (vLLM's checks after its HTTP 200). Both engines refuse alike, so it is the client's error, not a station's."""


class Reply:
    """One engine's answer to one request, read to its end in the background (never cut short by the front: a closed
    connection would abort the request at a different step on each station)."""

    def __init__(self, resp, stream: bool):
        self.r, self.status = resp, resp.status
        self.stream = stream and resp.status < 400
        self.events = []                       # (raw bytes, event) of a stream, as they came
        self.got = {}                          # text so far: field -> str; ("tool", i) -> {"id", "name", "args"}
        self.finish = self.usage = None
        self.body = None                       # a non-streaming answer's body
        self.error = None
        self.done = False
        self._new = asyncio.Event()
        self.task = asyncio.ensure_future(self._pump())

    def _tick(self) -> None:
        self._new.set()
        self._new = asyncio.Event()

    async def _pump(self) -> None:
        try:
            if not self.stream:
                self.body = await self.r.read()
                return
            buf, ended = b"", False
            async for chunk in self.r.content.iter_any():
                buf += chunk
                while b"\n\n" in buf:
                    raw, buf = buf.split(b"\n\n", 1)
                    if not raw.strip().startswith(b"data:"):
                        continue
                    data = raw.strip()[5:].strip()
                    if data == b"[DONE]":
                        ended = True
                        continue
                    ev = json.loads(data)
                    if "error" in ev:
                        raise (Refused if not self.got else RuntimeError)(str(ev["error"]))
                    self._take(ev)
                    self.events.append((raw + b"\n\n", ev))
                    self._tick()
            if not ended:
                raise RuntimeError("the stream ended without [DONE]")
        except Exception as ex:                              # noqa: BLE001
            self.error = ex
        finally:
            self.done = True
            self._tick()
            self.r.release()

    def _take(self, ev: dict) -> None:
        for c in ev.get("choices") or []:
            delta = c.get("delta") if c.get("delta") is not None else {"content": c.get("text")}
            for k in TEXT:
                if delta.get(k):
                    self.got[k] = self.got.get(k, "") + delta[k]
            for t in delta.get("tool_calls") or []:
                f = t.get("function") or {}
                tc = self.got.setdefault(("tool", t.get("index", 0)), {"id": t.get("id"), "name": "", "args": ""})
                tc["id"] = tc["id"] or t.get("id")
                tc["name"] = tc["name"] or f.get("name") or ""
                tc["args"] += f.get("arguments") or ""
            if c.get("finish_reason"):
                self.finish = c["finish_reason"]
        if ev.get("usage"):
            self.usage = ev["usage"]

    def said(self) -> dict:
        """What the answer says, without what differs between two engines anyway (ids, times)."""
        if self.stream:
            got = dict(self.got)
        else:
            got = {}
            try:
                d = json.loads(self.body or b"{}")
                for c in d.get("choices") or []:
                    m = c.get("message") or {"content": c.get("text")}
                    got.update({k: m[k] for k in TEXT if m.get(k)})
                    for i, t in enumerate(m.get("tool_calls") or []):
                        f = t.get("function") or {}
                        got[("tool", i)] = {"name": f.get("name"), "args": f.get("arguments")}
            except (ValueError, AttributeError):
                got = {"content": self.body}
        return {k: {"name": v.get("name"), "args": v.get("args")} if isinstance(v, dict) else v for k, v in got.items()}

    async def follow(self):
        """The events, one by one, as they come; raises the stream's error at its end."""
        i = 0
        while True:
            new = self._new
            while i < len(self.events):
                yield self.events[i]
                i += 1
            if self.done:
                break
            if new is self._new:
                await new.wait()
        if self.error is not None:
            raise self.error


class Front:
    def __init__(self, a_url: str = None, b_url: str = None, a_ctl: str = None, b_ctl: str = None,
                 max_seqs: int = 4, homes=None, warm: bool = False, *,
                 engines=None, ctls=None, roles=None):
        if engines is not None:
            if isinstance(engines, dict):
                self.roles = tuple(roles) if roles is not None else tuple(engines.keys())
                if len(self.roles) < 2 or len(set(self.roles)) != len(self.roles):
                    raise ValueError(f"Front: need at least 2 distinct roles, got {self.roles!r}")
                if not isinstance(ctls, dict) or any(s not in engines or s not in ctls for s in self.roles):
                    raise ValueError(f"Front: engines and ctls dicts must cover all roles {self.roles!r}")
                self.url = {s: engines[s].rstrip("/") for s in self.roles}
                self.ctl = {s: ctls[s].rstrip("/") for s in self.roles}
            else:
                eng = list(engines)
                ctl = list(ctls) if ctls is not None else []
                if len(eng) < 2 or len(ctl) != len(eng):
                    raise ValueError(f"Front: need >= 2 engines and matching ctls (got {len(eng)} and {len(ctl)})")
                self.roles = tuple(roles) if roles is not None else tuple(chr(65 + i) for i in range(len(eng)))
                if len(self.roles) != len(eng) or len(set(self.roles)) != len(self.roles):
                    raise ValueError(f"Front: roles {self.roles!r} must be {len(eng)} distinct names")
                self.url = {s: u.rstrip("/") for s, u in zip(self.roles, eng)}
                self.ctl = {s: u.rstrip("/") for s, u in zip(self.roles, ctl)}
        else:
            if not all((a_url, b_url, a_ctl, b_ctl)):
                raise ValueError("Front: pass a_url/b_url/a_ctl/b_ctl or engines=/ctls=")
            self.roles = ("A", "B") if roles is None else tuple(roles)
            if len(self.roles) != 2 or self.roles[0] == self.roles[1]:
                raise ValueError(f"Front: expected 2 distinct roles, got {self.roles!r}")
            self.url = {self.roles[0]: a_url.rstrip("/"), self.roles[1]: b_url.rstrip("/")}
            self.ctl = {self.roles[0]: a_ctl.rstrip("/"), self.roles[1]: b_ctl.rstrip("/")}
        self.max = max_seqs
        if homes is None:
            self.may_home = self.roles
        elif isinstance(homes, str):
            if "," in homes:
                raw_homes = tuple(x.strip() for x in homes.split(",") if x.strip())
            elif homes in self.roles:
                raw_homes = (homes,)
            else:
                raw_homes = tuple(homes)
            self.may_home = tuple(dict.fromkeys(raw_homes))
        else:
            self.may_home = tuple(dict.fromkeys(homes))
        if any(s not in self.roles for s in self.may_home):
            raise ValueError(f"Front: homes {self.may_home!r} must be a subset of roles {self.roles!r}")
        self.warm = warm
        self.ready = not warm                  # the warm-up is over (or none asked for)
        self.state = "START"                   # START, LOCK, HOMES, HOMES-<up>, SOLO-<up>, DOWN
        self.split = False                     # HOMES: the stations' copies of the requests in flight have parted
        self.down = set()
        self.cmd = 0                           # the last command's number
        self.ended = 0                         # the last command that ended an earlier front's requests (lsadmit's end)
        self.test_hooks = False                # POST /duo/test/drop (duo/sim and windows only)
        self.epoch = 0
        self.live = {}                         # id -> {"to": (role, ...), "t0", "n", "epoch", "reps", "read"} in flight
        self.homes = {s: 0 for s in self.roles}
        self.turn = 0
        self.order = asyncio.Lock()            # commands leave in the order of their numbers
        self.slots = asyncio.Semaphore(max_seqs)
        self.eng = {s: {} for s in self.roles} # the engines' control states, as last read
        # same / differ: requests whose copies across all stations said the same / did not (read to their ends in LOCK)
        self.n = {"requests": 0, "commands": 0, "aborts": 0, "stops": 0, "spliced": 0, "failed": 0, "epochs": 0,
                  "left_lockstep": 0, "same": 0, "differ": 0, "effort_mapped": 0}
        self.log = []
        self.sess = None

    def note(self, text: str) -> None:
        self.log = (self.log + [(round(time.time(), 1), text)])[-50:]
        print(f"{time.strftime('%F %T')} front: {text}", flush=True)

    # ------------------------------------------------------------------------------------------ the engines
    async def ctl_get(self, s: str) -> dict:
        async with self.sess.get(self.ctl[s] + "/state", timeout=aiohttp.ClientTimeout(total=3)) as r:
            return await r.json()

    async def ctl_post(self, s: str, path: str, body: dict) -> dict:
        async with self.sess.post(self.ctl[s] + path, json=body, timeout=aiohttp.ClientTimeout(total=5)) as r:
            return await r.json()

    async def both(self, path: str, body: dict) -> list:
        """A control command to every engine that is up."""
        ss = [s for s in self.roles if s not in self.down]
        rs = await asyncio.gather(*(self.ctl_post(s, path, body) for s in ss), return_exceptions=True)
        for s, r in zip(ss, rs):
            if isinstance(r, Exception):
                self.note(f"{path} {body} to engine {s}: {r!r}")
        return rs

    async def alive(self, s: str) -> bool:
        try:
            async with self.sess.get(self.url[s] + "/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                return r.status == 200
        except Exception:                                    # noqa: BLE001
            return False

    async def start_lockstep(self) -> None:
        """Every engine idle and answering: an epoch, then the lockstep."""
        N = len(self.roles)
        st = await asyncio.gather(*(self.ctl_get(s) for s in self.roles), return_exceptions=True)
        if any(isinstance(x, Exception) for x in st):
            return
        adm = [x.get("admit") or {} for x in st]
        base = max(int(a.get(k) or 0) for a in adm for k in ("have", "applied", "end_upto"))
        if self.cmd < base:                      # an earlier front's numbers: this one's go on above them, with a gap for
            self.cmd = base + 64                 # any it sent that no station has yet (they end on arrival: lsadmit)
        if any(int(a.get("requests") or 0) > 0 for a in adm):
            # an earlier front's requests, still running: in the lockstep all engines end them at one numbered command
            # (their API servers only marked them: lsadmit's orphans); else they end on each station by themselves
            if all(x.get("mode") == "LOCK" for x in st) and self.ended < self.cmd:
                n = self.cmd + 1
                rs = await self.both("/cmd", {"n": n, "end": n - 1})
                if not any(isinstance(x, Exception) for x in rs) and len(rs) == N:
                    self.cmd = self.ended = n
                    self.note(f"an earlier front's requests in the lockstep ({[int(a.get('requests') or 0) for a in adm]}): "
                              f"command {n} ends every one numbered {n - 1} or lower")
            return
        seq0 = max(int(x.get("seq") or 0) for x in st) + 1
        self.epoch += 1
        rs = await self.both("/epoch", {"n": self.epoch, "seq0": seq0, "cmd0": self.cmd + 1})
        if any(isinstance(x, Exception) for x in rs) or len(rs) < N:
            return
        self.n["epochs"] += 1
        self.split = False
        self.note(f"{self.state} -> LOCK (epoch {self.epoch}, commands from {self.cmd + 1})")
        self.state = "LOCK"
        self.ready = not (self.warm and any(int(x.get("warm_ms") or 0) > 0 for x in st))   # (their first requests)
        if not self.ready:
            await self.warm_up()

    async def warm_up(self) -> None:
        """The first requests, the front's own: a short one, prompts of sizes that between them use every kernel of the
        expert layers (compiled once on a station, for up to ten minutes; a few seconds at later starts), four at once,
        and a long prompt beside a running answer; then the engines' receives wait no longer than set (POST /grace).
        Clients' requests wait meanwhile."""
        t0 = time.time()
        say = lambda text, n: {"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": text}],   # noqa: E731
                               "max_tokens": n, "temperature": 0, "reasoning_effort": "none"}
        long = "The harbour log lists tides, ferries and boats. " * 1000
        try:
            await self.ask(say("Say hello.", 32))
            # (tokens, about: an expert kernel serves chunks from some size to about twice it, where those sizes lie
            # depending on the layer; a chunk is read in multiples of 64 rows and a rest)
            for n in (60, 100, 140, 200, 270, 340, 460, 600, 800, 1060, 1400, 1900, 2500, 3300, 4400, 5800, 7600, 9000):
                await self.ask(say(f"Page {n}. " + "The harbour log lists tides, ferries and boats. " * (n // 10) +
                                   "Say yes.", 2))
                if time.time() - t0 > 60:
                    self.note(f"warm-up: compiling ({time.time() - t0:.0f} s)")
            await asyncio.gather(*(self.ask(say(f"Count from {i} to {i + 60}.", 150)) for i in (1, 100, 200, 300)))
            one = asyncio.ensure_future(self.ask(say("Count from 1 to 300, separated by spaces.", 600)))
            await asyncio.sleep(2)
            await self.ask(say(long + "How many times is the word ferries in the text above? Answer with a number.", 8))
            await one
        except Exception as ex:                              # noqa: BLE001
            self.note(f"the warm-up failed: {ex!r}")
            self.state = "START"                             # (tried again; what the engines say is in /duo/health)
            await asyncio.sleep(5)
            return
        for r in await self.both("/grace", {"ms": 0}):
            if isinstance(r, Exception):
                return
        self.ready = True
        self.note(f"warm-up: {time.time() - t0:.0f} s; ready")

    async def ask(self, d: dict) -> None:
        """One request of the front's own, through the lockstep."""
        rid, posts = await self.issue("/v1/chat/completions", dict(d))
        reps = await self.collect(rid, posts)
        await self.settle(rid, reps)
        for x in reps.values():                              # (a 4xx: the engines' limits are smaller than it, fine)
            if x.error is not None or x.status >= 500:
                raise RuntimeError(f"status {x.status}: {x.error or (x.body or b'')[:200]}")
        if not reps:
            raise RuntimeError("no station took it")

    async def watch(self) -> None:
        while True:
            await asyncio.sleep(1)
            try:
                up = dict(zip(self.roles, await asyncio.gather(*(self.alive(s) for s in self.roles))))
                for s in self.roles:
                    if up[s]:
                        try:
                            self.eng[s] = await self.ctl_get(s)
                        except Exception:                    # noqa: BLE001
                            pass
                if self.state == "START":
                    if all(up.values()) and not self.live:
                        self.down.clear()
                        await self.start_lockstep()
                    continue                                 # (a station lost meanwhile shows in the next turn)
                for s in self.roles:
                    if not up[s] and s not in self.down:
                        self.lost(s, "it stopped answering")
                    elif up[s] and s in self.down and self.state == "DOWN":
                        self.down.discard(s)
                        self.leave(f"engine {s} answers again")
                if self.state == "LOCK" and all(self.eng[s].get("mode") == "HOME" and
                                                not self.eng[s].get("epoch_pending") for s in self.roles):
                    self.split = True
                    why = next((self.eng[s].get("left_lock") for s in self.roles if self.eng[s].get("left_lock")), None)
                    who = "both engines" if len(self.roles) == 2 else "all engines"
                    self.leave(f"{who} left it: {why}")
                if not self.live and (self.state == "HOMES" or
                                      ((self.state.startswith("SOLO") or self.state.startswith("HOMES-")) and
                                       all(up.values()) and all(self.eng[s].get("paired") for s in self.roles))):
                    self.down.clear()
                    await self.start_lockstep()
            except Exception as ex:                          # noqa: BLE001
                self.note(f"watch: {ex!r}")

    def lost(self, s: str, why) -> None:
        if s in self.down:
            return
        self.down.add(s)
        if self.state == "LOCK":
            for o in self.roles:                             # surviving engines: home before their next forward
                if o not in self.down:                       # (their receives would wait for the dead one)
                    asyncio.ensure_future(self.ctl_post(o, "/home", {}))
        self.leave(f"engine {s}: {why}")

    def _drop_others(self, r: dict, keep: tuple) -> None:
        """Close/cancel every copy of request `r` except the roles in `keep`."""
        dropped = r.setdefault("dropped", set())
        reps = r.get("reps") or {}
        posts = r.get("posts") or {}
        for s in r.get("to") or ():
            if s in keep or s in dropped:
                continue
            dropped.add(s)
            if s in reps:
                reps[s].r.close()
            elif s in posts and not posts[s].done():
                posts[s].cancel()

    def _trim(self, r: dict) -> None:
        """Out of LOCK (mismatch or station loss): keep at most one surviving copy per running request (never closing
        the copy currently being read) and close all other copies immediately."""
        if "reps" not in r:                                  # home() request: already single-station
            return
        read = r.get("read")
        if self.split:                                       # mismatch: keep only the copy being read, never close it
            keep = read if read is not None else r.get("keep") or (r["to"][0] if r.get("to") else None)
            r["keep"] = keep
            r["trimmed"] = True
            self._drop_others(r, (keep,) if keep is not None else ())
            return
        if not r.get("trimmed"):
            r["trimmed"] = True
            to = r.get("to") or ()
            if read is not None and read not in self.down:
                r["keep"] = read
            elif read is None and to and to[0] not in self.down:
                r["keep"] = to[0]
            else:
                r["keep"] = next((s for s in self.roles if s in to and s not in self.down
                                  and s not in r.get("dropped", ()) and s in self.may_home), None)
        keep_roles = tuple(s for s in (read, r.get("keep")) if s is not None)
        self._drop_others(r, keep_roles)

    def leave(self, why: str) -> None:
        was = self.state
        up = [s for s in self.roles if s not in self.down]
        if not up:
            self.state = "DOWN"
        elif len(up) == 1:
            self.state = f"SOLO-{up[0]}"
        elif len(up) < len(self.roles):
            self.state = "HOMES-" + "".join(up)
        else:
            self.state = "HOMES"
        if was == "LOCK":
            self.n["left_lockstep"] += 1
        self.note(f"{was} -> {self.state}: {why}")
        for r in list(self.live.values()):
            self._trim(r)

    # ------------------------------------------------------------------------------------------ requests
    async def handle(self, request: web.Request) -> web.StreamResponse:
        if request.path == "/duo/health":
            return web.json_response(self.health())
        if request.path == "/duo/test/drop" and self.test_hooks:     # (tests: one station's connections dropped)
            s = (await request.json()).get("station", self.roles[1])
            n = 0
            for r in list(self.live.values()):
                x = (r.get("reps") or {}).get(s)
                if x is not None and not x.done:
                    x.r.close()
                    n += 1
            self.note(f"test: {n} connections to engine {s} dropped")
            return web.json_response({"dropped": n})
        body = await request.read()
        if request.method != "POST" or request.path not in GEN:
            if request.method not in ("GET", "HEAD", "OPTIONS") and request.path not in PASS_POST:
                return error(404, f"{request.method} {request.path} is not served")
            live_s = next((s for s in self.roles if s not in self.down), self.roles[-1])
            return await self.forward(live_s, request, body)
        try:
            d = json.loads(body)
            assert isinstance(d, dict)
        except (ValueError, AssertionError):
            return error(400, "invalid JSON")
        why = refusal(d)
        if why:
            return error(400, why)
        why = await self.inline_images(d)
        if why:
            return error(400, why)
        if effort(d):
            self.n["effort_mapped"] += 1
        if TEST_SKEW and request.headers.get("X-Duo-Test-Skew"):
            d["_k31_skew"] = True
        if self.state == "START" or not self.ready and self.state == "LOCK":
            who = "the two stations" if len(self.roles) == 2 else f"the {len(self.roles)} stations"
            return error(503, f"starting: {who} are not ready yet", {"Retry-After": "5"})
        self.n["requests"] += 1
        async with self.slots:                               # (at most `max` at once; more wait here)
            await self.gate()
            if self.state == "DOWN":
                return error(503, "both stations are down" if len(self.roles) == 2 else "all stations are down")
            if self.state == "LOCK":
                # shielded: the answer is read to its end even if the client goes away
                return await asyncio.shield(asyncio.ensure_future(self.lockstep(request, d)))
            return await self.home(request, d)

    async def inline_images(self, d: dict):
        """Every image a chat request links to (http or https), fetched once and put into the request as a data URL:
        both engines then read the same bytes. None, or why the request cannot be taken."""
        got = {}
        for part in image_parts(d):
            iu = part.get("image_url")
            url = iu.get("url") if isinstance(iu, dict) else iu
            if not isinstance(url, str) or not url[:8].lower().startswith(("http://", "https://")):
                continue
            if url not in got:
                try:
                    got[url] = await self.fetch_image(url)
                except Exception as ex:                      # noqa: BLE001
                    return f"could not fetch the image {url[:200]}: {ex}"
            if isinstance(iu, dict):
                iu["url"] = got[url]
            else:
                part["image_url"] = got[url]
        return None

    async def fetch_image(self, url: str) -> str:
        async with self.sess.get(url, timeout=aiohttp.ClientTimeout(total=IMAGE_FETCH_S)) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}")
            ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if not ctype.startswith("image/"):
                raise RuntimeError(f"not an image ({ctype or 'no content type'})")
            data = bytearray()
            async for chunk in r.content.iter_chunked(1 << 16):     # (to its end: one read may return part of it)
                data += chunk
                if len(data) > IMAGE_MAX:
                    raise RuntimeError(f"larger than {IMAGE_MAX / (1 << 20):g} MB (DUO_IMAGE_MAX_MB)")
        return f"data:{ctype};base64,{base64.b64encode(bytes(data)).decode()}"

    async def gate(self) -> None:
        """Both stations up but apart (after a mismatch): wait a while for the running requests to end, so that the
        lockstep starts again (watch) instead of never finding a moment without requests."""
        t0 = time.time()
        while self.state == "HOMES" and time.time() - t0 < HOLD_S:
            await asyncio.sleep(0.2)

    async def home(self, request: web.Request, d: dict) -> web.StreamResponse:
        s = self.pick()
        if s is None:
            return error(503, "the station that can serve alone is down")
        rid = f"k31h-{uuid.uuid4().hex[:12]}"
        d.pop("_k31_skew", None)                             # (the skew test is the lockstep's)
        self.homes[s] += 1
        self.live[rid] = {"to": (s,), "t0": time.time()}
        try:
            return await self.forward(s, request, json.dumps(d).encode())
        finally:
            self.homes[s] -= 1
            self.live.pop(rid, None)

    def pick(self):
        """The station of a request that goes to one alone: the one with fewer, of those that can."""
        ok = [s for s in self.may_home if s not in self.down]
        self.turn += 1
        if not ok:
            return None
        n = len(ok)
        return ok[min(range(n), key=lambda i: (self.homes[ok[i]], (i - self.turn + 1) % n))]

    async def forward(self, s: str, request: web.Request, body: bytes) -> web.StreamResponse:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        async with self.sess.request(request.method, self.url[s] + request.path_qs, data=body, headers=headers) as pr:
            out = web.StreamResponse(status=pr.status,
                                     headers={k: v for k, v in pr.headers.items() if k.lower() not in HOP})
            await out.prepare(request)
            async for chunk in pr.content.iter_any():
                await out.write(chunk)
            await out.write_eof()
            return out

    async def lockstep(self, request: web.Request, d: dict) -> web.StreamResponse:
        stops = d.get("stop")
        stops = [stops] if isinstance(stops, str) else [x for x in (stops or []) if isinstance(x, str) and x]
        b = dict(d)
        if stops:                                            # the front's: both engines stream, so it sees the text
            b.pop("stop")
            b.pop("include_stop_str_in_output", None)
            b["stream"] = True
            b["stream_options"] = dict(b.get("stream_options") or {}, include_usage=True)
        rid, posts = await self.issue(request.path, b)
        w, reps = asyncio.ensure_future(self.client(request, rid)), {}
        try:
            reps = await self.collect(rid, posts)
            src = next((reps[s] for s in self.roles if s in reps), None)
            if src is None:
                return error(502, "no station took the request")
            if src.status >= 400:
                await src.task
                return web.Response(status=src.status, body=src.body or b"", content_type="application/json")
            return await Relay(self, request, d, rid, stops, reps).run()
        finally:
            w.cancel()
            asyncio.ensure_future(self.settle(rid, reps))

    async def issue(self, path: str, b: dict):
        """A request as the next command, to every engine that is up: (its id, the engines' answers to come)."""
        async with self.order:
            self.cmd += 1
            n = self.cmd
            rid = f"k31c{n}-{uuid.uuid4().hex[:12]}"
            b["request_id"] = rid
            if b.get("seed") is None:                  # (also an explicit null: vLLM would draw a seed of its own on
                b["seed"] = 1000003 * n + 17           # each station, and the stations would sample differently)
            skew = b.pop("_k31_skew", False)
            body = json.dumps(b).encode()
            skew_role = self.roles[1]
            bodies = {s: skewed(b) if skew and s == skew_role else body for s in self.roles}
            self.n["commands"] += 1
            posts = {s: asyncio.ensure_future(self.post(s, path, bodies[s], bool(b.get("stream")))) for s in self.roles
                     if s not in self.down}
            self.live[rid] = {"to": tuple(posts), "t0": time.time(), "n": n, "epoch": self.epoch,
                              "posts": posts, "reps": {}, "read": None, "keep": None, "dropped": set(),
                              "trimmed": False}
        return rid, posts

    async def collect(self, rid: str, posts: dict) -> dict:
        """The engines' answers, as they start (a whole answer: once it is there)."""
        r = self.live[rid]
        reps = r["reps"]
        for s, p in posts.items():
            try:
                rep = await p
            except asyncio.CancelledError:
                if s in r["dropped"]:
                    continue
                raise
            except Exception as ex:                          # noqa: BLE001
                self.lost(s, ex)
                continue
            if s in r["dropped"]:
                rep.r.close()
                continue
            reps[s] = rep
        if any(x.status >= 400 for x in reps.values()):      # refused (by every station alike): its number is used up,
            await self.both("/cmd", {"n": r["n"], "abort": rid})  # or every later command would wait for it
        return reps

    async def client(self, request: web.Request, rid: str) -> None:
        """Notices a client that goes away while nothing is written to it (a prompt being read, a whole answer)."""
        while True:
            await asyncio.sleep(1)
            t = request.transport
            if t is None or t.is_closing():
                return await self.abort(rid)

    async def settle(self, rid: str, reps: dict) -> None:
        """The request counts as running until every engine's copy has ended; in the lockstep they said the same."""
        for x in reps.values():
            await x.task
        r = self.live.pop(rid, None)
        if r is not None and not r.get("trimmed") and reps and all(
                x.stream and x.error is not None and not x.got and x.finish is None for x in reps.values()):
            # refused inside the stream, after the HTTP 200 (vLLM's checks of the sampling parameters: min_p or
            # logit_bias with drafts, an invalid schema, ...): no scheduler ever got the request, so no station received
            # its number, and every later command would wait for it. Spent as a refused status is (collect)
            self.n["refused"] = self.n.get("refused", 0) + 1
            await self.both("/cmd", {"n": r["n"], "abort": rid})
            return
        if r is None or len(reps) != len(self.roles) or any(s not in reps or reps[s].error for s in self.roles) or \
                self.state != "LOCK" or r["epoch"] != self.epoch:
            return
        ref = reps[self.roles[0]].said()
        same = all(reps[s].said() == ref for s in self.roles[1:])
        self.n["same" if same else "differ"] += 1
        if not same:
            self.note(f"request {rid}: the stations' answers differ")

    async def post(self, s: str, path: str, body: bytes, stream: bool) -> Reply:
        return Reply(await self.sess.post(self.url[s] + path, data=body, headers={"Content-Type": "application/json"}),
                     stream)

    async def abort(self, rid: str) -> None:
        """End a request: in the lockstep on both engines at the same forward (an abort command, lsadmit.py), else by
        closing its connections."""
        r = self.live.get(rid)
        if r is None or r.get("aborted"):
            return
        r["aborted"] = True
        self.n["aborts"] += 1
        if self.state != "LOCK":
            if "reps" in r:
                self._drop_others(r, ())
            return
        async with self.order:
            self.cmd += 1
            await self.both("/cmd", {"n": self.cmd, "abort": rid})

    def health(self) -> dict:
        ready = (self.state in ("LOCK", "HOMES") or self.state.startswith(("SOLO-", "HOMES-"))) and \
            (self.ready or self.state != "LOCK")
        return {"state": self.state, "ready": ready, "down": sorted(self.down), "in_flight": len(self.live),
                "commands": self.cmd, "epoch": self.epoch, "counters": self.n, "engines": self.eng,
                "log": self.log[-10:]}


def error(status: int, msg: str, headers=None) -> web.Response:
    return web.json_response({"error": {"message": msg, "type": "InternalError" if status >= 500 else
                                        "BadRequestError"}}, status=status, headers=headers)


def effort(d: dict) -> bool:
    """A request's thinking effort "medium" (reasoning_effort, or chat_template_kwargs' thinking_effort) as
    EFFORT_MEDIUM_AS. Whether it changed the request."""
    hit = False
    if d.get("reasoning_effort") == "medium":
        d["reasoning_effort"] = EFFORT_MEDIUM_AS
        hit = True
    k = d.get("chat_template_kwargs")
    if isinstance(k, dict) and k.get("thinking_effort") == "medium":
        k["thinking_effort"] = EFFORT_MEDIUM_AS
        hit = True
    return hit


def refusal(d: dict):
    """Why the lockstep cannot take this request (None: it can): it runs one sequence per command."""
    if any(d.get(k) not in (None, 1) for k in ("n", "best_of")) or d.get("use_beam_search"):
        return "one answer per request: n, best_of and beam search are not supported"
    p = d.get("prompt")
    if isinstance(p, list) and not all(isinstance(x, int) for x in p) and len(p) != 1:
        return "one prompt per request"
    return None


def image_parts(d: dict) -> list:
    """The image parts of a chat request's messages ({"type": "image_url", "image_url": {"url": ...}})."""
    out = []
    for m in d.get("messages") or []:
        parts = m.get("content") if isinstance(m, dict) else None
        if isinstance(parts, list):
            out += [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
    return out


def skewed(b: dict) -> bytes:
    """DUO_TEST_SKEW: the request with its first data-URL image's first pixel changed (engine B's copy)."""
    from PIL import Image
    c = json.loads(json.dumps(b))
    for part in image_parts(c):
        iu = part["image_url"]
        url = iu["url"] if isinstance(iu, dict) else iu
        if not isinstance(url, str) or not url.startswith("data:") or "," not in url:
            continue
        im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
        r, g, bl = im.getpixel((0, 0))
        im.putpixel((0, 0), ((r + 128) % 256, g, bl))
        out = io.BytesIO()
        im.save(out, format="PNG")
        new = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
        if isinstance(iu, dict):
            iu["url"] = new
        else:
            part["image_url"] = new
        break
    return json.dumps(c).encode()


class Relay:
    """One client's answer in the lockstep: primary's passed on; at most one surviving copy takes over if it dies; stop
    strings cut it."""

    def __init__(self, front: Front, request, d: dict, rid: str, stops: list, reps: dict):
        self.f, self.request, self.d, self.rid, self.stops, self.reps = front, request, d, rid, stops, reps
        self.primary = reps.get(front.roles[0])
        self.src_role = next(s for s in front.roles if s in reps)
        self.spliced = False
        r = front.live.get(rid)
        if r is not None:
            r["read"] = self.src_role
            if front.state != "LOCK":
                front._trim(r)
        self.stream = bool(d.get("stream"))
        self.chat = request.path.endswith("chat/completions")
        self.include_stop = bool(d.get("include_stop_str_in_output"))
        self.hold = max([len(x) for x in stops] + [1]) - 1   # text not yet passed on: a stop string may be starting
        self.sent = {}                                       # text field -> characters passed on
        self.tools = {}                                      # tool call index -> argument characters passed on
        self.cut = None                                      # (field, end) where a stop string cut the answer
        self.head = None
        self.out = None
        self.gone = False

    async def run(self) -> web.StreamResponse:
        src = self.reps[self.src_role]
        try:
            if not self.stream and not self.stops:
                await src.task
                if src.error is not None:
                    src = await self.other(src, src.error)
                    await src.task
                    if src.error is not None:
                        raise src.error
                return web.Response(status=src.status, body=src.body, content_type="application/json")
            while True:
                try:
                    async for raw, ev in src.follow():
                        self.head = self.head or ev
                        await self.take(src, raw, ev)
                        if self.cut:
                            break
                    break
                except Refused:                              # (refused by the engine: every copy says the same)
                    raise
                except Exception as ex:                      # noqa: BLE001
                    src = await self.other(src, ex)          # (raises when there is nothing to go on from)
            if self.cut and not self.gone:
                self.f.n["stops"] += 1
                asyncio.ensure_future(self.f.abort(self.rid))
            return await self.end(src)
        except Exception as ex:                              # noqa: BLE001
            if isinstance(ex, Refused) and self.out is None:  # (its number is spent in settle)
                return error(400, str(ex))
            self.f.n["failed"] += 1
            self.f.note(f"request {self.rid} failed: {ex!r}")
            if self.out is None:
                return error(502, f"{type(ex).__name__}: {ex}")
            await self.write(b"data: " + json.dumps({"error": {"message": str(ex)}}).encode() + b"\n\ndata: [DONE]\n\n")
            return self.out

    async def other(self, src: Reply, ex: Exception) -> Reply:
        """Single surviving station's copy after src's stream failed (at most one splice per request)."""
        r = self.f.live.get(self.rid)
        if self.spliced or self.f.split or r is None:
            raise ex
        cur = self.src_role
        if not r.get("trimmed"):
            if not any(s != cur and s not in self.f.down and s in self.reps and s not in r.get("dropped", ())
                       and s in self.f.may_home for s in self.f.roles):
                raise ex
            self.f.lost(cur, ex)
        nxt = r.get("keep")
        if nxt is None or nxt == cur or nxt not in self.reps or nxt in r.get("dropped", ()) or nxt not in self.f.may_home:
            raise ex
        self.src_role = nxt
        self.spliced = True
        r["read"] = nxt
        self.f._drop_others(r, (nxt,))
        self.f.n["spliced"] += 1
        self.f.note(f"request {self.rid}: {cur}'s stream broke ({ex!r}); goes on from {nxt}'s copy "
                    f"({sum(self.sent.values())} characters passed on)")
        return self.reps[nxt]

    # ------------------------------------------------------------------------------------------ the text
    def pieces(self, src: Reply, final: bool) -> list:
        """The text to pass on now: [(field, text)] (sets cut when a stop string shows up)."""
        out = []
        for i, k in enumerate(TEXT):
            t = src.got.get(k)
            if not t:
                continue
            a = self.sent.get(k, 0)
            if self.stops:
                hits = [(t.find(x, max(0, a - self.hold)), x) for x in self.stops]
                hits = [h for h in hits if h[0] >= 0]
                if hits:
                    at, x = min(hits)
                    end = at + (len(x) if self.include_stop else 0)
                    if end > a:
                        out.append((k, t[a:end]))
                    self.sent[k] = max(a, end)
                    self.cut = (k, end)
                    return out
            later = any(src.got.get(q) for q in TEXT[i + 1:])
            b = len(t) if final or later or not self.stops else max(a, len(t) - self.hold)
            if b > a:
                out.append((k, t[a:b]))
                self.sent[k] = b
        return out

    def tool_pieces(self, src: Reply) -> list:
        out = []
        for key, v in sorted((kv for kv in src.got.items() if isinstance(kv[0], tuple)), key=lambda kv: kv[0]):
            i = key[1]
            done = self.tools.get(i)
            f = {"arguments": v["args"][done or 0:]}
            if done is None:
                f["name"] = v["name"]
                out.append({"index": i, "id": v["id"], "type": "function", "function": f})
            elif f["arguments"]:
                out.append({"index": i, "function": f})
            self.tools[i] = len(v["args"])
        return out

    async def take(self, src: Reply, raw: bytes, ev: dict) -> None:
        """An event came from src: pass on what the client may see now."""
        if not self.stops and src is self.primary:
            for k in TEXT:                                   # (positions, for a splice later)
                if src.got.get(k):
                    self.sent[k] = len(src.got[k])
            for key, v in src.got.items():
                if isinstance(key, tuple):
                    self.tools[key[1]] = len(v["args"])
            await self.write(raw)
            return
        u = ev.get("usage") if (self.d.get("stream_options") or {}).get("continuous_usage_stats") else None
        for k, t in self.pieces(src, False):
            await self.emit({k: t}, usage=u)
        for t in self.tool_pieces(src):
            await self.emit({"tool_calls": [t]}, usage=u)

    async def emit(self, delta: dict, finish=None, usage=None) -> None:
        h = self.head or {}
        if self.chat:
            ch = {"index": 0, "delta": delta, "finish_reason": finish}
        else:
            ch = {"index": 0, "text": delta.get("content", ""), "finish_reason": finish}
        ev = {"id": h.get("id", self.rid), "object": h.get("object", "chat.completion.chunk"),
              "created": h.get("created", int(time.time())), "model": h.get("model", ""), "choices": [ch]}
        if usage is not None:
            ev["usage"] = usage
        await self.write(b"data: " + json.dumps(ev).encode() + b"\n\n")

    async def write(self, data: bytes) -> None:
        if self.gone or not self.stream:
            return
        try:
            if self.out is None:
                self.out = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream",
                                                                   "Cache-Control": "no-cache"})
                await self.out.prepare(self.request)
            await self.out.write(data)
        except (ConnectionError, RuntimeError, OSError):
            self.gone = True                                 # the client went away: both engines end it
            asyncio.ensure_future(self.f.abort(self.rid))

    async def end(self, src: Reply) -> web.StreamResponse:
        """The answer's end: the rest of the text, the finish reason, usage if asked for; or the whole answer."""
        rest = [] if self.cut else self.pieces(src, True)
        fin = "stop" if self.cut else src.finish or "stop"
        if not self.stream:
            return web.json_response(self.whole(src, fin))
        if self.stops or src is not self.primary:            # (primary's own stream brought its end itself)
            for k, t in rest:
                await self.emit({k: t})
            for t in self.tool_pieces(src):
                await self.emit({"tool_calls": [t]})
            await self.emit({}, finish=fin)
            so = self.d.get("stream_options") or {}
            if so.get("include_usage") and src.usage:
                h = self.head or {}
                await self.write(b"data: " + json.dumps({"id": h.get("id", self.rid), "object": h.get("object"),
                                                        "created": h.get("created"), "model": h.get("model"),
                                                        "choices": [], "usage": src.usage}).encode() + b"\n\n")
        await self.write(b"data: [DONE]\n\n")
        if self.out is not None and not self.gone:
            await self.out.write_eof()
        return self.out or web.Response(status=499)

    def whole(self, src: Reply, fin: str) -> dict:
        """A non-streaming answer from the stream (a request with stop strings)."""
        msg, after = {"role": "assistant"}, False
        for k in TEXT:
            t = src.got.get(k)
            if self.cut and k == self.cut[0]:
                t, after = (t or "")[:self.cut[1]], True
            elif after:
                t = None
            if t is not None or k == "content":
                msg[k] = t if t is not None else ("" if k == "content" else None)
        tools = [{"id": v["id"], "type": "function", "function": {"name": v["name"], "arguments": v["args"]}}
                 for k, v in sorted((kv for kv in src.got.items() if isinstance(kv[0], tuple)), key=lambda kv: kv[0])]
        if tools and not self.cut:
            msg["tool_calls"] = tools
        h = self.head or {}
        if self.chat:
            ch = {"index": 0, "message": msg, "finish_reason": fin}
        else:
            ch = {"index": 0, "text": msg.get("content") or "", "finish_reason": fin}
        return {"id": h.get("id", self.rid), "object": "chat.completion" if self.chat else "text_completion",
                "created": h.get("created", int(time.time())), "model": h.get("model", ""), "choices": [ch],
                "usage": src.usage}


async def main() -> None:
    ap = argparse.ArgumentParser()
    for x in ("a", "b", "a-ctl", "b-ctl"):
        ap.add_argument(f"--{x}")
    ap.add_argument("--engines", default="")                # comma-separated engine URLs (N >= 2)
    ap.add_argument("--ctls", default="")                   # comma-separated control URLs (N >= 2)
    ap.add_argument("--roles", default="")                  # optional comma-separated role names (default A,B,C,...)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8113)
    ap.add_argument("--max", type=int, default=8)
    ap.add_argument("--homes", default=None)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--test-hooks", action="store_true")    # (POST /duo/test/drop: duo/sim and windows only)
    a = ap.parse_args()
    roles = [x.strip() for x in a.roles.split(",") if x.strip()] or None
    try:
        if a.engines or a.ctls:
            eng = [x.strip() for x in a.engines.split(",") if x.strip()]
            ctl = [x.strip() for x in a.ctls.split(",") if x.strip()]
            if len(eng) < 2 or len(ctl) != len(eng):
                ap.error("--engines and --ctls require the same count (>= 2) of URLs")
            f = Front(engines=eng, ctls=ctl, roles=roles, max_seqs=a.max, homes=a.homes, warm=a.warm)
        else:
            if not all((a.a, a.b, a.a_ctl, a.b_ctl)):
                ap.error("pass --a/--b/--a-ctl/--b-ctl or --engines/--ctls")
            f = Front(a.a, a.b, a.a_ctl, a.b_ctl, max_seqs=a.max, homes=a.homes, warm=a.warm, roles=roles)
    except ValueError as ex:
        ap.error(str(ex))
    if a.homes is not None and not f.may_home:
        ap.error("--homes must name at least one station")
    f.test_hooks = a.test_hooks
    f.sess = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=3600),
                                   connector=aiohttp.TCPConnector(limit=0))
    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", f.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, a.host, a.port).start()
    f.note(f"on {a.host}:{a.port}; engines {f.url}, control {f.ctl}; at most {f.max} requests at once")
    await f.watch()


if __name__ == "__main__":
    asyncio.run(main())
