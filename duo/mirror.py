"""A mirror for the lockstep's twin engines: every HTTP request to this port goes to both engines, in arrival order,
and the client gets the primary's response (streamed as it comes); the secondary's is read and dropped (its status and
size are counted). Both engines must see the same requests in the same order: the lockstep pairs their forwards, so
this serves one conversation at a time (requests are started one after another; a later request waits for the
earlier one's start on both engines), and no request is cut short: the primary's answer is read to its end even when
the client goes away (an abort would reach the two engines at different steps). A completion request without a seed gets one (the same on both engines: their
samplers must draw alike). /mirror/stats returns the counts.
   python3 -I mirror.py PORT PRIMARY_URL SECONDARY_URL [--route]   (e.g. 8150 http://127.0.0.1:8180 http://192.0.2.1:8181)
With --route it is the independent homes' front (round 7's item 8): each conversation goes to one engine, the one with
fewer requests in flight."""
import asyncio
import json
import sys
import time

import aiohttp
from aiohttp import web

PORT, PRIMARY, SECONDARY = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/")
# --route (independent homes, round 7's item 8): each completion request (a conversation) goes to ONE engine, the one
# with fewer requests in flight (ties: the next in turn); other requests (health, models) go to the primary
ROUTE = "--route" in sys.argv[4:]
inflight = {PRIMARY: 0, SECONDARY: 0}
turn = [0]
HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
stats = {"requests": 0, "secondary_ok": 0, "secondary_bad": 0, "secondary_bytes": 0, "errors": [], "started": time.time()}
order = asyncio.Lock()


async def drain(resp_cm) -> None:
    try:
        async with resp_cm as r:
            n = 0
            async for chunk in r.content.iter_any():
                n += len(chunk)
            stats["secondary_bytes"] += n
            stats["secondary_ok" if r.status < 400 else "secondary_bad"] += 1
    except Exception as ex:                                  # noqa: BLE001
        stats["secondary_bad"] += 1
        stats["errors"] = (stats["errors"] + [f"{type(ex).__name__}: {ex}"])[-10:]


async def route(request: web.Request, body: bytes, headers: dict) -> web.StreamResponse:
    sess: aiohttp.ClientSession = request.app["sess"]
    conv = request.method == "POST" and ("completions" in request.path)
    if conv:
        a, b = inflight[PRIMARY], inflight[SECONDARY]
        dst = PRIMARY if a < b else SECONDARY if b < a else (PRIMARY, SECONDARY)[turn[0] % 2]
        turn[0] += 1
        inflight[dst] += 1
        stats[f"routed {dst}"] = stats.get(f"routed {dst}", 0) + 1
    else:
        dst = PRIMARY
    try:
        async with sess.request(request.method, dst + request.path_qs, data=body, headers=headers) as pr:
            out = web.StreamResponse(status=pr.status,
                                     headers={k: v for k, v in pr.headers.items() if k.lower() not in HOP})
            await out.prepare(request)
            async for chunk in pr.content.iter_any():
                await out.write(chunk)
            await out.write_eof()
            return out
    finally:
        if conv:
            inflight[dst] -= 1


async def handle(request: web.Request) -> web.StreamResponse:
    if request.path == "/mirror/stats":
        return web.json_response(dict(stats, inflight=inflight, mode="route" if ROUTE else "mirror"))
    body = await request.read()
    if ROUTE:
        stats["requests"] += 1
        return await route(request, body, {k: v for k, v in request.headers.items() if k.lower() not in HOP})
    if request.method == "POST" and body[:1] == b"{":
        try:                                                 # a sampled request without a seed gets one, the same for
            d = json.loads(body)                             # both engines: their samplers must draw alike
            if isinstance(d, dict) and ("prompt" in d or "messages" in d) and d.get("seed") is None:
                d["seed"] = 1000003 * stats["requests"] + 17
                body = json.dumps(d).encode()
                stats["seeded"] = stats.get("seeded", 0) + 1
        except ValueError:
            pass
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    sess: aiohttp.ClientSession = request.app["sess"]
    async with order:                                        # both engines get this request before any later one
        stats["requests"] += 1
        p_cm = sess.request(request.method, PRIMARY + request.path_qs, data=body, headers=headers)
        s_cm = sess.request(request.method, SECONDARY + request.path_qs, data=body, headers=headers)
        # both sent at once: the lockstep's engines wait for each other from their first forward, so the secondary
        # must not wait for the primary's answer
        p_task = asyncio.ensure_future(p_cm.__aenter__())
        asyncio.ensure_future(drain(s_cm))
        await asyncio.wait({p_task}, timeout=0.05)           # (both requests are out by then)
    pr = await p_task
    out = web.StreamResponse(status=pr.status, headers={k: v for k, v in pr.headers.items() if k.lower() not in HOP})

    async def relay() -> None:
        # the primary's answer is read to its end even when the client has gone: an abort would reach the two engines
        # at different steps (the secondary runs on), and the lockstep would lose its pairing
        gone = False
        try:
            try:
                await out.prepare(request)
            except Exception:                                # noqa: BLE001
                gone = True
            async for chunk in pr.content.iter_any():
                if not gone:
                    try:
                        await out.write(chunk)
                    except Exception:                        # noqa: BLE001
                        gone = True
            if not gone:
                await out.write_eof()
            else:
                stats["client_gone"] = stats.get("client_gone", 0) + 1
        finally:
            await p_cm.__aexit__(None, None, None)
    task = asyncio.ensure_future(relay())
    await asyncio.shield(task)                               # (a cancelled handler leaves the relay running)
    return out


async def main() -> None:
    app = web.Application(client_max_size=1 << 30)
    app["sess"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=3600))
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()
    print(json.dumps({"mirror": PORT, "primary": PRIMARY, "secondary": SECONDARY, "route": ROUTE}), flush=True)
    while True:
        await asyncio.sleep(3600)


asyncio.run(main())
