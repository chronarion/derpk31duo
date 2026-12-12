"""front.py's images (engines with VISION=1) against two stand-in engines and a small image server, on the CPU (run in
the image, which has aiohttp and PIL):
   docker run --rm --network none -v <repo>:/r:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 -I /r/duo/test_front_images_cpu.py
Checked: an image a request links to is fetched once, by the front, and both engines get the same request with it as
a data URL (the same link twice: one fetch; a data URL and a text part: untouched); a link that fails (HTTP 404, not an
image, too large) is refused with HTTP 400 before any engine sees it; the skew test (DUO_TEST_SKEW=1 and the header)
gives engine B, and only B, a copy whose first image differs in one pixel; without the header both get the same.
("FRONT IMAGES: ALL PASS")"""
import asyncio
import base64
import io
import json
import os
import sys

os.environ["DUO_IMAGE_MAX_MB"] = "0.5"
os.environ["DUO_TEST_SKEW"] = "1"
import aiohttp  # noqa: E402
from aiohttp import web  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front as F  # noqa: E402

fails = 0


def check(name, cond, info=""):
    global fails
    fails += not cond
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)


class Engine:
    """A stand-in engine (as test_front_cpu.py's): its control port, and one fixed answer a request."""
    def __init__(self, name):
        self.name, self.mode, self.seq, self.reqs = name, "HOME", 5, []

    async def start(self, port):
        app = web.Application(client_max_size=1 << 30)
        app.router.add_get("/health", lambda r: web.Response(status=200))
        app.router.add_get("/state", self.state)
        app.router.add_post("/v1/chat/completions", self.chat)
        for p in ("/epoch", "/home", "/cmd", "/grace"):
            app.router.add_post(p, self.control)
        r = web.AppRunner(app)
        await r.setup()
        await web.TCPSite(r, "127.0.0.1", port).start()

    async def state(self, _r):
        return web.json_response({"mode": self.mode, "seq": self.seq, "epoch_pending": None, "warm_ms": 0,
                                  "admit": {"requests": 0}})

    async def control(self, r):
        await r.json()
        self.mode = {"/epoch": "LOCK", "/home": "HOME"}.get(r.path, self.mode)
        return web.json_response({"ok": True})

    async def chat(self, r):
        d = await r.json()
        self.reqs.append((d.get("request_id", "home"), d.get("seed"), d))
        return web.json_response({"id": d.get("request_id"), "choices": [{"index": 0, "message": {
            "role": "assistant", "content": "seen "}, "finish_reason": "length"}]})


async def ask(sess, url, d):
    async with sess.post(url + "/v1/chat/completions", json=d) as r:
        j = await r.json()
        return r.status, ((j.get("choices") or [{}])[0].get("message") or {}).get("content")


def png(color, size=(64, 48)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return out.getvalue()


async def main():
    hits = {}
    red, blue = png((200, 30, 30)), png((30, 30, 200))
    big = os.urandom(600 * 1024)
    noise = io.BytesIO()                                     # (about 270 KB: arrives in several pieces)
    Image.frombytes("RGB", (300, 300), os.urandom(300 * 300 * 3)).save(noise, format="PNG")
    noise = noise.getvalue()

    async def serve(r):
        hits[r.path] = hits.get(r.path, 0) + 1
        if r.path == "/red.png":
            return web.Response(body=red, content_type="image/png")
        if r.path == "/blue.png":
            return web.Response(body=blue, content_type="image/png")
        if r.path == "/page.html":
            return web.Response(text="<html></html>", content_type="text/html")
        if r.path == "/noise.png":
            return web.Response(body=noise, content_type="image/png")
        if r.path == "/big.png":
            return web.Response(body=big, content_type="image/png")
        return web.Response(status=404)
    img = web.Application()
    img.router.add_get("/{tail:.*}", serve)
    ir = web.AppRunner(img)
    await ir.setup()
    await web.TCPSite(ir, "127.0.0.1", 19203).start()
    I = "http://127.0.0.1:19203"                                                         # noqa: E741

    A, B = Engine("A"), Engine("B")
    await A.start(19201)
    await B.start(19202)
    f = F.Front("http://127.0.0.1:19201", "http://127.0.0.1:19202", "http://127.0.0.1:19201", "http://127.0.0.1:19202", 4)
    f.sess = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))
    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", f.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 19200).start()
    url = "http://127.0.0.1:19200"
    w = asyncio.ensure_future(f.watch())
    s = aiohttp.ClientSession()
    t = asyncio.get_running_loop().time() + 20
    while f.state != "LOCK" and asyncio.get_running_loop().time() < t:
        await asyncio.sleep(0.05)
    check("the lockstep started", f.state == "LOCK", f.state)

    def msg(*parts):
        return [{"role": "user", "content": list(parts)}]

    def link(u):
        return {"type": "image_url", "image_url": {"url": u}}
    data_url = "data:image/png;base64," + base64.b64encode(blue).decode()

    # a request with the same link twice, a data URL and text
    d = {"messages": msg({"type": "text", "text": "What do you see?"}, link(I + "/red.png"), link(I + "/red.png"),
                         link(data_url)), "max_tokens": 8}
    st, text = await ask(s, url, d)
    a, b = A.reqs[-1][2], B.reqs[-1][2]
    parts = a["messages"][0]["content"]
    want = "data:image/png;base64," + base64.b64encode(red).decode()
    check("a linked image goes to both engines as the same data URL", st == 200 and a["messages"] == b["messages"]
          and parts[1]["image_url"]["url"] == want and parts[2]["image_url"]["url"] == want, (st, text))
    check("fetched once for both links, by the front alone", hits.get("/red.png") == 1, hits)
    check("a data URL and the text part are left as they were", parts[3]["image_url"]["url"] == data_url
          and parts[0] == {"type": "text", "text": "What do you see?"})
    check("both engines got one request id and seed", A.reqs[-1][:2] == B.reqs[-1][:2])

    st, _ = await ask(s, url, {"messages": msg(link(I + "/noise.png")), "max_tokens": 4})
    got = A.reqs[-1][2]["messages"][0]["content"][0]["image_url"]["url"]
    check(f"an image of {len(noise) >> 10} KiB arrives whole", st == 200 and len(noise) > (1 << 17)
          and got == "data:image/png;base64," + base64.b64encode(noise).decode())

    # links that fail: refused before any engine sees them
    n = len(A.reqs)
    for path, why in (("/nothing.png", "HTTP 404"), ("/page.html", "not an image"), ("/big.png", "larger than")):
        async with s.post(url + "/v1/chat/completions", json={"messages": msg(link(I + path)), "max_tokens": 4}) as r:
            j = await r.json()
        check(f"{path}: HTTP 400, '{why}'", r.status == 400 and why in j["error"]["message"] and len(A.reqs) == n
              and len(B.reqs) == n, (r.status, j))

    # the skew test: only engine B's copy differs, in one pixel of the first image
    d = {"messages": msg(link(I + "/blue.png"), {"type": "text", "text": "colour?"}), "max_tokens": 4}
    async with s.post(url + "/v1/chat/completions", json=d, headers={"X-Duo-Test-Skew": "1"}) as r:
        st = r.status
        await r.read()
    a, b = A.reqs[-1][2], B.reqs[-1][2]
    ua, ub = a["messages"][0]["content"][0]["image_url"]["url"], b["messages"][0]["content"][0]["image_url"]["url"]
    ia = Image.open(io.BytesIO(base64.b64decode(ua.split(",", 1)[1]))).convert("RGB")
    ib = Image.open(io.BytesIO(base64.b64decode(ub.split(",", 1)[1]))).convert("RGB")
    diff = [(x, y) for x in range(ia.width) for y in range(ia.height) if ia.getpixel((x, y)) != ib.getpixel((x, y))]
    check("skew: B's first image differs from A's in exactly its first pixel; A's is the original", st == 200
          and diff == [(0, 0)] and ua == "data:image/png;base64," + base64.b64encode(blue).decode()
          and a["messages"][0]["content"][1] == b["messages"][0]["content"][1] and "_k31_skew" not in a and "_k31_skew" not in b,
          (st, diff[:3]))
    async with s.post(url + "/v1/chat/completions", json=d) as r:
        await r.read()
    check("without the header both get the same", A.reqs[-1][2]["messages"] == B.reqs[-1][2]["messages"])

    w.cancel()
    await s.close()
    await f.sess.close()
    print("FRONT IMAGES: ALL PASS" if not fails else f"FRONT IMAGES: {fails} FAILED", flush=True)
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    asyncio.run(main())
