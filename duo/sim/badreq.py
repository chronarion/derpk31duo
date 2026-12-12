"""duo/sim (SIM_CMD="python3 -I /r/duo/sim/badreq.py"): requests that vLLM refuses, sent straight to engine A, streamed and
whole: does the refusal come as an HTTP status (the front then spends the request's command number with an abort) or as
an error inside a stream that began with HTTP 200 (the request never reaches a scheduler and the front does not know:
its command number is never received, and every later command waits for it)? Then one of the in-stream kind through
the front, and a plain request after it: does the lockstep still admit?"""
import http.client
import json
import os
import time
import urllib.parse

ENGINE = "http://127.0.0.1:28114"
FRONT = os.environ.get("URL", "http://127.0.0.1:28150")
M = "kimi-k3.1-pro"


def chat(**kw) -> dict:
    b = {"model": M, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 1.0, "seed": 3}
    b.update(kw)
    return b


CASES = [
    ("min_p 0.05", chat(min_p=0.05)),
    ("logit_bias", chat(logit_bias={"13": 5})),
    ("min_tokens 50 > max_tokens 10", chat(min_tokens=50, max_tokens=10)),
    ("max_tokens past the context length", chat(max_tokens=10 ** 7)),
    ("top_logprobs 30", chat(logprobs=True, top_logprobs=30)),
    ("an invalid JSON schema", chat(response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "type": "object", "properties": {"a": {"type": "no-such-type"}}}}})),
    ("stop_token_ids past the vocabulary", chat(stop_token_ids=[10 ** 9])),
    ("allowed_token_ids past the vocabulary", chat(allowed_token_ids=[10 ** 9])),
    ("bad_words", chat(bad_words=["hello"])),
    ("tool_choice required without tools", chat(tool_choice="required")),
    ("max_tokens 0", chat(max_tokens=0)),
    ("temperature -1", chat(temperature=-1)),
    ("prompt_logprobs 2", chat(prompt_logprobs=2)),
    ("thinking_token_budget", chat(thinking_token_budget=16)),
]


def send(url: str, body: dict, stream: bool, secs: float = 60):
    """(HTTP status, error inside the stream before any token or None, tokens seen); a read that waits past secs: (200,
    None, 0) (accepted: at engine A a request without a command number waits)"""
    u = urllib.parse.urlsplit(url)
    b = dict(body, stream=stream)
    if stream:
        b["stream_options"] = {"include_usage": True}
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=secs)
    try:
        c.request("POST", "/v1/chat/completions", body=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200 or not stream:
            r.read()
            return r.status, None, 0
        err, toks = None, 0
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("error") and err is None and not toks:
                err = str(d["error"].get("message") if isinstance(d["error"], dict) else d["error"])[:120]
            for x in d.get("choices") or []:
                if (x.get("delta") or {}).get("content") or (x.get("delta") or {}).get("reasoning_content"):
                    toks += 1
        return 200, err, toks
    except TimeoutError:
        return 200, None, 0
    except Exception as ex:                                  # noqa: BLE001
        return -1, repr(ex)[:120], 0
    finally:
        c.close()


def main() -> int:
    bad = []
    for name, body in CASES:
        s1 = send(ENGINE, body, True, 5)
        s0 = send(ENGINE, body, False, 5)
        kind = "IN-STREAM" if s1[0] == 200 and s1[1] else ("status" if s1[0] >= 400 else "accepted")
        print(f"BADREQ {name}: streamed -> HTTP {s1[0]}{', error in the stream: ' + s1[1] if s1[1] else ''}; whole -> HTTP {s0[0]}"
              f": {kind}", flush=True)
        if kind == "IN-STREAM":
            bad.append(name)
    # (requests accepted straight at engine A have no command number: they wait there; not through the front)
    print(f"BADREQ in-stream refusals: {bad}", flush=True)
    if not bad:
        return 0
    name = bad[0]
    body = dict(CASES[[c[0] for c in CASES].index(name)][1])
    print(f"BADREQ through the front: {name} -> {send(FRONT, body, True)[:2]}", flush=True)
    t0 = time.time()
    st = send(FRONT, chat(max_tokens=4), True)
    print(f"BADREQ then a plain request through the front: HTTP {st[0]}, {st[2]} tokens, {time.time() - t0:.1f} s "
          f"({'ADMITTED' if st[2] else 'NOT ADMITTED within 60 s'})", flush=True)
    return 0 if st[2] else 1


if __name__ == "__main__":
    raise SystemExit(main())
