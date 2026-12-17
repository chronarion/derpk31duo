"""Window DRC's requests (docs/draft-shape.md, "Copy drafts: the calibration"): the answers of a sessions file
(tools/draftshape/drc_prep.py) teacher-forced in order through the KLD harness's forced decoding (HARNESS=1 on both
engines: k31_engine/force.py), one request at a time (one conversation): answer a of session s is the prompt of all
tokens before it, its own tokens forced (vllm_xargs k31_force / k31_start), greedy, with the engine's raw log-probs of
each forced token and of its K most likely (the target's own distribution at temperature 1, taken before the forcing).
Request ids k31g1-drc<s>a<aaa>-00 (lsgate.py admits each alone; K31_DRAFT_DUMP_MATCH=k31g1-drc records them). The
answers' prompts share their prefixes: each starts from the last one's (the prefix cache).
Per answer one line of OUT (JSON lines): session, answer, span, seconds, prompt tokens and those read from the cache,
the forced tokens' log-probs, the top-K per position ([[id, log-prob], ...]); per session: tokens, seconds, tokens a
step (the engine's counters: DSpark's own drafts against the forced text) and how often each draft position was right
(window DS7: the drafter at its trained 7 drafts; the last line sums the sessions).
   python3 -I duo/drcopy.py URL SESSIONS.json OUT.jsonl [--metrics URL] [--top 20] [--budget-s 1800] [--only 0,1]"""
import argparse
import http.client
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcbench import MODEL, metrics  # noqa: E402


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tid(t: str) -> int:
    return int(t.split(":", 1)[1])                     # (return_tokens_as_token_ids: "token_id:123")


def force(url: str, tokens: list, s: int, e: int, rid: str, seed: int, top: int, timeout: float) -> dict:
    """One answer forced: its tokens' log-probs and the top-K of each position (raises if the engine strays)."""
    body = {"model": MODEL, "prompt": tokens[:s], "max_tokens": e - s, "temperature": 0, "ignore_eos": True,
            "logprobs": top, "return_tokens_as_token_ids": True, "seed": seed, "request_id": rid,
            "vllm_xargs": {"k31_force": tokens[s:e], "k31_start": s}}
    t0 = time.time()
    d = post(url, body, timeout)
    t1 = time.time()
    ch = d["choices"][0]
    lp = ch["logprobs"]
    got = [tid(t) for t in lp["tokens"]]
    if got != tokens[s:e]:
        bad = next((i for i, (a, b) in enumerate(zip(got, tokens[s:e])) if a != b), min(len(got), e - s))
        raise RuntimeError(f"the engine did not follow the forced tokens ({len(got)} of {e - s}; first difference at {bad})")
    us = d.get("usage") or {}
    cached = ((us.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return {"seconds": t1 - t0, "prompt_tokens": us.get("prompt_tokens"), "cached": cached,
            "lp": [round(float(x), 5) for x in lp["token_logprobs"]],
            "top": [[[tid(k), round(float(v), 5)] for k, v in sorted(dct.items(), key=lambda kv: -kv[1])]
                    for dct in lp["top_logprobs"]]}


def force_stream(url: str, tokens: list, s: int, e: int, rid: str, seed: int, top: int, timeout: float) -> dict:
    """force() streamed (--stream, the copy build's A/B): also the time to the answer's first token and the decode time,
    from the first token's chunk to the last one's, so that a prompt read again (a prefix the cache had dropped) does not
    count in a decode speed."""
    body = {"model": MODEL, "prompt": tokens[:s], "max_tokens": e - s, "temperature": 0, "ignore_eos": True,
            "logprobs": top, "return_tokens_as_token_ids": True, "seed": seed, "request_id": rid, "stream": True,
            "vllm_xargs": {"k31_force": tokens[s:e], "k31_start": s}}
    u = urllib.parse.urlsplit(url)
    t0 = time.time()
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    got, lps, t_first, t_last = [], [], None, None
    try:
        c.request("POST", u.path.rstrip("/") + "/v1/completions", body=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read(300).decode(errors='replace')}")
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("error"):
                raise RuntimeError(str(d["error"])[:300])
            for ch in d.get("choices") or []:
                lp = ch.get("logprobs") or {}
                toks = lp.get("tokens") or []
                if toks:
                    now = time.time()
                    t_first = now if t_first is None else t_first
                    t_last = now
                    got += [tid(t) for t in toks]
                    lps += [round(float(x), 5) for x in lp.get("token_logprobs") or []]
    finally:
        c.close()
    t1 = time.time()
    if got != tokens[s:e]:
        bad = next((i for i, (a, b) in enumerate(zip(got, tokens[s:e])) if a != b), min(len(got), e - s))
        raise RuntimeError(f"the engine did not follow the forced tokens ({len(got)} of {e - s}; first difference at {bad})")
    return {"seconds": t1 - t0, "ttft": (t_first or t1) - t0, "decode_s": (t_last or t1) - (t_first or t1), "lp": lps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("sessions")
    ap.add_argument("out")
    ap.add_argument("--metrics", default="")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--budget-s", type=float, default=1800.0, help="no answer starts after this many seconds")
    ap.add_argument("--only", default="", help="which sessions (numbers, in this order); default all")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--stream", action="store_true", help="streamed: the decode time apart from the first token's (A/B)")
    ap.add_argument("--tag", default="drc", help="the requests' tag (k31g1-TAG<s>a<aaa>-00)")
    a = ap.parse_args()
    S = json.load(open(a.sessions))["sessions"]
    order = [int(x) for x in a.only.split(",")] if a.only else list(range(len(S)))
    t_start = time.time()
    bad = 0
    tot = {"steps": 0.0, "acc": 0.0, "tok": 0, "pos": []}
    out = open(a.out, "a")
    for si in order:
        x = S[si]
        toks = [int(t) for t in x["tokens"]]
        m0, n0, sec, tok = metrics(a.metrics), 0, 0.0, 0
        dsec, dtok = 0.0, 0
        for na, (s, e) in enumerate(x["spans"]):
            if time.time() - t_start > a.budget_s:
                print(f"drc s{si}: the budget of {a.budget_s:.0f} s is spent: answers {na}.. left out", flush=True)
                break
            rid = f"k31g1-{a.tag}{si}a{na:03d}-00"
            try:
                r = (force_stream if a.stream else force)(a.url, toks, int(s), int(e), rid, 9100 + 1000 * si + na, a.top,
                                                          a.timeout)
            except Exception as ex:  # noqa: BLE001
                bad += 1
                print(f"drc s{si} a{na}: FAILED {type(ex).__name__}: {str(ex)[:300]}", flush=True)
                out.write(json.dumps({"session": si, "answer": na, "span": [s, e], "error": repr(ex)[:300]}) + "\n")
                out.flush()
                if bad >= 3:
                    print("drc: 3 answers failed: stopped", flush=True)
                    return 1
                continue
            r.update(session=si, answer=na, span=[s, e], rid=rid)
            out.write(json.dumps(r) + "\n")
            out.flush()
            n0 += 1
            sec += r["seconds"]
            tok += e - s
            if "decode_s" in r:
                dsec += r["decode_s"]
                dtok += e - s - 1                                # (the first token comes with the prompt's last chunk)
        m1 = metrics(a.metrics)
        steps, acc = m1["drafts"] - m0["drafts"], m1["accepted"] - m0["accepted"]   # (vLLM's drafts: verify steps)
        dts = m1.get("draft_tokens", 0.0) - m0.get("draft_tokens", 0.0)           # (drafts verified: a step's rows - 1)
        pos, k = [], 0
        while f"pos{k}" in m1:                                    # (how many steps took draft 1, 2, ...)
            pos.append(m1[f"pos{k}"] - m0.get(f"pos{k}", 0.0))
            k += 1
        tot["steps"] += steps
        tot["acc"] += acc
        tot["tok"] += tok
        tot["pos"] = [u + v for u, v in zip(tot["pos"], pos)] + pos[len(tot["pos"]):]
        print(f"drc s{si} {x['set']} {x['id'][:40]}: {n0} answers, {tok} tokens forced in {sec:.0f} s = "
              f"{tok / max(sec, 1e-9):.1f} tok/s; DSpark against the forced text: "
              f"{(1 + acc / steps) if steps else 0:.3f} tokens a step; drafts right "
              + " ".join(f"{v / steps:.3f}" for v in pos if steps)
              + (f"; decode {dtok / dsec:.2f} tok/s ({dtok} tokens in {dsec:.2f} s)" if dsec > 0 else "")
              + (f"; {steps:.0f} steps, {dts / steps:.3f} drafts a step" if steps else ""), flush=True)
    if tot["steps"]:
        print(f"drc total: {tot['tok']} tokens, {tot['steps']:.0f} steps, {1 + tot['acc'] / tot['steps']:.3f} tokens a "
              f"step; drafts right " + " ".join(f"{v / tot['steps']:.4f}" for v in tot["pos"]), flush=True)
    print(f"drc: done in {time.time() - t_start:.0f} s, {bad} failed", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
