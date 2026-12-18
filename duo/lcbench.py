"""The lockstep at 1-4 conversations, and prompts read in it (docs/release-architecture.md section 12): through the mirror
(duo/mirror.py), every request tagged with the admission gate's group (engine/k31_engine/lsgate.py: its request id
k31gN-TAG-I), so both engines admit a cell's N requests before the same forward.

  decode   for each N: ROUNDS rounds of N streams at once, TOKENS tokens each (ignore_eos, temperature 1, a seed per
           request, about 900 tokens of real text as prompt: contexts stay under 2,048 tokens). Per round: tokens per
           second from the last stream's first token to the first stream's end (all N decoding), and the acceptance
           over the whole round from the engine's /metrics (its spec-decode counters); steps/s = tok/s / acceptance.
  prompt   each length: a cold prompt of that many tokens of real source text, 8 tokens out: prompt tokens over the time
           to the first one
  follow   a base prompt of --base tokens once, then per length follow-ups on it (base, short answer, new message of that
           many tokens): the time to the first token of a short turn on a cached prefix
   python3 -I lcbench.py URL decode OUT.json --cells 1,2,3,4 --rounds 2 --tokens 1024 --metrics http://127.0.0.1:8114
   python3 -I lcbench.py URL prompt OUT.json --lengths 8192,32768 --reps 2 --tag F2"""
import argparse
import glob
import http.client
import json
import os
import random
import re
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request

MODEL = "kimi-k3.1-pro"


def texts(chars: int):
    """Pieces of real text of about `chars` characters: the repository's documents and Python sources."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(here, "docs", "*.md")) + glob.glob(os.path.join(here, "README.md")) +
                   glob.glob(os.path.join(here, "engine", "k31_engine", "*.py")))
    out = []
    for f in files:
        try:
            t = open(f, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        for i in range(0, max(1, len(t) - chars), chars):
            out.append((os.path.relpath(f, here), t[i:i + chars]))
    return out


def long_text(chars: int, rng):
    """About `chars` characters of real source code: the Python standard library's modules, in a random order."""
    files = sorted(glob.glob("/usr/lib/python3*/*.py") + glob.glob("/usr/lib/python3*/*/*.py"))
    rng.shuffle(files)
    out, n = [], 0
    for f in files:
        try:
            t = open(f, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        out.append(f"# file: {os.path.basename(f)}\n{t}\n")
        n += len(out[-1])
        if n >= chars:
            break
    return "".join(out)[:chars]


def metrics(url: str) -> dict:
    """The engine's counters this bench reads (sums over labels), and how often each draft was right ("pos0", ...)."""
    got = {"drafts": 0.0, "accepted": 0.0, "generated": 0.0, "draft_tokens": 0.0}
    if not url:
        return got
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=20) as r:
            for line in r.read().decode(errors="replace").splitlines():
                m = re.match(r"vllm:(spec_decode_num_drafts|spec_decode_num_draft_tokens|spec_decode_num_accepted_tokens|"
                             r"generation_tokens)_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)", line)
                if m:
                    k = {"spec_decode_num_drafts": "drafts", "spec_decode_num_accepted_tokens": "accepted",
                         "generation_tokens": "generated", "spec_decode_num_draft_tokens": "draft_tokens"}[m.group(1)]
                    got[k] += float(m.group(2))
                m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)',
                             line)
                if m:
                    k = "pos" + m.group(1)
                    got[k] = got.get(k, 0.0) + float(m.group(2))
    except Exception as ex:  # noqa: BLE001
        print(f"metrics: {ex!r}", flush=True)
    return got


class Stream:
    """One streamed request; its tokens over time (continuous usage statistics in every chunk)."""

    def __init__(self, url, rid, prompt, tokens, seed, temperature):
        self.url, self.rid = url, rid
        self.body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
                     "ignore_eos": True, "temperature": temperature, "top_p": 1.0, "seed": seed, "stream": True,
                     "stream_options": {"include_usage": True, "continuous_usage_stats": True}, "request_id": rid}
        self.at = []                           # (time, completion tokens so far)
        self.text = ""                         # the answer's text (without its reasoning)
        self.finish = None
        self.prompt_tokens = None
        self.err = None
        self.sock = None
        self.left = False                      # leave() was called
        self.path = "/v1/chat/completions"
        self.t0 = self.t_end = None

    def run(self):
        u = urllib.parse.urlsplit(self.url)
        self.t0 = time.time()
        c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
        try:
            c.connect()
            self.sock = c.sock
            c.request("POST", u.path.rstrip("/") + self.path, body=json.dumps(self.body).encode(),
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
                for x in d.get("choices") or []:
                    self.text += (x.get("delta") or {}).get("content") or x.get("text") or ""
                    self.finish = x.get("finish_reason") or self.finish
                us = d.get("usage") or {}
                if us.get("prompt_tokens"):
                    self.prompt_tokens = us["prompt_tokens"]
                n = us.get("completion_tokens")
                if n:
                    self.at.append((time.time(), n))
        except Exception as ex:  # noqa: BLE001
            if not self.left:
                self.err = repr(ex)
        finally:
            c.close()
        self.t_end = time.time()

    def leave(self):
        """Go away now, as a client that closes its connection."""
        self.left = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except (OSError, AttributeError):
            pass

    @property
    def first(self):
        return self.at[0][0] if self.at else None

    @property
    def total(self):
        return self.at[-1][1] if self.at else 0

    def count(self, t: float) -> float:
        """Tokens generated by time t (between chunks: linear)."""
        if not self.at or t <= self.at[0][0]:
            return 0.0 if not self.at or t < self.at[0][0] else self.at[0][1]
        p = self.at[0]
        for q in self.at[1:]:
            if t <= q[0]:
                return p[1] + (q[1] - p[1]) * (t - p[0]) / max(1e-9, q[0] - p[0])
            p = q
        return self.at[-1][1]


def run_group(streams: list) -> None:
    ths = [threading.Thread(target=s.run) for s in streams]
    for t in ths:
        t.start()
        time.sleep(0.08)                       # (the mirror starts requests one by one; the gate admits them together)
    for t in ths:
        t.join()


def cell(args, n: int, rounds: int, res: list) -> None:
    pool = texts(args.chars)
    rng = random.Random(1000 + n)
    rng.shuffle(pool)
    k = 0
    for r in range(rounds):
        ss = []
        for i in range(n):
            f, t = pool[k % len(pool)]
            k += 1
            p = (f"Here is an excerpt of {f}:\n\n{t}\n\nExplain in detail what it does and why, then go on with everything "
                 f"a careful reviewer would want to know.")
            ss.append(Stream(args.url, f"k31g{n}-{args.tag}{n}r{r}-{i:02d}", p, args.tokens, 7000 + 10 * n + i,
                             args.temperature))
        m0 = metrics(args.metrics)
        run_group(ss)
        m1 = metrics(args.metrics)
        bad = [s.err for s in ss if s.err]
        if bad or not all(s.at for s in ss):
            print(f"C{n} round {r}: FAILED {bad or 'no tokens'}", flush=True)
            res.append({"kind": "decode", "n": n, "round": r, "error": bad or "no tokens"})
            continue
        a, b = max(s.first for s in ss), min(s.t_end for s in ss)     # all n decoding
        got = sum(s.count(b) - s.count(a) for s in ss)
        tps = got / max(1e-9, b - a)
        drafts, acc_toks = m1["drafts"] - m0["drafts"], m1["accepted"] - m0["accepted"]
        acc = 1 + acc_toks / drafts if drafts > 0 else 0.0
        pos = []                                                     # the share of steps that take draft 1, 2, ...
        while drafts > 0 and f"pos{len(pos)}" in m1:
            pos.append((m1[f"pos{len(pos)}"] - m0.get(f"pos{len(pos)}", 0.0)) / drafts)
        wall = max(s.t_end for s in ss) - min(s.t0 for s in ss)
        x = {"kind": "decode", "n": n, "round": r, "tok_s": tps, "acceptance": acc, "steps_s": tps / acc if acc else 0,
             "window_s": b - a, "t_a": a, "t_b": b, "tokens": sum(s.total for s in ss), "wall_s": wall,
             "ttft_max_s": max(s.first - s.t0 for s in ss), "prompt_tokens": [s.prompt_tokens for s in ss],
             "drafts": drafts, "by_draft": pos}
        res.append(x)
        print(f"C{n} round {r}: {tps:.1f} tok/s {x['steps_s']:.2f} st/s acc {acc:.2f} (window {b - a:.1f} s, "
              f"{x['tokens']} tokens, TTFT up to {x['ttft_max_s']:.2f} s, prompts {x['prompt_tokens']}; drafts right "
              f"{' '.join(f'{p:.2f}' for p in pos)})", flush=True)


def prompts(args, lengths: list, reps: int, res: list) -> None:
    for L in lengths:
        for k in range(reps):
            rng = random.Random(f"{args.tag}-{L}-{k}")
            t = long_text(int(L * 3.4), rng)
            p = (f"Run {args.tag} {L} {k} {rng.random()}. Here are some Python modules. In one line, what do they do?\n\n"
                 f"{t}")
            s = Stream(args.url, f"k31g1-{args.tag}p{L}k{k}-00", p, 8, 5, 0.0)
            run_group([s])
            if s.err or not s.at:
                print(f"prompt {L} rep {k}: FAILED {s.err or 'no tokens'}", flush=True)
                res.append({"kind": "prompt", "target": L, "rep": k, "error": s.err or "no tokens"})
                continue
            ttft = s.first - s.t0
            x = {"kind": "prompt", "target": L, "rep": k, "prompt_tokens": s.prompt_tokens, "ttft_s": ttft,
                 "tok_s": (s.prompt_tokens or 0) / ttft}
            res.append(x)
            print(f"prompt {args.tag} {s.prompt_tokens} tokens rep {k}: first token after {ttft:.2f} s = "
                  f"{x['tok_s']:.0f} tok/s", flush=True)


def follows(args, lengths: list, reps: int, res: list) -> None:
    """Short follow-ups on a cached prefix (agent traffic): a base prompt of --base tokens read once (its 64-token
    blocks then cached), then for each length L, reps follow-ups: the base, a short answer, then a new message of about L
    tokens of other text. The time to each one's first token; only the new tokens (and the base's last block) are read."""
    rng = random.Random(f"{args.tag}-base")
    p0 = f"Run {args.tag} base {rng.random()}. Here are some Python modules.\n\n{long_text(int(args.base * 3.4), rng)}"
    s = Stream(args.url, f"k31g1-{args.tag}fb-00", p0, 2, 5, 0.0)
    run_group([s])
    if s.err or not s.at:
        print(f"follow base: FAILED {s.err or 'no tokens'}", flush=True)
        res.append({"kind": "follow", "target": 0, "error": s.err or "no tokens"})
        return
    print(f"follow {args.tag} base {s.prompt_tokens} tokens: first token after {s.first - s.t0:.2f} s", flush=True)
    for L in lengths:
        for k in range(reps):
            r2 = random.Random(f"{args.tag}-{L}-{k}-follow")
            t = long_text(int(L * 3.4), r2)
            s = Stream(args.url, f"k31g1-{args.tag}f{L}k{k}-00", "", 8, 5, 0.0)
            s.body["messages"] = [{"role": "user", "content": p0}, {"role": "assistant", "content": "Noted."},
                                  {"role": "user", "content": f"Follow-up {k} {r2.random()}: in one line, what does this add?\n\n{t}"}]
            run_group([s])
            if s.err or not s.at:
                print(f"follow {L} rep {k}: FAILED {s.err or 'no tokens'}", flush=True)
                res.append({"kind": "follow", "target": L, "rep": k, "error": s.err or "no tokens"})
                continue
            ttft = s.first - s.t0
            res.append({"kind": "follow", "target": L, "rep": k, "prompt_tokens": s.prompt_tokens, "ttft_s": ttft,
                        "base": args.base})
            print(f"follow {args.tag} {L} new tokens rep {k} ({s.prompt_tokens} in all): first token after {ttft:.3f} s",
                  flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("what", choices=("decode", "prompt", "follow"))
    ap.add_argument("out")
    ap.add_argument("--cells", default="1,2,3,4")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--chars", type=int, default=3300)       # (of the decode cells' excerpts: ~1,000 tokens)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lengths", default="8192,32768")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--base", type=int, default=16384)       # (follow: the cached prefix's tokens)
    ap.add_argument("--tag", default="lc")
    ap.add_argument("--metrics", default="")
    a = ap.parse_args()
    res: list = []
    if a.what == "decode":
        for n in [int(x) for x in a.cells.split(",")]:
            cell(a, n, a.rounds, res)
        for n in [int(x) for x in a.cells.split(",")]:
            xs = [x for x in res if x.get("n") == n and "tok_s" in x]
            if xs:
                mt = sum(x["tok_s"] for x in xs) / len(xs)
                ms = sum(x["steps_s"] for x in xs) / len(xs)
                print(f"C{n} {mt:.1f} tok/s {ms:.2f} st/s acc {mt / ms if ms else 0:.2f}", flush=True)
    elif a.what == "follow":
        follows(a, [int(x) for x in a.lengths.split(",")], a.reps, res)
    else:
        prompts(a, [int(x) for x in a.lengths.split(",")], a.reps, res)
    json.dump({"args": vars(a), "results": res}, open(a.out, "w"), indent=1)
    return 0 if res and not any("error" in x for x in res) else 1


if __name__ == "__main__":
    sys.exit(main())
