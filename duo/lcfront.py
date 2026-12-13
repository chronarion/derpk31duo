"""The release's serving path under load (window LC3): clients of duo/front.py, the N >= 2 engines (default two: A and B)
in lockstep behind it.

  arrivals  20 requests of different sizes arriving at random, up to 8 at once, some ending by themselves
  cells     1, 2, 3, 4 and 8 conversations decoding (LF_CELLS; lcbench.py's cell, through the front's numbered commands)
  long      one answer, then two at once, of 3,000 tokens: past the 2,048 of context where the drafter's window and the
            attention's choice of tokens begin (12-11: two faults showed only there)
  prompts   a 32K prompt alone, then one beside three running answers (R21: the prompt at 75-85% of its speed alone, the
            answers at 15-25% of theirs), and a short request beside three answers (R22: its first token)
  stops     a stop string, an answer's client that leaves, one that leaves while its prompt is being read
  json      two answers held to a JSON schema (its grammar compiles on each station in its own time) beside a free one
  soak      SOAK_S seconds of everything at once: 10 clients, chats and completions, short and long, stop strings,
            clients that leave, schemas, whole answers, requests that are refused; SOAK_LONG=N: and a prompt of N
            tokens arriving a quarter and three fifths of the way through (each read beside the rest, its answer checked)
  kill      two long answers; engine --kill-role (default B; SIM_KILL=A tests live splicing) is killed in the middle:
            running answers continue on surviving station(s), nothing lost
  killprompt  the same with a long prompt being read beside them: it is answered on surviving station(s)
  linkfail  single-cable failure (e.g. A-B cut in a 3-station triangle while B-C and C-A stay up): clean lockstep
            departure to HOMES while running answers finish, then clean recovery to a new LOCK epoch once restored
  tails     a prompt's tail of 1-5 tokens in the step of another prompt's chunk (rows vLLM files as decode rows), at
            more than 8K keys: four pairs alone, two beside two answers
  home      engine A sent home on purpose in the middle of an answer (POST /home), the answer finished alone; decode
            cells of 1, 2, 4 and 8 conversations (LF_HOME_CELLS), which the front holds for its next epoch; a request in it
  sampling, tools, chunks, multiturn, churn, aborts, stall, wrap, rehome, seednull, long128, refusals: edge cases (lcedge.py)
After each phase the stations' state: one line, and FAILED if the lockstep was left or the stations' inputs or answers
ever differed (not after kill). Every line goes to stdout and, with --log, to the window's log.
   python3 -I lcfront.py URL OUT.json --phases arrivals,cells,prompts,stops,kill --metrics http://127.0.0.1:8114 \\
       [--killfile FILE --kill-role B --roles A,B --linkfail-file FILE --link-fail A-B --log FILE --tag LC3]"""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lcbench  # noqa: E402
import lcedge  # noqa: E402
from lcbench import Stream, long_text, texts  # noqa: E402

ARGS = None
BAD = []
RES: dict = {}


def say(text: str) -> None:
    line = f"{time.strftime('%F %T')} {ARGS.tag}: {text}"
    print(line, flush=True)
    if ARGS.log:
        with open(ARGS.log, "a") as f:
            f.write(line + "\n")


def failed(text: str) -> None:
    BAD.append(text)
    say(f"FAILED: {text}")


def health() -> dict:
    with urllib.request.urlopen(ARGS.url.rstrip("/") + "/duo/health", timeout=10) as r:
        return json.load(r)


def roles_of(h: dict = None) -> list:
    """Ordered station role names (from --roles when passed, else /duo/health engines, else ['A', 'B'])."""
    raw = getattr(ARGS, "roles", "") if ARGS is not None else ""
    if raw:
        return [x.strip() for x in raw.split(",") if x.strip()]
    if h and h.get("engines"):
        return sorted(h["engines"])
    return ["A", "B"]


def post_kill_state(roles: list, killed: str) -> str:
    """Expected front state after `killed` goes down while all other roles stay up."""
    alive = [r for r in roles if r != killed]
    if not alive:
        return "DOWN"
    if len(alive) == 1:
        return f"SOLO-{alive[0]}"
    return "HOMES-" + "".join(alive)


def idle(secs: float) -> bool:
    """Whether every request has ended, on every up engine, within secs."""
    t = time.time() + secs
    while time.time() < t:
        h = health()
        if h["in_flight"] == 0 and all(int((e.get("admit") or {}).get("requests") or 0) == 0
                                       for s, e in h["engines"].items() if s not in h["down"]):
            return True
        time.sleep(0.5)
    return False


def lockstep(phase: str, must: bool = True) -> None:
    """The stations' state after a phase."""
    time.sleep(2)                                          # (the front reads the engines every second)
    h = health()
    c = h["counters"]
    roles = roles_of(h)
    st = {s: (e.get("status") or [0] * 16)[:5] for s, e in h["engines"].items()}
    adm = {s: (e.get("admit") or {}).get("counts") for s, e in h["engines"].items()}
    st_s = " ".join(f"{s} {st.get(s)}" for s in roles)
    adm_s = " ".join(f"{s} {adm.get(s)}" for s in roles)
    say(f"lockstep after {phase}: {h['state']}, epoch {h['epoch']}, left {c['left_lockstep']} times; answers alike "
        f"{c['same']}, unlike {c['differ']}; [timeouts, inputs, owners, sends, waits] {st_s}; "
        f"steps {adm_s}")
    RES[f"health after {phase}"] = h
    missing = [s for s in roles if s not in h["engines"]]
    if must and (h["state"] != "LOCK" or c["left_lockstep"] or c["differ"] or h.get("down") or missing
                 or any(sum(x[:4]) for x in st.values())):
        failed(f"{phase}: the lockstep did not hold ({h['log'][-2:]})")


def stream(prompt: str, tokens: int, seed: int, temperature: float = 1.0, ignore_eos: bool = True, **body) -> Stream:
    s = Stream(ARGS.url, "", prompt, tokens, seed, temperature)
    s.body.pop("request_id")                               # (the front numbers it)
    s.body["ignore_eos"] = ignore_eos
    s.body.update(body)
    return s


def start(*ss) -> list:
    ths = [threading.Thread(target=s.run, daemon=True) for s in ss]
    for t in ths:
        t.start()
    return ths


def wait_tokens(ss: list, secs: float) -> bool:
    t = time.time() + secs
    while time.time() < t and not all(s.at for s in ss):
        time.sleep(0.05)
    return all(s.at for s in ss)


def explain(i: int, chars: int = 3000) -> str:
    pool = texts(chars)
    f, t = pool[(7 * i) % len(pool)]
    return f"Here is an excerpt of {f}:\n\n{t}\n\nExplain in detail what it does and why."


def rate(ss: list, a: float, b: float) -> float:
    return sum(s.count(b) - s.count(a) for s in ss) / max(1e-9, b - a)


# ------------------------------------------------------------------------------------------------------- the phases
def arrivals() -> None:
    rng = random.Random(77)
    ss, ths = [], []
    for i in range(20):
        s = stream(explain(i, rng.choice([600, 1500, 3000, 9000])), rng.choice([64, 200, 400, 700]), 100 + i,
                   ignore_eos=rng.random() < 0.5)
        ss.append(s)
        ths += start(s)
        time.sleep(rng.uniform(0.2, 1.6))
    for t in ths:
        t.join(600)
    bad = [s.err or "no tokens" for s in ss if s.err or not s.at]
    say(f"front: arrivals: {len(ss) - len(bad)} of {len(ss)} answered, {sum(s.total for s in ss)} tokens, first token "
        f"after up to {max([s.first - s.t0 for s in ss if s.at] or [0]):.2f} s")
    if bad:
        failed(f"arrivals: {bad[:3]}")
    lockstep("arrivals")


def cells() -> None:
    a = argparse.Namespace(url=ARGS.url, tag="lf", tokens=ARGS.tokens, temperature=1.0, metrics=ARGS.metrics, chars=3300)
    res: list = []
    for n in (int(x) for x in os.environ.get("LF_CELLS", "1,2,3,4,8").split(",") if x):
        lcbench.cell(a, n, 1, res)
    RES["cells"] = res
    for x in res:
        if "tok_s" in x:
            say(f"front: C{x['n']} {x['tok_s']:.1f} tok/s {x['steps_s']:.2f} st/s acc {x['acceptance']:.2f} (TTFT up to "
                f"{x['ttft_max_s']:.2f} s)")
        else:
            failed(f"cells: C{x['n']}: {x['error']}")
    lockstep("cells")


def long_answers() -> None:
    n_tok = 300 if ARGS.sim else 3000
    for n in (1, 2):
        ss = [stream(explain(60 + 3 * n + i), n_tok, 600 + 10 * n + i) for i in range(n)]
        ths = start(*ss)
        for t in ths:
            t.join(300)
        short = [(s.err, s.total) for s in ss if s.err or s.total < n_tok - 8]
        say(f"front: long: {n} of {n_tok} tokens at once: {sum(s.total for s in ss)} tokens, "
            f"{sum(s.total / max(1e-9, s.at[-1][0] - s.first) for s in ss if len(s.at) > 1):.1f} tok/s")
        if short:
            failed(f"long: {short[:2]}")
        lockstep(f"long answers, {n} at once")


def prompt_of(tokens: int, k: int) -> str:
    rng = random.Random(f"lf-{tokens}-{k}")
    return (f"Run {k} {rng.random()}. Here are some Python modules. In one line, what do they do?\n\n"
            f"{long_text(int(tokens * 3.4), rng)}")


def prompts() -> None:
    p = stream(prompt_of(32768, 0), 8, 5, 0.0)
    p.run()
    if p.err or not p.at:
        return failed(f"prompts: alone: {p.err or 'no tokens'}")
    alone = p.prompt_tokens / (p.first - p.t0)
    say(f"front: prompt {p.prompt_tokens} tokens alone: {alone:.0f} tok/s")
    q = stream("Say hello.", 8, 5, 0.0, reasoning_effort="none")
    q.run()
    short_alone = q.first - q.t0 if q.at else float("nan")
    ds = [stream(explain(20 + i), 12000, 300 + i) for i in range(3)]
    ths = start(*ds)
    if not wait_tokens(ds, 60):
        return failed(f"prompts: the answers did not start: {[d.err for d in ds]}")
    time.sleep(8)
    t1 = time.time()
    before = rate(ds, t1 - 6, t1)
    q = stream("Say hello.", 8, 6, 0.0, reasoning_effort="none")
    q.run()
    short = q.first - q.t0 if q.at else float("nan")
    time.sleep(2)
    out = []
    for k in (1, 2):
        p = stream(prompt_of(32768, k), 8, 5, 0.0)
        p.run()
        if p.err or not p.at:
            return failed(f"prompts: beside: {p.err or 'no tokens'}")
        v = p.prompt_tokens / (p.first - p.t0)
        d = rate(ds, p.t0, p.first)
        out.append({"prompt_tokens": p.prompt_tokens, "tok_s": v, "answers_tok_s": d})
        say(f"front: prompt {p.prompt_tokens} tokens beside 3 answers: {v:.0f} tok/s ({100 * v / alone:.0f}% of alone); "
            f"the answers {d:.1f} tok/s ({100 * d / max(1e-9, before):.0f}% of their {before:.1f}) [R21]")
        time.sleep(3)
    say(f"front: short request: first token after {short:.2f} s beside 3 answers, {short_alone:.2f} s alone [R22]")
    RES["prompts"] = {"alone_tok_s": alone, "before_tok_s": before, "beside": out, "short_s": short,
                      "short_alone_s": short_alone}
    alive = [d for d in ds if not d.err and d.t_end is None]
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    if len(alive) < 3:
        failed(f"prompts: an answer ended early: {[(d.err, d.total) for d in ds]}")
    if not idle(15):
        failed("prompts: the answers whose clients left did not end on both engines in 15 s")
    lockstep("prompts")


def stops() -> None:
    stop, want = ("sigma", "") if ARGS.sim else ("\n37", "36")
    s = stream("Count from 1 to 100, one number per line, digits only, nothing else.", 600, 1, 0.0, False,
               reasoning_effort="none", stop=[stop])
    s.run()
    tail = s.text.strip()[-30:]
    ok = not s.err and s.finish == "stop" and tail.endswith(want) and stop not in s.text
    say(f"front: a stop string: ends with {tail!r}, finish {s.finish}, {s.err or 'no error'}")
    if not ok:
        failed(f"stops: {s.text[-60:]!r}")
    d = stream(explain(31), 4000, 9)
    t = start(d)
    wait_tokens([d], 60)
    time.sleep(2)
    d.leave()
    t[0].join(30)
    a = idle(15)
    p = stream(prompt_of(32768, 7), 8, 5, 0.0)             # a client that leaves while its prompt is being read
    t = start(p)
    time.sleep(3)
    p.leave()
    t[0].join(30)
    b = idle(40)
    say(f"front: clients that left: an answer's ended on both engines {a}, a prompt's {b}")
    if not (a and b):
        failed("stops: a request whose client left went on")
    lockstep("stops")


def badreq() -> None:
    """Requests that vLLM refuses inside the stream, after its HTTP 200 (sampling parameters it cannot take with drafts,
    and others), beside two running answers: each must end with an error, and a short request after them must start at
    once (a refused request's number is spent; it was never received by either scheduler)."""
    run = [stream(explain(80 + i), 400, 900 + i) for i in range(2)]
    ths = start(*run)
    wait_tokens(run, 60)
    bad = {"min_p": {"min_p": 0.05}, "logit_bias": {"logit_bias": {"100": 5}},
           "top_logprobs 25": {"logprobs": True, "top_logprobs": 25},
           "a stop string and min_p": {"min_p": 0.05, "stop": ["zzzz"]}}
    errs = {}
    for name, kw in bad.items():
        b = stream("Say hi.", 20, 44, 1.0, False, **kw)
        b.run()
        errs[name] = bool(b.err) and not b.text
    t0 = time.time()
    s = stream("Say hi.", 8, 45, 0.0, False, reasoning_effort="none")
    s.run()
    ttft = (s.first - s.t0) if getattr(s, "first", None) else None
    for t in ths:
        t.join(300)
    say(f"front: refused inside the stream: {errs}; a request after them: {'first token after %.2f s' % ttft if ttft else 'no answer'}"
        f" ({time.time() - t0:.1f} s in all)")
    if not all(errs.values()):
        failed(f"badreq: not every refused request ended with an error: {errs}")
    if s.err or ttft is None or ttft > 20:
        failed(f"badreq: the request after the refused ones did not start in time: {s.err or ttft}")
    lockstep("badreq")


SCHEMA = {"type": "json_schema", "json_schema": {"name": "x", "schema": {
    "type": "object", "properties": {"name": {"type": "string", "maxLength": 12}, "n": {"type": "integer", "minimum": 0,
                                                                                         "maximum": 99}},
    "required": ["name", "n"], "additionalProperties": False}}}


def json_out() -> None:
    free = stream(explain(51), 300, 11)
    ss = [stream("Give a name and a number as JSON.", 400, 12 + i, 0.0, False, reasoning_effort="none",
                 response_format=SCHEMA) for i in range(2)]
    for t in start(free, *ss):
        t.join(120)
    got = [s.text.strip()[:60] for s in ss]
    say(f"front: JSON answers: {got}, beside a free one ({free.total} tokens)")
    if any(s.err or not s.at for s in ss + [free]):
        failed(f"json: {[s.err or s.total for s in ss + [free]]}")
    if not ARGS.sim:
        for s in ss:
            try:
                json.loads(s.text)
            except ValueError:
                failed(f"json: {s.text[:80]!r}")
    lockstep("json")


def soak() -> None:
    secs = float(os.environ.get("SOAK_S", "90"))
    long_n = int(os.environ.get("SOAK_LONG", "0") or 0)
    t_start = time.time()
    end, n, errs, lock = t_start + secs, {}, [], threading.Lock()

    def one(kind: str, rng) -> None:
        tokens = rng.choice([20, 60, 150, 400])
        p = explain(rng.randrange(1000), rng.choice([200, 800, 3000, 8000]))
        s = stream(p, tokens, rng.randrange(1 << 30), ignore_eos=rng.random() < 0.5)
        if kind == "stop":
            s.body["stop"] = rng.choice(["sigma", " the ", "\n\n", "1", [" of", "kappa"]])
        elif kind == "json":
            s.body.update(response_format=SCHEMA, reasoning_effort="none", ignore_eos=False)
        elif kind == "completion":
            s.path = "/v1/completions"
            s.body = {"model": lcbench.MODEL, "prompt": p[:500], "max_tokens": tokens, "seed": 5, "stream": True,
                      "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
        elif kind == "whole":
            s.body.pop("stream_options")
            s.body["stream"] = False
            req = urllib.request.Request(ARGS.url.rstrip("/") + "/v1/chat/completions", json.dumps(s.body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                assert json.load(r)["choices"][0]["finish_reason"]
            return
        elif kind == "refused":
            s.body["max_tokens"] = -5
            s.run()
            assert s.err and "400" in s.err, s.err
            return
        if kind == "leave":
            t = start(s)[0]
            time.sleep(rng.uniform(0.05, 4))
            s.leave()
            t.join(60)
            return
        s.run()
        assert not s.err and (s.at or s.finish), s.err or "no tokens"

    def client(k: int) -> None:
        rng = random.Random(k)
        while time.time() < end:
            kind = rng.choices(["chat", "leave", "stop", "json", "completion", "whole", "refused"],
                               [30, 20, 15, 10, 10, 10, 5])[0]
            try:
                one(kind, rng)
                with lock:
                    n[kind] = n.get(kind, 0) + 1
            except Exception as ex:                        # noqa: BLE001
                with lock:
                    errs.append(f"{kind}: {type(ex).__name__}: {str(ex)[:120]}")
            time.sleep(rng.uniform(0, 1))
    def long_client() -> None:
        """SOAK_LONG: a long prompt arriving twice while the soak's clients run."""
        for j, at in enumerate((0.25, 0.6)):
            time.sleep(max(0.0, t_start + at * secs - time.time()))
            try:
                s = stream(prompt_of(long_n, 40 + j), 64, 77 + j, 0.0)
                s.run()
                assert not s.err and s.at, s.err or "no tokens"
                with lock:
                    n["long_prompt"] = n.get("long_prompt", 0) + 1
                say(f"front: soak: a prompt of {s.prompt_tokens} tokens arrived at {at * secs:.0f} s: first token after "
                    f"{s.first - s.t0:.1f} s, {s.total} tokens")
            except Exception as ex:                        # noqa: BLE001
                with lock:
                    errs.append(f"long_prompt: {type(ex).__name__}: {str(ex)[:120]}")
    ths = [threading.Thread(target=client, args=(k,), daemon=True) for k in range(10)]
    if long_n > 0:
        ths.append(threading.Thread(target=long_client, daemon=True))
    for t in ths:
        t.start()
    for t in ths:
        t.join(secs + 300)
    say(f"front: soak {secs:.0f} s: {sum(n.values())} requests {n}, {len(errs)} errors")
    if errs:
        failed(f"soak: {errs[:3]}")
    if not idle(60):
        failed("soak: requests still running on an engine a minute later")
    lockstep("soak")


def kill() -> None:
    if not ARGS.killfile:
        return
    h0 = health()
    roles = roles_of(h0)
    who = ARGS.kill_role or "B"
    if who not in roles:
        return failed(f"kill: kill role {who!r} not in station roles {roles}")
    spliced0 = h0["counters"].get("spliced", 0)
    say(f"kill: armed (target {who})")
    time.sleep(16)                                         # (the window's script sees this line, then looks every second)
    n_tok = int(os.environ.get("KILL_TOKENS", "2500"))
    ds = [stream(explain(40 + i), n_tok, 500 + i) for i in range(2)]
    ths = start(*ds)
    if not wait_tokens(ds, 60):
        return failed(f"kill: the answers did not start: {[d.err for d in ds]}")
    time.sleep(8)
    t0 = time.time()
    with open(ARGS.killfile, "w") as f:
        f.write(who)
    for t in ths:
        t.join(300)
    rows = []
    for d in ds:
        ts = [x[0] for x in d.at]
        gaps = sorted(((b - a, a - t0) for a, b in zip(ts, ts[1:]) if b > t0), reverse=True)[:2]
        rows.append({"err": d.err, "tokens": d.total, "gap_s": round(gaps[0][0], 2) if gaps else None,
                     "gap_at_s": round(gaps[0][1], 1) if gaps else None})
    g = max((x["gap_at_s"] or 0) + (x["gap_s"] or 0) for x in rows)
    end = min((d.t_end for d in ds if d.t_end), default=time.time())
    time.sleep(1.5)
    h1 = health()
    want_state = post_kill_state(roles, who)
    spliced = h1["counters"].get("spliced", 0) - spliced0
    say(f"front: engine {who} killed: state {h1['state']} (want {want_state}), down {h1['down']}, spliced +{spliced}; "
        f"answers {rows}; before {rate(ds, t0 - 6, t0):.1f} tok/s, after {rate(ds, t0 + g + 2, end):.1f}")
    RES["kill"] = rows
    RES["kill_info"] = {"role": who, "state": h1["state"], "want_state": want_state, "down": h1["down"],
                        "spliced": spliced}
    if any(d.err or d.total < n_tok for d in ds):
        failed(f"kill ({who}): an answer was lost")
    if who not in h1["down"] or h1["state"] != want_state:
        failed(f"kill ({who}): unexpected post-kill state {h1['state']} / down {h1['down']} (want {want_state})")
    if who == roles[0] and spliced < 1:
        failed(f"kill ({who}): primary was killed while answers ran, expected splice count >= 1 (got {spliced})")
    n_after = max(1, len(roles) - 1)
    for i in range(n_after):
        s = stream("Say hello in three languages.", 60, 3 + i, 0.0, False, reasoning_effort="none")
        s.run()
        say(f"front: a new request after the kill ({i + 1}/{n_after}): {s.text.strip()[:80]!r} {s.err or ''}")
        if s.err or not s.text:
            failed(f"kill ({who}): a new request got no answer")
    lockstep("kill", must=False)


def tails() -> None:
    """A prompt's last few tokens in the step of another prompt's chunk: vLLM files those rows as decode rows by their
    length (up to 1 + the drafts) and they took vLLM's decode top-k, which does not repeat past 2,048 keys (LC3b's step
    14338: 2 such rows and a 1,024-row prompt). Prompt X of several chunks + k tokens, then prompt Y while X is being read
    (Y joins two forwards after a forward that both stations launched with it; vLLM launches each forward one ahead): X's
    tail of k rows, at more than 8K keys, shares a step with Y's first chunk. Alone (8,192-row chunks) and beside two answers (K31_LS_PROMPT_ROWS: 4,096-row chunks, 16 decode steps
    between); the lockstep must hold after each pair."""
    bad = []

    def pair(n: int, y: int, k: int, i: int) -> None:
        c0 = lcedge.counts()
        x = lcedge.comp(lcedge.ids(n, 9000 * i), 8, 400 + i)
        s = lcedge.comp(lcedge.ids(y, 9000 * i + 200000), 8, 450 + i)
        ths = start(x)
        time.sleep(0.3)
        ths += start(s)
        for t in ths:
            t.join(600)
        ok = lcedge.check(f"tails: a prompt of {n} tokens (a {k}-token tail) and one of {y}", c0)
        if x.err or s.err or not x.at or not s.at or not ok:
            bad.append(f"{n}+{y}: {x.err or ''} {s.err or ''}{'' if ok else ' the lockstep did not hold'}")
            idle(60)
    i = 0
    for k, y in ((2, 1024), (1, 3000), (4, 500), (5, 2000)):
        pair(5 * 8192 + k, y, k, i)
        i += 1
    say(f"front: tails: four pairs alone (8,192-row chunks): {len([b for b in bad])} failed")
    ds = [stream(explain(150 + j), 4000, 750 + j) for j in range(2)]
    ths = start(*ds)
    if not wait_tokens(ds, 120):
        bad.append("beside: the answers did not start")
    nb = len(bad)
    for k, y in ((2, 1024), (3, 2500)):
        pair(2 * 4096 + k, y, k, i)                        # (16 decode steps between the chunks: Y is in by the tail)
        i += 1
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    idle(30)
    say(f"front: tails: two pairs beside two answers (4,096-row chunks): {len(bad) - nb} failed")
    RES["tails"] = {"failed": bad}
    if bad:
        failed(f"tails: {bad[:4]}")
    lockstep("tails", must=False)


def home() -> None:
    """Leaving the lockstep and coming back, under load: engine A sent home on purpose in the middle of an answer (POST
    /home: what a mismatch does; B's receives then give up), the answer finished by A alone (HOME); then decode cells of
    LF_HOME_CELLS conversations (default 1,2,4,8), which the front holds while both stations are up but apart (HOMES,
    its gate) until the running answer has ended and the next epoch has begun: they run in the lockstep again (A alone
    under load is the kill phase's and the panel's). Then a request in that epoch.
    Window LC3b's A died 6 s into HOME (its drafter exchanged with B in HOME; a segfault in a graph's launch)."""
    if not ARGS.ctl_a:
        say("front: home: no control address of engine A (--ctl-a): skipped")
        return
    d = stream(explain(91), 600, 92)                       # (an engine leaves before its next batch: one must be running)
    ths = start(d)
    if not wait_tokens([d], 120):
        return failed(f"home: the answer did not start: {d.err}")
    e0 = health()["epoch"]
    lcedge.post(ARGS.ctl_a.rstrip("/") + "/home", {}, 10)
    t = time.time() + 60
    while time.time() < t and health()["state"] == "LOCK":
        time.sleep(0.2)
    st = health()["state"]
    for x in ths:
        x.join(300)
    if d.err or d.total < 600:
        failed(f"home: the answer running when A went home: {d.total} tokens {d.err or ''}")
    a = argparse.Namespace(url=ARGS.url, tag="lf", tokens=600 if not ARGS.sim else 200, temperature=1.0,
                           metrics=ARGS.metrics, chars=3300)
    res: list = []
    for n in (int(x) for x in os.environ.get("LF_HOME_CELLS", "1,2,4,8").split(",") if x):
        lcbench.cell(a, n, 1, res)
    RES["home cells"] = res
    cells_ = "; ".join(f"C{x['n']} {x['tok_s']:.1f} tok/s" if "tok_s" in x else f"C{x['n']} {x['error']}" for x in res)
    t = time.time() + 150
    while time.time() < t:
        h = health()
        if h["state"] == "LOCK" and h["epoch"] > e0:
            break
        time.sleep(0.5)
    h = health()
    say(f"front: home: engine A sent home in the middle of an answer ({d.total} tokens, finished alone): the front went "
        f"{st}; then {h['state']}, epoch {e0} -> {h['epoch']}, down {h['down']}; the cells, held for the next epoch: "
        f"{cells_}")
    if st == "LOCK" or any("tok_s" not in x for x in res):
        failed(f"home: {st}; {cells_[:200]}")
    if h["state"] != "LOCK" or h["epoch"] <= e0:
        return failed(f"home: no new lockstep epoch ({h['state']}, {h['log'][-2:]})")
    c0 = lcedge.counts()
    s = stream(explain(90), 120, 91, 0.0)
    s.run()
    if s.err or not s.at or not lcedge.check("home: a request in the next epoch", c0):
        failed(f"home: the next epoch's request: {s.err or 'the lockstep did not hold'}")
    lockstep("home", must=False)


def killprompt() -> None:
    h0 = health()
    roles = roles_of(h0)
    who = ARGS.kill_role or "B"
    if who not in roles:
        return failed(f"killprompt: kill role {who!r} not in station roles {roles}")
    spliced0 = h0["counters"].get("spliced", 0)
    ds = [stream(explain(40 + i), 1500, 500 + i) for i in range(2)]
    ths = start(*ds)
    if not wait_tokens(ds, 60):
        return failed(f"killprompt: the answers did not start: {[d.err for d in ds]}")
    p = stream(prompt_of(60000, 9), 40, 5, 0.0, False)
    t = start(p)
    time.sleep(float(os.environ.get("KILL_AT_S", "2.5")))
    with open(ARGS.killfile, "w") as f:
        f.write(who)
    for x in ths + t:
        x.join(300)
    h1 = health()
    spliced = h1["counters"].get("spliced", 0) - spliced0
    say(f"front: engine {who} killed while a prompt was read: the prompt's answer {p.total} tokens ({p.err}), first after "
        f"{p.first - p.t0 if p.at else 0:.1f} s; the others {[(d.total, d.err) for d in ds]}; counters {h1['counters']}")
    if any(d.err or d.total < 1500 for d in ds) or p.err or not p.at:
        failed(f"killprompt ({who}): an answer was lost")
    if who == roles[0] and spliced < 1:
        failed(f"killprompt ({who}): expected splice count >= 1 (got {spliced})")
    lockstep("killprompt", must=False)


def linkfail() -> None:
    """Single-cable failure (e.g. A-B cut in a 3-station triangle while B-C and C-A stay up): all stations stay alive
    and cleanly leave LOCK -> HOMES while running answers finish on primary, then recover to a new LOCK epoch once the
    link is restored."""
    if not ARGS.linkfail_file:
        say("front: linkfail: no --linkfail-file: skipped")
        return
    h0 = health()
    roles = roles_of(h0)
    pair = (ARGS.link_fail or f"{roles[0]}-{roles[1]}").strip()
    ends = [p.strip() for p in pair.split("-") if p.strip()]
    if len(ends) != 2 or ends[0] == ends[1] or any(e not in roles for e in ends):
        return failed(f"linkfail: invalid link pair {pair!r} for roles {roles}")
    e0 = h0["epoch"]
    n_tok = int(os.environ.get("LINKFAIL_TOKENS", "600" if ARGS.sim else "2500"))
    ds = [stream(explain(45 + i), n_tok, 550 + i) for i in range(2)]
    ths = start(*ds)
    if not wait_tokens(ds, 60):
        return failed(f"linkfail: the answers did not start: {[d.err for d in ds]}")
    time.sleep(float(os.environ.get("LINKFAIL_AT_S", "1.0")))
    mid_state, mid_down = None, None
    try:
        with open(ARGS.linkfail_file, "w") as f:
            f.write(pair)
        t = time.time() + 30
        while time.time() < t:
            hm = health()
            if hm["state"] != "LOCK":
                mid_state, mid_down = hm["state"], hm["down"]
                break
            time.sleep(0.2)
        for th in ths:
            th.join(300)
    finally:
        try:
            os.remove(ARGS.linkfail_file)
        except OSError:
            pass
    t = time.time() + 90
    while time.time() < t:
        h1 = health()
        if h1["state"] == "LOCK" and h1["epoch"] > e0:
            break
        time.sleep(0.5)
    h1 = health()
    say(f"front: linkfail ({pair} cut, {len(roles)} stations): mid state {mid_state}, down {mid_down}; answers "
        f"{[(d.total, d.err) for d in ds]}; recovered {h1['state']}, epoch {e0} -> {h1['epoch']}")
    RES["linkfail"] = {"pair": pair, "mid_state": mid_state, "mid_down": mid_down,
                       "answers": [(d.total, d.err) for d in ds], "epoch_before": e0, "epoch_after": h1["epoch"],
                       "state_after": h1["state"]}
    if mid_state != "HOMES" or mid_down:
        failed(f"linkfail ({pair}): expected clean LOCK -> HOMES with down=[], got {mid_state} / {mid_down}")
    if any(d.err or d.total < n_tok for d in ds):
        failed(f"linkfail ({pair}): an answer was lost ({[(d.total, d.err) for d in ds]})")
    if h1["state"] != "LOCK" or h1["epoch"] <= e0:
        return failed(f"linkfail ({pair}): did not recover to new LOCK epoch ({h1['state']}, {h1['log'][-2:]})")
    c0 = lcedge.counts()
    s = stream("Say hello in three languages.", 30, 77, 0.0, False, reasoning_effort="none")
    s.run()
    if s.err or not s.at or not lcedge.check(f"linkfail ({pair}): follow-up in new epoch", c0):
        failed(f"linkfail ({pair}): follow-up request failed ({s.err or 'lockstep did not hold'})")
    lockstep("linkfail", must=False)


def main() -> int:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--phases", default="arrivals,cells,long,prompts,stops,json,soak,kill")
    ap.add_argument("--sim", action="store_true")          # (duo/sim's made-up tokens)
    ap.add_argument("--metrics", default="")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--killfile", default="")
    ap.add_argument("--kill-role", default=os.environ.get("SIM_KILL", "B"))
    ap.add_argument("--linkfail-file", default="")
    ap.add_argument("--link-fail", default=os.environ.get("SIM_LINK_FAIL", "A-B"))
    ap.add_argument("--roles", default="")
    ap.add_argument("--ctls", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--tag", default="LC3")
    # (lcedge.py's phases: the engines' control ports, B's metrics, engine A's container for the stall phase)
    ap.add_argument("--ctl-a", default=os.environ.get("LF_CTL_A", ""))
    ap.add_argument("--ctl-b", default=os.environ.get("LF_CTL_B", ""))
    ap.add_argument("--metrics-b", default=os.environ.get("LF_METRICS_B", ""))
    ap.add_argument("--pause", default=os.environ.get("LF_PAUSE", ""))
    ARGS = ap.parse_args()
    if ARGS.ctls:
        ctls = [x.strip() for x in ARGS.ctls.split(",") if x.strip()]
        if not ARGS.ctl_a and len(ctls) >= 1:
            ARGS.ctl_a = ctls[0]
        if not ARGS.ctl_b and len(ctls) >= 2:
            ARGS.ctl_b = ctls[1]
    lcedge.bind(sys.modules[__name__])
    for name in ARGS.phases.split(","):
        t0 = time.time()
        try:
            {"arrivals": arrivals, "cells": cells, "long": long_answers, "prompts": prompts, "stops": stops, "json": json_out, "badreq": badreq, "soak": soak,
             "tails": tails, "home": home, "kill": kill, "killprompt": killprompt, "linkfail": linkfail, **lcedge.PHASES}[name]()
        except Exception as ex:                            # noqa: BLE001
            failed(f"{name}: {type(ex).__name__}: {ex}")
        RES[f"{name}_s"] = round(time.time() - t0, 1)
    json.dump({"args": vars(ARGS), "results": RES, "failed": BAD}, open(ARGS.out, "w"), indent=1)
    say("front: " + ("ALL PHASES PASS" if not BAD else f"{len(BAD)} FAILED: {'; '.join(BAD)[:300]}"))
    return 0 if not BAD else 1


if __name__ == "__main__":
    sys.exit(main())
