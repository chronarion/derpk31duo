"""Edge cases of the lockstep (duo-edge), phases of duo/lcfront.py: what LC3's phases do not reach. Each phase ends with
lcfront's state line (lockstep): both stations' [timeouts, inputs, owners, sends, waits], the front's transitions and
its count of answers that differed between the stations, and FAILED if the lockstep did not hold.

  sampling   one request at a time with each sampling parameter that takes vLLM's sampler instead of the one-kernel
             verify (the server's default top-p 0.95, temperature 0.6, top-k, min-p, penalties, logit bias, log-probs,
             min_tokens with stop_token_ids, bad words, allowed tokens, max_tokens 1, "seed": null, prompt log-probs),
             then six of them at once; known answers at temperature 0
  tools      tool calls (tool_choice auto, required, by name; the tool's answer in a second turn), JSON with reasoning on
  chunks     prompts of exact token counts (token ids through /v1/completions) at the chunk boundaries (2,048, 4,096,
             8,192, 16,384 and +-1, the last piece 1-63 rows), alone (8,192-row chunks) and beside three answers
             (4,096-row chunks); a prompt's 1-4-row tail past 2,048 keys in the same step as another prompt's rows
             (LC3b's tag 131); six answers whose contexts cross 2,048 tokens at different steps
  multiturn  prefix-cache hits inside one epoch: one long prompt, then the same prefix with 1-63 more tokens (the new rows
             are a small piece at ~5,000 tokens of context), a chat continued over three turns, the same prompt twice at once
  churn      three answers at a time, one ending first by max_tokens (two then decode with drafts made for three: 2 x 5
             rows), three times; then LF_CHURN_S seconds of 12 clients (at most 8 at once in the engines, the rest wait in
             the front) with short answers of 1-120 tokens: the batch grows and shrinks every few steps
  aborts     clients that leave: six at once, one at its answer's last tokens, one during its prompt's chunks beside two
             answers, one waiting in the front behind eight
  stall      (windows) engine A's container paused for 50, 200, 400 and 600 ms (docker pause: a host hiccup below the
             1,000 ms receive bound) while four answers decode
  wrap       more than 127 refused requests (both engines answer 400; each spends a command number) while idle, then two
             requests beside a running answer; and again while a 32K prompt is read beside two answers: the control byte's
             count of commands (7 bits) must not wrap (lsadmit.Admission.report)
  rehome     the lockstep left on purpose (POST /home to engine A; B's receive then gives up: what a mismatch does), an
             answer finished by A alone,
             the front's next epoch, then that answer's continuation: both stations must read the same rows
             (lsadmit/duomode: the prefix caches at an epoch's start)
  seednull   three answers with "seed": null (temperature 1, the server's top-p): the front must give them its seeds
  long128    a 128K prompt beside seven answers (4,096-row chunks between their steps), an eighth conversation meanwhile
  refusals   requests vLLM refuses inside their streams (min_p, logit_bias with drafts; top_logprobs > 20; a bad JSON
             schema; stop / allowed token ids past the vocabulary; a whole answer with stop strings that the front streams),
             each beside two running answers and followed by a plain request that must be admitted at once"""
import json
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request

F = None                                   # lcfront (bound by its main)
_IDS: dict = {}


def bind(module) -> None:
    global F
    F = module


def A():
    return F.ARGS


# ------------------------------------------------------------------------------------------------------- helpers
def post(url: str, body: dict, secs: float = 30):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=secs) as r:
        return json.load(r)


def metric(url: str, name: str) -> float:
    """A vLLM counter of an engine (sum over labels); nan if unknown."""
    if not url:
        return float("nan")
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as r:
            v = 0.0
            for line in r.read().decode(errors="replace").splitlines():
                if line.startswith(f"vllm:{name}") and not line.startswith("#"):
                    v += float(line.rsplit(" ", 1)[1])
            return v
    except Exception:                                      # noqa: BLE001
        return float("nan")


def counts() -> dict:
    """Both stations' status words and the front's counters, without lcfront's 2 s wait."""
    h = F.health()
    st = {s: (e.get("status") or [0] * 16)[:5] for s, e in h["engines"].items()}
    return {"state": h["state"], "epoch": h["epoch"], "left": h["counters"]["left_lockstep"],
            "differ": h["counters"]["differ"], "st": st, "log": h["log"][-3:]}


def held(c0: dict, c1: dict) -> bool:
    """The lockstep held from c0 to c1: still LOCK in the same epoch, no answers that differed, no new timeouts, input or
    owner mismatches, or lost sends on either station (the status words count since the engine started)."""
    return c1["state"] == "LOCK" and c1["epoch"] == c0["epoch"] and c1["left"] == c0["left"] and \
        c1["differ"] == c0["differ"] and all(c1["st"].get(s, [0] * 5)[:4] == c0["st"].get(s, [0] * 5)[:4]
                                            for s in set(c0["st"]) | set(c1["st"]))


def check(tag: str, c0: dict) -> bool:
    """After one case: did the lockstep hold since c0? Logs the first case after which it did not."""
    time.sleep(1.2)                                        # (the front reads the engines every second)
    c1 = counts()
    ok = held(c0, c1)
    if not ok:
        F.say(f"edge: the lockstep did not hold after '{tag}': {c1['state']}, epoch {c1['epoch']}, status {c1['st']}, "
              f"differ {c1['differ']}, {c1['log']}")
    return ok


def ids(n: int, at: int) -> list:
    """n token ids of real source text, from position `at` of one long tokenized text (prompts without prefix hits)."""
    if "all" not in _IDS:
        rng = random.Random("lcedge")
        text, got = F.long_text(400000, rng), []
        for i in range(0, len(text), 50000):              # (pieces: /tokenize refuses more than the context length)
            r = post(A().url.rstrip("/") + "/tokenize", {"model": F.lcbench.MODEL, "prompt": text[i:i + 50000],
                                                         "add_special_tokens": False}, 120)
            got += [int(x) for x in r["tokens"]]
        _IDS["all"] = got
    t = _IDS["all"]
    if at + n > len(t):
        at = (at * 7919) % max(1, len(t) - n)
    return t[at:at + n]


def comp(prompt, tokens: int, seed: int, temperature: float = 0.0, ignore_eos: bool = True, **body):
    """A streamed /v1/completions request (a prompt of token ids or text)."""
    s = F.Stream(A().url, "", "", tokens, seed, temperature)
    s.path = "/v1/completions"
    s.body = {"model": F.lcbench.MODEL, "prompt": prompt, "max_tokens": tokens, "temperature": temperature, "seed": seed,
              "ignore_eos": ignore_eos, "stream": True,
              "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    s.body.update(body)
    return s


def chat(text: str, tokens: int, seed, temperature=None, **body):
    """A streamed chat request; temperature / seed None: not sent (the server's defaults)."""
    s = F.stream(text, tokens, 0 if seed is None else seed, 0.0 if temperature is None else temperature, False, **body)
    if temperature is None:
        s.body.pop("temperature", None)
        s.body.pop("top_p", None)
    if seed is None:
        s.body.pop("seed", None)
    return s


def run_all(ss: list, secs: float = 600) -> None:
    for t in F.start(*ss):
        t.join(secs)


def text_of(s) -> str:
    return (s.text or "").strip().replace("\n", " ")


# ------------------------------------------------------------------------------------------------------- sampling
SAMPLING = [   # (name, request body fields beyond the chat's, temperature, seed); min_p and logit_bias: vLLM refuses them with
               # speculative decoding inside the stream (phase refusals)
    ("server defaults (temperature 1, top-p 0.95)", {}, None, 0),
    ("temperature 0.6, top-p 0.9", {"top_p": 0.9}, 0.6, 0),
    ("top-k 20", {"top_k": 20}, 1.0, 0),
    ("presence and frequency penalties", {"presence_penalty": 0.5, "frequency_penalty": 0.3}, 1.0, 0),
    ("repetition penalty 1.1", {"repetition_penalty": 1.1}, 1.0, 0),
    ("log-probs, 5 a token", {"logprobs": True, "top_logprobs": 5}, 1.0, 0),
    ("min_tokens 24, stop_token_ids", {"min_tokens": 24, "stop_token_ids": [13]}, 1.0, 0),
    ("bad words", {"bad_words": [" the", " and"]}, 1.0, 0),
    ("allowed token ids", {"allowed_token_ids": list(range(200, 1200))}, 1.0, 0),
    ("max_tokens 1", {"max_tokens": 1}, 1.0, 0),
    ("seed null", {"seed": None}, 1.0, None),
    ("temperature 0 with log-probs", {"logprobs": True, "top_logprobs": 3}, 0.0, 0),
]


def sampling() -> None:
    bad = []
    q = "What is 17 + 25? Answer with the number only."
    for i, (name, extra, temp, seed) in enumerate(SAMPLING):
        if A().sim and (extra is None or "logprobs" in extra):
            continue                                       # (duo/sim's executor makes no log-probs)
        c0 = counts()
        if extra is None:                                  # (whole: streamed, vLLM refuses prompt_logprobs with HTTP 400)
            s = comp("The capital of France is", 16, 41 + i, 0.0, False, prompt_logprobs=2, logprobs=2)
            s.body.update(stream=False)
            s.body.pop("stream_options", None)
            try:
                rep = post(A().url.rstrip("/") + "/v1/completions", s.body, 300)
                s.text = (rep.get("choices") or [{}])[0].get("text") or ""
                s.at = [(time.time(), (rep.get("usage") or {}).get("completion_tokens") or 0)]
            except Exception as ex:                        # noqa: BLE001
                s.err = repr(ex)[:200]
            ok = check(f"sampling: {name}", c0)
            F.say(f"front: sampling: {name}: {s.err or ''}{s.total} tokens, '{text_of(s)[:70]}'"
                  f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
            if s.err or not ok:
                bad.append(name)
            continue
        else:
            body = dict(extra)
            toks = body.pop("max_tokens", 64)
            body.pop("seed", None)                         # (set below: an explicit null)
            s = chat(F.explain(90 + i, 600) if temp != 0.0 else q, toks, 41 + i if seed is not None else None, temp,
                     reasoning_effort="none", **body)
            if "seed" in extra:
                s.body["seed"] = None                      # (an explicit null, as some clients send it)
        s.run()
        ok = check(f"sampling: {name}", c0)
        F.say(f"front: sampling: {name}: {s.err or ''}{s.total} tokens, '{text_of(s)[:70]}'"
              f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
        if s.err or not ok:
            bad.append(name)
        if not ok:
            F.idle(60)
    # six at once, each with other parameters (one verify step runs vLLM's sampler for all of them)
    c0 = counts()
    mix = [chat(F.explain(110 + i, 900), 200, 61 + i, t, reasoning_effort="none", **b) for i, (t, b) in enumerate(
        [(None, {}), (0.6, {"top_p": 0.9}), (1.0, {"top_k": 40}), (0.0, {}),
         (1.0, {"top_p": 0.8} if A().sim else {"logprobs": True, "top_logprobs": 2}), (1.0, {"presence_penalty": 0.4})])]
    mix[0].body.pop("temperature", None)
    mix[0].body.pop("top_p", None)
    run_all(mix)
    ok = check("sampling: six at once", c0)
    F.say(f"front: sampling: six at once: {[x.total for x in mix]} tokens, errors {[x.err for x in mix if x.err]}")
    if not ok or any(x.err for x in mix):
        bad.append("six at once")
    # known answers at temperature 0
    ks = [chat(q, 16, 7, 0.0, reasoning_effort="none"),
          chat(q, 16, 7, 0.0, reasoning_effort="none", **({} if A().sim else {"logprobs": True, "top_logprobs": 2})),
          chat(q, 16, 7, 0.0, reasoning_effort="none", top_k=5)]
    run_all(ks)
    got = [text_of(x)[:20] for x in ks]
    F.say(f"front: sampling: 17 + 25 at temperature 0: {got}")
    if not A().sim and not all("42" in g for g in got):
        bad.append(f"known answers {got}")
    F.RES["sampling"] = {"failed": bad, "health": counts()}
    if bad:
        F.failed(f"sampling: {bad}")
    F.lockstep("sampling", must=False)


# ------------------------------------------------------------------------------------------------------- tools
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                            "unit": {"type": "string", "enum": ["C", "F"]}},
                                                          "required": ["city"]}}},
         {"type": "function", "function": {"name": "add", "description": "Adds two integers.",
                                           "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                                                                                            "b": {"type": "integer"}},
                                                          "required": ["a", "b"]}}}]


def tools() -> None:
    bad = []
    ask = "What is the weather in Paris right now? Use the tools."
    cases = [("auto", {"tool_choice": "auto"}), ("required", {"tool_choice": "required"}),
             ("by name", {"tool_choice": {"type": "function", "function": {"name": "add"}}})]
    calls = {}
    for name, extra in cases:
        c0 = counts()
        s = chat(ask, 300, 5, 0.0, tools=TOOLS, reasoning_effort="none", **extra)
        rep = {}
        try:
            rep = post(A().url.rstrip("/") + "/v1/chat/completions", dict(s.body, stream=False, stream_options=None), 300)
        except Exception as ex:                            # noqa: BLE001
            rep = {"error": repr(ex)[:200]}
        m = ((rep.get("choices") or [{}])[0].get("message") or {})
        calls[name] = [(t.get("function") or {}).get("name") for t in m.get("tool_calls") or []]
        ok = check(f"tools: {name}", c0)
        F.say(f"front: tools: tool_choice {name}: calls {calls[name]} {[(t.get('function') or {}).get('arguments')[:60] for t in m.get('tool_calls') or []]}"
              f" {rep.get('error') or ''}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
        if rep.get("error") or not ok:
            bad.append(name)
        if not ok:
            F.idle(60)
        if name == "auto" and m.get("tool_calls"):
            tc = m["tool_calls"][0]
            msgs = [{"role": "user", "content": ask}, {"role": "assistant", "content": m.get("content") or "", "tool_calls": [tc]},
                    {"role": "tool", "tool_call_id": tc.get("id"), "content": json.dumps({"city": "Paris", "temp_c": 14, "sky": "rain"})}]
            c0 = counts()
            s2 = chat("", 200, 6, 0.0, tools=TOOLS)
            s2.body["messages"] = msgs
            s2.run()
            ok = check("tools: the tool's answer", c0)
            F.say(f"front: tools: the second turn: '{text_of(s2)[:80]}' {s2.err or ''}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
            if s2.err or not ok:
                bad.append("second turn")
    # streamed tool calls, reasoning on, beside a JSON answer with reasoning on
    c0 = counts()
    st = chat(ask, 400, 8, 1.0, tools=TOOLS, tool_choice="required")
    js = chat("Give a name and a number as JSON.", 600, 9, 1.0, response_format=F.SCHEMA)
    run_all([st, js])
    ok = check("tools: streamed, beside JSON with reasoning", c0)
    F.say(f"front: tools: streamed required call: {st.err or ''}{st.total} tokens; JSON with reasoning on: "
          f"'{text_of(js)[:60]}' {js.err or ''}")
    if st.err or js.err or not ok:
        bad.append("streamed")
    F.RES["tools"] = {"calls": calls, "failed": bad}
    if bad:
        F.failed(f"tools: {bad}")
    F.lockstep("tools", must=False)


# ------------------------------------------------------------------------------------------------------- chunks
def chunks() -> None:
    bad = []
    alone = [2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193, 8222, 8255, 16385]
    beside = [4097, 4126, 8197, 12328]
    if A().sim:
        alone, beside = alone[:-1], beside
    for i, n in enumerate(alone):
        c0 = counts()
        s = comp(ids(n, 3000 * i), 8, 100 + i)
        s.run()
        ok = check(f"chunks: a prompt of {n} tokens alone", c0)
        if s.err or not s.at or s.prompt_tokens != n or not ok:
            bad.append(f"{n} alone: {s.err or ''} prompt {s.prompt_tokens}{'' if ok else ', the lockstep did not hold'}")
            if not ok:
                F.idle(60)
    F.say(f"front: chunks: {len(alone)} prompts alone of {alone} tokens: {len(bad)} failed")
    ds = [F.stream(F.explain(130 + i), 6000, 700 + i) for i in range(3)]
    ths = F.start(*ds)
    if not F.wait_tokens(ds, 120):
        bad.append("beside: the answers did not start")
    for i, n in enumerate(beside):
        c0 = counts()
        s = comp(ids(n, 40000 + 3000 * i), 8, 200 + i)
        s.run()
        ok = check(f"chunks: a prompt of {n} tokens beside three answers", c0)
        if s.err or not s.at or s.prompt_tokens != n or not ok:
            bad.append(f"{n} beside: {s.err or ''} prompt {s.prompt_tokens}{'' if ok else ', the lockstep did not hold'}")
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    F.idle(30)
    F.say(f"front: chunks: {len(beside)} prompts of {beside} tokens beside three answers (4,096-row chunks)")
    # a prompt's short tail past 2,048 keys in the same step as another prompt's rows (LC3b's tag 131: the tail's rows are
    # decode-classed rows of a mixed step): 16,384 + r tokens and a 1,500-token prompt sent together while idle; the
    # second is admitted two forwards later, beside the first's last piece of r rows
    F.idle(30)
    for i, r in enumerate((2, 1, 4)):
        c0 = counts()
        pair = [comp(ids(16384 + r, 150000 + 20000 * i), 8, 230 + i), comp(ids(1500, 210000 + 3000 * i), 8, 240 + i)]
        run_all(pair)
        ok = check(f"chunks: a {r}-row tail at 16,384 beside another prompt", c0)
        if not ok or any(x.err or not x.at for x in pair):
            bad.append(f"{r}-row tail beside a prompt{'' if ok else ': the lockstep did not hold'}")
            if not ok:
                F.idle(60)
    F.say(f"front: chunks: prompts of 16,384 + 2 / 1 / 4 tokens each sent together with a 1,500-token one (a short tail past "
          f"2,048 keys beside another prompt's rows): {'held' if not any('tail' in b for b in bad) else 'FAILED'}")
    # six answers whose contexts cross 2,048 tokens at different steps
    c0 = counts()
    lens = [1900, 1960, 2000, 2030, 2040, 2047]
    xs = [comp(ids(n, 60000 + 2500 * i), 300, 300 + i, 1.0) for i, n in enumerate(lens)]
    run_all(xs)
    ok = check("chunks: six answers crossing 2,048 tokens", c0)
    F.say(f"front: chunks: six answers from prompts of {lens} tokens, 300 each: {[x.total for x in xs]} "
          f"{[x.err for x in xs if x.err]}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not ok or any(x.err or x.total < 290 for x in xs):
        bad.append("2,048 crossings")
    F.RES["chunks"] = {"failed": bad}
    if bad:
        F.failed(f"chunks: {bad[:6]}")
    F.lockstep("chunks", must=False)


# ------------------------------------------------------------------------------------------------------- multiturn
def multiturn() -> None:
    bad = []
    base = ids(6000, 90000)
    c0 = counts()
    s = comp(base, 8, 400)
    s.run()
    hits0 = (metric(A().metrics, "prefix_cache_hits_total"), metric(A().metrics_b, "prefix_cache_hits_total"))
    for r in (1, 5, 30, 41, 63):
        s = comp(base[:4992 + r], 8, 401 + r)
        s.run()
        if s.err or not s.at:
            bad.append(f"+{r}: {s.err}")
    hits1 = (metric(A().metrics, "prefix_cache_hits_total"), metric(A().metrics_b, "prefix_cache_hits_total"))
    ok = check("multiturn: the same 4,992 tokens with 1-63 more", c0)
    F.say(f"front: multiturn: a 6,000-token prompt, then its first 4,992 tokens with 1, 5, 30, 41, 63 more: prefix-cache "
          f"hits A +{hits1[0] - hits0[0]:.0f}, B +{hits1[1] - hits0[1]:.0f} tokens{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not ok:
        bad.append("short pieces at 4,992 tokens")
        F.idle(60)
    # a chat over three turns (each turn reads only what is new)
    c0 = counts()
    msgs = [{"role": "user", "content": F.explain(150, 9000)}]
    for turn, ask in enumerate(("Now say it in one sentence.", "And which part is the most fragile?")):
        s = chat("", 160, 410 + turn, 0.0, reasoning_effort="none")
        s.body["messages"] = list(msgs)
        s.run()
        if s.err or not s.at:
            bad.append(f"turn {turn + 1}: {s.err}")
            break
        msgs += [{"role": "assistant", "content": s.text}, {"role": "user", "content": ask}]
    s = chat("", 160, 413, 0.0, reasoning_effort="none")
    s.body["messages"] = msgs
    s.run()
    ok = check("multiturn: a chat over three turns", c0)
    F.say(f"front: multiturn: three turns, the last '{text_of(s)[:70]}'{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not ok or s.err:
        bad.append("three turns")
        F.idle(60)
    # the same prompt twice at once, and two prompts sharing 3,000 tokens with other tails
    c0 = counts()
    p = ids(7000, 110000)
    two = [comp(p, 40, 420, 1.0), comp(p, 40, 421, 1.0), comp(p[:3000] + ids(500, 130000), 40, 422, 1.0),
           comp(p[:3000] + ids(2500, 140000), 40, 423, 1.0)]
    run_all(two)
    ok = check("multiturn: the same prompt twice at once, shared prefixes", c0)
    F.say(f"front: multiturn: the same 7,000-token prompt twice at once and two sharing its first 3,000: "
          f"{[x.total for x in two]} {[x.err for x in two if x.err]}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not ok or any(x.err for x in two):
        bad.append("twice at once")
    F.RES["multiturn"] = {"failed": bad}
    if bad:
        F.failed(f"multiturn: {bad}")
    F.lockstep("multiturn", must=False)


# ------------------------------------------------------------------------------------------------------- churn
def churn() -> None:
    # first three answers at a time of which one ends early by max_tokens: while three decode, each verifies 4 drafts (the
    # table's 4,3,4,...); when vLLM's async scheduler skips the one whose last step reached max_tokens, the step after runs
    # two conversations with the 4 drafts each made for three (2 x 5 rows: no FULL graph for it)
    c0 = counts()
    for k in range(3):
        trio = [F.stream(F.explain(300 + 3 * k + i), m, 920 + 3 * k + i, reasoning_effort="none")
                for i, m in enumerate((400, 400, 100 + 7 * k))]
        run_all(trio)
    ok = check("churn: three answers, one ends early by max_tokens", c0)
    F.say(f"front: churn: three answers at a time, one ending first by max_tokens (two decode on with three's drafts), "
          f"three times{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not ok:
        F.failed("churn: three answers, one ending early by max_tokens: the lockstep did not hold")
        F.idle(60)
    secs = float(os.environ.get("LF_CHURN_S", "60" if A().sim else "120"))
    end, n, errs, lock = time.time() + secs, {}, [], threading.Lock()
    c0 = counts()

    def client(k: int) -> None:
        rng = random.Random(500 + k)
        while time.time() < end:
            m = rng.choice([1, 2, 3, 8, 20, 40, 80, 120])
            s = F.stream(F.explain(rng.randrange(1000), rng.choice([150, 400, 1200])), m, rng.randrange(1 << 30),
                         ignore_eos=rng.random() < 0.7, reasoning_effort="none")
            try:
                s.run()
                if s.err:
                    raise RuntimeError(s.err)
                with lock:
                    n[m] = n.get(m, 0) + 1
            except Exception as ex:                        # noqa: BLE001
                with lock:
                    errs.append(f"{type(ex).__name__}: {str(ex)[:100]}")
            time.sleep(rng.uniform(0, 0.4))
    ths = [threading.Thread(target=client, args=(k,), daemon=True) for k in range(12)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(secs + 300)
    ok = check("churn", c0)
    F.say(f"front: churn {secs:.0f} s: {sum(n.values())} answers by max_tokens {dict(sorted(n.items()))}, {len(errs)} errors"
          f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    F.RES["churn"] = {"answers": n, "errors": errs[:5]}
    if errs:
        F.failed(f"churn: {errs[:3]}")
    if not F.idle(60):
        F.failed("churn: requests still running a minute later")
    F.lockstep("churn", must=False)


# ------------------------------------------------------------------------------------------------------- aborts
def aborts() -> None:
    bad = []
    c0 = counts()
    ds = [F.stream(F.explain(160 + i), 3000, 760 + i) for i in range(6)]
    ths = F.start(*ds)
    F.wait_tokens(ds, 90)
    time.sleep(2)
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    a = F.idle(20)
    ok = check("aborts: six clients leave at once", c0)
    F.say(f"front: aborts: six answers' clients left at once: ended on both engines {a}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not (a and ok):
        bad.append("six at once")
        F.idle(60)
    # one leaves at its answer's last tokens (the abort command and the last token at about the same step)
    c0 = counts()
    for m in (60, 200):
        s = F.stream(F.explain(170 + m), m, 780 + m)
        th = F.start(s)[0]
        t1 = time.time() + 120
        while time.time() < t1 and s.total < m - 2 and s.t_end is None:
            time.sleep(0.002)
        s.leave()
        th.join(30)
    a = F.idle(20)
    ok = check("aborts: a client that leaves at its last tokens", c0)
    F.say(f"front: aborts: clients that left two tokens before their answers' ends: ended {a}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not (a and ok):
        bad.append("at the end")
        F.idle(60)
    # one leaves while its prompt is read beside two answers (4,096-row chunks), twice
    c0 = counts()
    ds = [F.stream(F.explain(180 + i), 3000, 790 + i) for i in range(2)]
    ths = F.start(*ds)
    F.wait_tokens(ds, 90)
    for k, at in enumerate((0.7, 2.5)):
        p = F.stream(F.prompt_of(32768, 20 + k), 8, 5, 0.0)
        tp = F.start(p)
        time.sleep(at)
        p.leave()
        tp[0].join(30)
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    a = F.idle(30)
    ok = check("aborts: clients that leave during their prompts' chunks", c0)
    F.say(f"front: aborts: two prompts' clients left during their chunks beside two answers: ended {a}"
          f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not (a and ok):
        bad.append("during the chunks")
        F.idle(60)
    # nine at once: the ninth waits in the front; its client leaves before it starts; a tenth comes after
    c0 = counts()
    ds = [F.stream(F.explain(190 + i), 400, 800 + i) for i in range(9)]
    ths = F.start(*ds)
    time.sleep(1.5)
    ds[8].leave()
    x = F.stream(F.explain(199), 100, 809)
    tx = F.start(x)
    for t in ths + tx:
        t.join(300)
    a = F.idle(30)
    ok = check("aborts: a ninth request's client leaves while it waits in the front", c0)
    F.say(f"front: aborts: nine at once, the ninth's client left while it waited: {[d.total for d in ds[:8]]}, the tenth "
          f"{x.total} {x.err or ''}; ended {a}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not (a and ok) or x.err or any(d.err for d in ds[:8]):
        bad.append("a ninth waiting")
    F.RES["aborts"] = {"failed": bad}
    if bad:
        F.failed(f"aborts: {bad}")
    F.lockstep("aborts", must=False)


# ------------------------------------------------------------------------------------------------------- stall
def stall() -> None:
    name = A().pause or ""
    if not name or A().sim:
        F.say("front: stall: no container to pause (--pause): skipped")
        return
    c0 = counts()
    ds = [F.stream(F.explain(210 + i), 3000, 830 + i) for i in range(4)]
    ths = F.start(*ds)
    if not F.wait_tokens(ds, 90):
        return F.failed("stall: the answers did not start")
    time.sleep(3)
    got = []
    for ms in (50, 200, 400, 600):
        # (one shell for the pause and its unpause: if this client dies in between, the container is unpaused anyway)
        t0 = time.time()
        p = subprocess.run(["bash", "-c", f"docker pause {name} > /dev/null && sleep {ms / 1e3:.3f}; docker unpause {name} > /dev/null"],
                           capture_output=True, timeout=60)
        got.append((ms, round(1e3 * (time.time() - t0), 0), p.returncode))
        time.sleep(4)
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    F.idle(30)
    ok = check("stall", c0)
    F.say(f"front: stall: engine A's container paused (asked ms, the pause and unpause together ms, rc): {got}"
          f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    F.RES["stall"] = got
    if not ok:
        F.failed(f"stall: the lockstep did not hold ({got})")
    F.lockstep("stall", must=False)


# ------------------------------------------------------------------------------------------------------- wrap
def refused(n: int, threads: int = 16) -> dict:
    """n requests that both engines refuse (max_tokens -5: HTTP 400): each spends one of the front's command numbers."""
    body = {"model": F.lcbench.MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": -5}
    got, lock, left = {}, threading.Lock(), [n]

    def worker():
        while True:
            with lock:
                if left[0] <= 0:
                    return
                left[0] -= 1
            try:
                post(A().url.rstrip("/") + "/v1/chat/completions", body, 60)
                k = "200"
            except urllib.error.HTTPError as ex:
                k = str(ex.code)
            except Exception as ex:                        # noqa: BLE001
                k = type(ex).__name__
            with lock:
                got[k] = got.get(k, 0) + 1
    ths = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(300)
    return got


def reepoch() -> bool:
    """A new epoch (engine A home while idle, a small request: B's receive gives up too; the front's next epoch): the
    admission state anew."""
    if not A().ctl_a or not F.idle(60):
        return False
    e0 = F.health()["epoch"]
    post(A().ctl_a.rstrip("/") + "/home", {}, 10)          # (A only: B, station B, holds half the record store)
    s = F.stream("Say hi.", 2, 1, 0.0, False, reasoning_effort="none")
    s.run()
    t = time.time() + 90
    while time.time() < t:
        h = F.health()
        if h["state"] == "LOCK" and h["epoch"] > e0:
            return True
        time.sleep(0.5)
    return False


def wrap() -> None:
    n = int(os.environ.get("LF_WRAP_N", "300"))
    long_tok = 1500 if A().sim else 2500
    bad = []
    if not F.idle(60):
        return F.failed("wrap: requests still running at the start")
    c0, k0, t0 = counts(), F.health()["commands"], time.time()
    got = refused(n)
    F.say(f"front: wrap: {n} refused requests while idle in {time.time() - t0:.1f} s ({got}); command numbers "
          f"{k0} -> {F.health()['commands']}")
    a = F.stream(F.explain(220), long_tok, 850)
    ta = F.start(a)
    if not F.wait_tokens([a], 90):
        return F.failed("wrap: the answer did not start")
    time.sleep(1)
    bs = [F.stream(F.explain(221 + i), 30, 851 + i, reasoning_effort="none") for i in range(2)]
    run_all(bs)
    ttft = [round(b.first - b.t0, 2) if b.at else None for b in bs]
    late = a.t_end is not None and any(b.first and b.first > a.t_end - 0.3 for b in bs)
    for t in ta:
        t.join(600)
    ok = check("wrap: refused requests while idle", c0)
    F.say(f"front: wrap: two short requests beside the answer after the burst: first tokens after {ttft} s"
          f"{', only once the answer had ended' if late else ''}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if late or any(x is None or x > 8 for x in ttft) or not ok:
        bad.append(f"idle: first tokens after {ttft} s{', after the answer ended' if late else ''}"
                   f"{'' if ok else ', the lockstep did not hold'}")
        F.say(f"front: wrap: a new epoch for the second half: {reepoch()}")
    # (b) while a 32K prompt is read beside two answers: a forward every ~0.5-1.5 s, the burst between two of them
    c0 = counts()
    ds = [F.stream(F.explain(230 + i), 6000, 860 + i) for i in range(2)]
    td = F.start(*ds)
    F.wait_tokens(ds, 90)
    p = F.stream(F.prompt_of(32768, 31), 8, 5, 0.0)
    tp = F.start(p)
    time.sleep(1.0 if A().sim else 2.5)
    k0, t0 = F.health()["commands"], time.time()
    got = refused(int(os.environ.get("LF_WRAP_N2", str(2 * n))))
    F.say(f"front: wrap: refused requests while a 32K prompt is read beside two answers: {got} in {time.time() - t0:.1f} s, "
          f"command numbers {k0} -> {F.health()['commands']}; the prompt {'done' if p.t_end else 'still being read'}")
    tp[0].join(600)
    qs = [F.stream(F.explain(240 + i), 30, 870 + i, reasoning_effort="none") for i in range(2)]
    run_all(qs)
    ttft = [round(x.first - x.t0, 2) if x.at else None for x in qs]
    for d in ds:
        d.leave()
    for t in td:
        t.join(30)
    F.idle(30)
    ok = check("wrap: refused requests during a prompt", c0)
    F.say(f"front: wrap: then two short requests beside the answers: first tokens after {ttft} s"
          f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if any(x is None or x > 8 for x in ttft) or not ok or p.err:
        bad.append(f"busy: first tokens after {ttft} s{'' if ok else ', the lockstep did not hold'} {p.err or ''}")
    F.RES["wrap"] = {"failed": bad}
    if bad:
        F.failed(f"wrap: {bad}")
    F.lockstep("wrap", must=False)


# ------------------------------------------------------------------------------------------------------- rehome
def run_ids(s) -> None:
    """Stream.run for a /v1/completions request with return_token_ids: also the answer's token ids (s.ids)."""
    import http.client
    import urllib.parse
    u = urllib.parse.urlsplit(s.url)
    s.t0, s.ids = time.time(), []
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    try:
        c.connect()
        s.sock = c.sock
        c.request("POST", u.path.rstrip("/") + s.path, body=json.dumps(s.body).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read(300).decode(errors='replace')}")
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            for x in d.get("choices") or []:
                s.text += x.get("text") or ""
                s.ids += [int(t) for t in x.get("token_ids") or []]
                s.finish = x.get("finish_reason") or s.finish
            n = (d.get("usage") or {}).get("completion_tokens")
            if n:
                s.at.append((time.time(), n))
    except Exception as ex:                                # noqa: BLE001
        if not s.left:
            s.err = repr(ex)
    finally:
        c.close()
    s.t_end = time.time()


def rehome() -> None:
    if not A().ctl_a:
        F.say("front: rehome: no control address of engine A (--ctl-a): skipped")
        return
    prompt = ids(1000, 150000)
    d = comp(prompt, 1500 if A().sim else 1200, 900, 0.0, return_token_ids=True)
    th = threading.Thread(target=run_ids, args=(d,), daemon=True)
    th.start()
    if not F.wait_tokens([d], 90):
        return F.failed("rehome: the answer did not start")
    time.sleep(2)
    e0 = F.health()["epoch"]
    post(A().ctl_a.rstrip("/") + "/home", {}, 10)       # (A: the station that may serve alone, --homes A)
    t = time.time() + 60
    while time.time() < t and F.health()["state"] == "LOCK":
        time.sleep(0.2)
    st = F.health()["state"]
    th.join(600)
    t = time.time() + 150
    while time.time() < t:
        h = F.health()
        if h["state"] == "LOCK" and h["epoch"] > e0:
            break
        time.sleep(0.5)
    h = F.health()
    F.say(f"front: rehome: engine A sent home in the middle of an answer: the front went {st}; the answer "
          f"{d.total} tokens ({len(d.ids)} ids) {d.err or ''}; then {h['state']}, epoch {e0} -> {h['epoch']}")
    if h["state"] != "LOCK" or h["epoch"] <= e0:
        return F.failed(f"rehome: no new lockstep epoch ({h['state']}, {h['log'][-2:]})")
    # its continuation, token for token: prompt + answer (+ more), which A has cached further than B
    c0 = counts()
    hits0 = (metric(A().metrics, "prefix_cache_hits_total"), metric(A().metrics_b, "prefix_cache_hits_total"))
    s = comp(prompt + d.ids + ids(40, 160000), 40, 901, 0.0)
    s.run()
    hits1 = (metric(A().metrics, "prefix_cache_hits_total"), metric(A().metrics_b, "prefix_cache_hits_total"))
    ok = check("rehome: the continuation in the new epoch", c0)
    F.say(f"front: rehome: the continuation ({s.prompt_tokens} prompt tokens): prefix-cache hits A +{hits1[0] - hits0[0]:.0f}, "
          f"B +{hits1[1] - hits0[1]:.0f} tokens; '{text_of(s)[:60]}' {s.err or ''}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    F.RES["rehome"] = {"hits": [hits1[0] - hits0[0], hits1[1] - hits0[1]], "held": ok}
    if not ok or s.err:
        F.failed("rehome: the lockstep did not hold in the epoch after the stations served apart")
    F.lockstep("rehome", must=False)


# ------------------------------------------------------------------------------------------------------- seednull
def seednull() -> None:
    c0 = counts()
    ss = [chat(F.explain(260 + i, 900), 200, None, None, reasoning_effort="none") for i in range(3)]
    for s in ss:
        s.body["seed"] = None
    run_all(ss)
    ok = check("seednull", c0)
    F.say(f"front: seednull: three answers with \"seed\": null at the server's sampling: {[s.total for s in ss]} "
          f"{[s.err for s in ss if s.err]}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    if not ok or any(s.err for s in ss):
        F.failed("seednull: the lockstep did not hold")
    F.lockstep("seednull", must=False)


# ------------------------------------------------------------------------------------------------------- long128
def long128() -> None:
    """A 128K prompt beside seven answers (4,096-row chunks, 16 answer steps between two): 32 chunks at long context
    while the answers' rows go on; then one more conversation (eight) while it is still being read."""
    n = 40000 if A().sim else 131072
    c0 = counts()
    ds = [F.stream(F.explain(270 + i), 6000, 880 + i, reasoning_effort="none") for i in range(7)]
    ths = F.start(*ds)
    if not F.wait_tokens(ds, 120):
        return F.failed("long128: the answers did not start")
    p = F.stream(F.prompt_of(n, 41), 16, 5, 0.0)
    tp = F.start(p)
    time.sleep(10)
    e = F.stream(F.explain(280), 200, 890, reasoning_effort="none")
    te = F.start(e)
    tp[0].join(900)
    te[0].join(300)
    rates = [round(d.total / max(1e-9, (d.at[-1][0] - d.first)), 1) if len(d.at) > 1 else 0 for d in ds]
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    F.idle(60)
    ok = check("long128", c0)
    F.say(f"front: long128: a prompt of {p.prompt_tokens} tokens beside seven answers: first token after "
          f"{(p.first - p.t0) if p.at else float('nan'):.1f} s {p.err or ''}; an eighth conversation meanwhile "
          f"{e.total} tokens {e.err or ''}; the answers' tok/s {rates}{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    F.RES["long128"] = {"prompt_tokens": p.prompt_tokens, "ttft_s": (p.first - p.t0) if p.at else None, "held": ok}
    if not ok or p.err or not p.at or e.err:
        F.failed(f"long128: {p.err or e.err or 'the lockstep did not hold'}")
    F.lockstep("long128", must=False)


# ------------------------------------------------------------------------------------------------------- refusals
BAD = [   # (name, request fields): vLLM refuses each inside a stream (HTTP 200, then an error event; duo/sim/badreq.py)
    ("min_p with drafts", {"min_p": 0.05}),
    ("logit_bias with drafts", {"logit_bias": {"13": 5}}),
    ("top_logprobs 30 (most 20)", {"logprobs": True, "top_logprobs": 30}),
    ("an invalid JSON schema", {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "type": "object", "properties": {"a": {"type": "no-such-type"}}}}}}),
    ("stop_token_ids past the vocabulary", {"stop_token_ids": [10 ** 9]}),
    ("allowed_token_ids past the vocabulary", {"allowed_token_ids": [10 ** 9]}),
    ("a whole answer with stop strings and min_p (the front streams it)", {"stop": ["\n\n"], "min_p": 0.05, "stream": False}),
]


def refusals() -> None:
    """Requests that vLLM refuses inside their streams, each beside two running answers, each followed by a plain request:
    the front must spend a refused request's command number (else no later command is ever applied: the plain request
    would wait for ever; 60 s here, and the phase stops at the first that waits)."""
    c0 = counts()
    ds = [F.stream(F.explain(290 + i), 6000, 940 + i, reasoning_effort="none") for i in range(2)]
    ths = F.start(*ds)
    if not F.wait_tokens(ds, 90):
        return F.failed("refusals: the answers did not start")
    got, stuck, late = [], None, []
    for i, (name, extra) in enumerate(BAD):
        body = dict(extra)
        whole = body.pop("stream", True) is False
        s = chat("Say hi.", 8, 30 + i, 1.0, reasoning_effort="none", **body)
        if whole:
            s.body.update(stream=False)
            s.body.pop("stream_options", None)
            try:
                post(A().url.rstrip("/") + "/v1/chat/completions", s.body, 60)
                s.err = "accepted"
            except urllib.error.HTTPError as ex:
                s.err = f"HTTP {ex.code}"
            except Exception as ex:                        # noqa: BLE001
                s.err = repr(ex)[:80]
        else:
            s.run()
        q = chat("Say hello.", 8, 50 + i, 0.0, reasoning_effort="none")
        F.start(q)[0].join(60)
        got.append((name, (s.err or "no error")[:60], round(q.first - q.t0, 2) if q.at else None))
        if not q.at:
            stuck = name
            break
        if q.first - q.t0 > 10:
            late.append(name)
    for d in ds:
        d.leave()
    for t in ths:
        t.join(30)
    adm = {k: (e.get("admit") or {}).get("have") for k, e in F.health()["engines"].items()}
    ok = check("refusals", c0) if stuck is None else False
    F.say(f"front: refusals: (refused request, its error, the next plain request's first token s) {got}; the front's "
          f"commands {F.health()['commands']}, the engines' received {adm}{'' if ok else ' -- FAILED'}")
    F.RES["refusals"] = {"cases": got, "have": adm}
    if stuck is not None:
        F.failed(f"refusals: after '{stuck}' (refused inside its stream) no later request is admitted: its command number "
                 f"never reached the engines")
    elif late:
        F.failed(f"refusals: the next request started more than 10 s later after {late}")
    elif not ok:
        F.failed("refusals: the lockstep did not hold")
    F.lockstep("refusals", must=False)


# ------------------------------------------------------------------------------------------------------- orphans
def dropb() -> None:
    """The front's connections to engine B dropped in the middle of two answers (the front's test hook): B's API server
    ends both requests by itself; in the lockstep they must go on in step on both stations (lsadmit's orphans) until they
    end, A's copies still answering the clients."""
    c0 = counts()
    ds = [F.stream(F.explain(310 + i), 1500 if A().sim else 800, 960 + i, reasoning_effort="none") for i in range(2)]
    ths = F.start(*ds)
    if not F.wait_tokens(ds, 90):
        return F.failed("dropb: the answers did not start")
    time.sleep(2)
    try:
        got = post(A().url.rstrip("/") + "/duo/test/drop", {"station": "B"}, 10)
    except Exception as ex:                                # noqa: BLE001
        return F.failed(f"dropb: the front has no test hook (--test-hooks): {ex!r}")
    time.sleep(3)
    mid = held(c0, counts())
    for t in ths:
        t.join(600)
    q = F.stream("Say hello.", 8, 7, 0.0, False, reasoning_effort="none")
    q.run()
    F.idle(30)
    ok = check("dropb", c0)
    adm = {k: (e.get("admit") or {}) for k, e in F.health()["engines"].items()}
    F.say(f"front: dropb: the front's connections to B dropped ({got}) in the middle of two answers: the lockstep "
          f"{'held' if mid else 'DID NOT HOLD'} 3 s later; the answers {[d.total for d in ds]} {[d.err for d in ds if d.err]}; "
          f"a request after them {'answered' if q.at else 'NOT answered'}; orphans marked "
          f"{ {k: (a.get('counts') or {}).get('orphans') for k, a in adm.items()} }{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    F.RES["dropb"] = {"held": ok, "mid": mid}
    if not (ok and mid) or not q.at or any(d.err for d in ds):
        F.failed("dropb: a request that one engine's API server ended by itself parted the stations")
    F.lockstep("dropb", must=False)


def restart() -> None:
    """The front killed and started again in the middle of four answers (on the word KILLFILE.front, or duo/sim's
    SIM_RESTART_FRONT=secs): 
    both engines' API servers end the requests, each at its own moment; in the lockstep they must go on in step (orphans)
    until the new front ends them all at one numbered command and starts its epoch. Checked: no mismatch or timeout on
    either station, both engines empty, the new front in LOCK, a new request answered."""
    h0 = F.health()
    st0 = {s: (e.get("status") or [0] * 16)[:4] for s, e in h0["engines"].items()}
    ds = [F.stream(F.explain(320 + i), 3000, 970 + i, reasoning_effort="none") for i in range(4)]
    F.start(*ds)
    t0 = time.time()
    if A().killfile:                                       # (the restart on a word: KILLFILE.front, which duo/sim with
        F.wait_tokens(ds, 90)                              # SIM_RESTART_FRONT=file and lc-a.sh watch for)
        time.sleep(5)
        open(A().killfile + ".front", "w").close()
    t = t0 + 120
    gone = False
    while time.time() < t:                                 # the front goes away, comes back, and starts its lockstep
        try:
            h = F.health()
            if gone or any(x[0] >= t0 - 1 and str(x[1]).startswith("on ") for x in h["log"]):
                gone = True
                if h["state"] == "LOCK" and h["in_flight"] == 0:
                    break
        except OSError:
            gone = True
        time.sleep(0.5)
    if not gone:
        return F.say("front: restart: the front was not restarted during the phase (SIM_RESTART_FRONT): skipped")
    time.sleep(2)
    h = F.health()
    st1 = {s: (e.get("status") or [0] * 16)[:4] for s, e in h["engines"].items()}
    adm = {s: (e.get("admit") or {}) for s, e in h["engines"].items()}
    q = F.stream("Say hello.", 8, 8, 0.0, False, reasoning_effort="none")
    q.run()
    same = st0 == st1
    F.say(f"front: restart: the front restarted in the middle of four answers: the new front {h['state']}, epoch "
          f"{h['epoch']}, log {[x[1][:90] for x in h['log'][-3:]]}; the engines' [timeouts, inputs, owners, sends] "
          f"{st0} -> {st1}; ends {[(a.get('counts') or {}).get('ends') for a in adm.values()]}, orphans marked "
          f"{[(a.get('counts') or {}).get('orphans') for a in adm.values()]}, requests {[a.get('requests') for a in adm.values()]}; "
          f"a new request {'answered' if q.at else 'NOT answered'}")
    F.RES["restart"] = {"same": same, "state": h["state"]}
    if not same or h["state"] != "LOCK" or not q.at:
        F.failed("restart: the stations parted (or did not come back to the lockstep) when the front restarted")
    F.lockstep("restart", must=False)


PHASES = {"dropb": dropb, "restart": restart, "refusals": refusals, "long128": long128, "sampling": sampling, "tools": tools, "chunks": chunks, "multiturn": multiturn, "churn": churn,
          "aborts": aborts, "stall": stall, "wrap": wrap, "rehome": rehome, "seednull": seednull}


# ------------------------------------------------------------------------------------------------------- plogprobs
def plogprobs() -> None:
    """Prompt log-probs (a whole /v1/completions answer; streamed, vLLM refuses them with HTTP 400): the head over every
    prompt row, where the lockstep computes each half of the vocabulary on one station. Late in a window: a failure here
    may take the engines down."""
    c0 = counts()
    s = comp("The capital of France is Paris. The capital of Italy is", 8, 61, 0.0, False, prompt_logprobs=2, logprobs=2)
    s.body.update(stream=False)
    s.body.pop("stream_options", None)
    got = None
    try:
        rep = post(A().url.rstrip("/") + "/v1/completions", s.body, 300)
        ch = (rep.get("choices") or [{}])[0]
        got = (ch.get("text"), len(ch.get("prompt_logprobs") or rep.get("prompt_logprobs") or []))
    except Exception as ex:                                # noqa: BLE001
        s.err = repr(ex)[:200]
    ok = check("plogprobs", c0)
    F.say(f"front: plogprobs: prompt log-probs: (text, rows of prompt log-probs) {got} {s.err or ''}"
          f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    F.RES["plogprobs"] = {"got": got, "err": s.err, "held": ok}
    if s.err or not ok:
        F.failed(f"plogprobs: {s.err or 'the lockstep did not hold'}")
    F.lockstep("plogprobs", must=False)


PHASES["plogprobs"] = plogprobs


# ------------------------------------------------------------------------------------------------------- home8
def home8() -> None:
    """Engine A alone (HOME) at several conversations: six answers in the lockstep, then A sent home (POST /home: B's
    receive gives up too, the front splits and closes B's copies); the six go on and end on A alone, from six
    conversations down to one, the drafter at two drafts a conversation (its HOME graphs and few-draft managers: LC3b's
    A died there). Checked: every answer complete, coherent text, the front's next epoch, then four answers in the
    lockstep again. (The wire's count of messages launched while alone, in A's log, should stay 0.)"""
    if not A().ctl_a:
        F.say("front: home8: no control address of engine A (--ctl-a): skipped")
        return
    toks = 1500 if A().sim else 2500
    ds = [F.stream(F.explain(330 + i), toks, 990 + i, reasoning_effort="none") for i in range(6)]
    ths = F.start(*ds)
    if not F.wait_tokens(ds, 120):
        return F.failed("home8: the answers did not start")
    time.sleep(3)
    e0 = F.health()["epoch"]
    post(A().ctl_a.rstrip("/") + "/home", {}, 10)
    t = time.time() + 60
    while time.time() < t and F.health()["state"] == "LOCK":
        time.sleep(0.2)
    st, t_home = F.health()["state"], time.time()
    for th in ths:
        th.join(900)
    alone_s = time.time() - t_home
    t = time.time() + 150
    while time.time() < t:
        h = F.health()
        if h["state"] == "LOCK" and h["epoch"] > e0:
            break
        time.sleep(0.5)
    h = F.health()
    words = [len(text_of(d).split()) for d in ds]
    F.say(f"front: home8: six answers, A sent home in their middle: the front went {st}; the answers {[d.total for d in ds]} "
          f"tokens, {words} words, {[d.err for d in ds if d.err]} ({alone_s:.0f} s on A alone); then {h['state']}, epoch "
          f"{e0} -> {h['epoch']}; texts '{text_of(ds[0])[-60:]}' / '{text_of(ds[5])[-60:]}'")
    bad = [d for d in ds if d.err or d.total < toks - 8]
    if bad:
        F.failed(f"home8: {len(bad)} answers short or failed on A alone ({[(d.total, d.err) for d in bad][:3]})")
    if h["state"] != "LOCK" or h["epoch"] <= e0:
        return F.failed(f"home8: no new lockstep epoch ({h['state']}, {h['log'][-2:]})")
    c0 = counts()
    qs = [F.stream(F.explain(340 + i), 300, 996 + i, reasoning_effort="none") for i in range(4)]
    run_all(qs)
    ok = check("home8: four answers in the next epoch", c0)
    F.say(f"front: home8: then four answers in the lockstep: {[q.total for q in qs]} {[q.err for q in qs if q.err]}"
          f"{'' if ok else ' -- THE LOCKSTEP DID NOT HOLD'}")
    F.RES["home8"] = {"alone_s": alone_s, "totals": [d.total for d in ds], "after": ok}
    if not ok or any(q.err for q in qs):
        F.failed("home8: the lockstep did not hold in the epoch after A served six alone")
    F.lockstep("home8", must=False)


PHASES["home8"] = home8
