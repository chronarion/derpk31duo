"""The between-forwards gate's requests (duo/win/bw1.sh, docs/between-streams.md): one engine whose residency is frozen
(K31_RES_HOLD), so that a repeated request repeats its tokens, with the between-forwards flags switched between requests by
the runtime flags' file (the engine started with them on).
   python3 -I bwreq.py same URL FLAGS_FILE OUT.json     the same requests with the flags off / on / off / on: greedy,
                                                        and sampled with a seed (top-p 1 and 0.95); their texts must agree
   python3 -I bwreq.py long URL FLAGS_FILE OUT.json     past 2,048 tokens of context (where the DSA layers start to select):
                                                        the same requests with no flag, with each, with both, with none
   python3 -I bwreq.py jitter URL FLAGS_FILE OUT.json   the same requests, without and with the flags, while the host pauses
                                                        at random between launches (K31_JITTER; the engine started with
                                                        K31_CRUMBS=1): the same tokens
   python3 -I bwreq.py mixed URL                        with the flags on: three conversations at once and a ~6K-token
                                                        prompt among them; every one must finish
   python3 -I bwreq.py flags FLAGS_FILE on|off|prep|ctx [NAME=VALUE ...]     only write the flags' file
   python3 -I bwreq.py decode URL TOKENS                one decode request (top-p 1, ignore_eos); prints tokens per s"""
import json
import os
import sys
import threading
import time
import urllib.request

ARMS = {"on": {"K31_PREP_SIDE": "1", "K31_DRAFT_CTX_EARLY": "2"}, "off": {"K31_PREP_SIDE": "0", "K31_DRAFT_CTX_EARLY": "0"},
        "prep": {"K31_PREP_SIDE": "1", "K31_DRAFT_CTX_EARLY": "0"}, "ctx": {"K31_PREP_SIDE": "0", "K31_DRAFT_CTX_EARLY": "2"}}


def flags(path: str, arm: str, **more) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"K31_CRUMBS": "0", "K31_RES_HOLD": "1", **ARMS[arm], **more}, f)
    os.replace(tmp, path)
    time.sleep(0.3)


def chat(url: str, text: str, n: int, **kw) -> dict:
    body = {"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": text}], "max_tokens": n, "return_token_ids": True,
            **kw}
    rq = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=900) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return {"text": (m.get("reasoning_content") or m.get("reasoning") or "") + "\n===\n" + (m.get("content") or ""),
            "ids": d["choices"][0].get("token_ids"), "prompt": d["usage"]["prompt_tokens"],
            "tokens": d["usage"]["completion_tokens"], "s": time.time() - t0}


ARTICLE = ("Write a detailed encyclopedia article about the history of %s, from its origins to the present day. Cover "
           "every major figure and discovery. Do not summarize.")
CASES = {
    "greedy": (ARTICLE % "astronomy", 400, dict(temperature=0)),
    "code": ("Write a Python module with a red-black tree: insert, delete, search, iteration, and tests.", 400,
             dict(temperature=0)),
    "sampled": (ARTICLE % "navigation", 400, dict(temperature=1.0, top_p=1.0, seed=1234, ignore_eos=True)),
    "nucleus": (ARTICLE % "music", 400, dict(temperature=1.0, top_p=0.95, seed=77, ignore_eos=True)),
}


def same(url, path, out) -> int:
    for name, (text, n, kw) in CASES.items():           # (a prompt's first run fills the prefix cache: not compared)
        chat(url, text, 16, **kw)
    runs = []
    for k, on in enumerate((False, True, False, True, True, False)):
        flags(path, "on" if on else "off")
        r = {name: chat(url, text, n, **kw) for name, (text, n, kw) in CASES.items()}
        runs.append({"on": on, **r})
        print(f"run {k} ({'on' if on else 'off'}): " + ", ".join(
            f"{name} {v['tokens']} tokens in {v['s']:.1f} s" for name, v in r.items()), flush=True)
    json.dump(runs, open(out, "w"))
    bad = 0
    for name in CASES:
        off = [r[name]["text"] for r in runs if not r["on"]]
        on = [r[name]["text"] for r in runs if r["on"]]
        control = all(t == off[0] for t in off)
        ok = all(t == off[0] for t in on) and control and runs[0][name]["tokens"] > 50
        bad += not ok
        first = [next((i for i, (a, b) in enumerate(zip(t, off[0])) if a != b), -1) if t != off[0] else None for t in off + on]
        print(f"{'PASS' if ok else 'FAIL'} {name}: three runs with the flags = three without"
              + ("" if control else " (the runs WITHOUT differ among themselves: no verdict)")
              + ("" if ok else f" (first differing character per run, off then on: {first})"), flush=True)
    return bad


LIST = "\n".join(f"Entry {i}: the {w} measured {i * 37 % 911} units on day {i % 365}." for i in range(90) for w in ("station", "ferry"))
LONG = {
    "greedy": (ARTICLE % "astronomy", 2700, dict(temperature=0, ignore_eos=True)),
    "sampled": (ARTICLE % "navigation", 2700, dict(temperature=1.0, top_p=1.0, seed=1234, ignore_eos=True)),
    "prompt": (LIST + "\n\nDescribe this list in detail, entry by entry.", 600, dict(temperature=0, ignore_eos=True)),
}


def long(url, path, out) -> int:
    """Every case in five arms: no flag, each alone, both, no flag again. The tokens must be the first arm's."""
    for name, (text, n, kw) in LONG.items():            # (a prompt's first run fills the prefix cache: not compared)
        chat(url, text, 16, **kw)
    runs = []
    for arm in ("off", "prep", "ctx", "on", "off"):
        flags(path, arm)
        r = {name: chat(url, text, n, **kw) for name, (text, n, kw) in LONG.items()}
        runs.append({"arm": arm, **r})
        print(f"{arm}: " + ", ".join(f"{name} {v['prompt']} + {v['tokens']} tokens in {v['s']:.1f} s" for name, v in r.items()),
              flush=True)
        json.dump(runs, open(out, "w"))
    bad = 0
    for name in LONG:
        ref = runs[0][name]
        unit = "token" if ref["ids"] else "character"
        a = ref["ids"] or ref["text"]
        for r in runs[1:]:
            b = r[name]["ids"] or r[name]["text"]
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            ok = a == b and ref["prompt"] + ref["tokens"] > 2400
            control = r is runs[-1]
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'} {name}, {'the control (no flag, again)' if control else r['arm']}: "
                  + (f"the {len(a)} {unit}s of no flag" if a == b else f"parts from no flag at {unit} {i} of {len(a)} "
                     f"(the context: {ref['prompt']} tokens more)"), flush=True)
    return bad


JITTER = {
    "greedy": (ARTICLE % "astronomy", 300, dict(temperature=0, ignore_eos=True)),
    "sampled": (ARTICLE % "navigation", 300, dict(temperature=1.0, top_p=1.0, seed=1234, ignore_eos=True)),
    "prompt": (LIST + "\n\nDescribe this list in detail, entry by entry.", 500, dict(temperature=0, ignore_eos=True)),
}


def jitter(url, path, out) -> int:
    for name, (text, n, kw) in JITTER.items():
        chat(url, text, 16, **kw)
    ref, rows, bad = None, [], 0
    for arm, j in (("off", ""), ("on", "0.01,3"), ("on", "0.003,30"), ("off", "0.003,30"), ("on", "0.1,0.5"), ("on", "0.003,30"),
                   ("prep", "0.003,30"), ("ctx", "0.003,30"), ("off", "")):
        more = {"K31_CRUMBS": "1", "K31_JITTER": j} if j else {}
        flags(path, arm, **more)
        r = {name: chat(url, text, n, **kw) for name, (text, n, kw) in JITTER.items()}
        rows.append({"arm": arm, "jitter": j, **r})
        json.dump(rows, open(out, "w"))
        ref = ref or r
        diff = [name for name in r if (r[name]["ids"] or r[name]["text"]) != (ref[name]["ids"] or ref[name]["text"])]
        bad += bool(diff)
        print(f"{'FAIL' if diff else 'PASS'} flags {arm}, pauses {j or 'none'}: " + ", ".join(
            f"{name} {v['tokens']} tokens in {v['s']:.1f} s" for name, v in r.items()) +
            (f"; other tokens than without: {diff}" if diff else "; the same tokens"), flush=True)
    flags(path, "on")
    return bad


def mixed(url) -> int:
    doc = " ".join(f"Entry {i}: the {w} measured {i * 37 % 911} units on day {i % 365}." for i in range(400)
                   for w in ("station", "ferry"))
    got = {}

    def go(name, *a, **kw):
        try:
            got[name] = chat(url, *a, **kw)
        except Exception as e:                           # noqa: BLE001
            got[name] = {"error": repr(e)}
    ts = []
    for i, t in enumerate(("chemistry", "medicine", "architecture")):
        ts.append(threading.Thread(target=go, args=(f"decode {i}", ARTICLE % t, 500),
                                   kwargs=dict(temperature=1.0, top_p=0.95, seed=i, ignore_eos=True)))
        ts[-1].start()
        time.sleep(1.5)
    ts.append(threading.Thread(target=go, args=("prompt", doc + "\n\nIn one sentence: what is this list about?", 200),
                               kwargs=dict(temperature=0)))
    ts[-1].start()
    for t in ts:
        t.join()
    bad = 0
    for name, r in sorted(got.items()):
        ok = r.get("tokens", 0) >= (500 if name.startswith("decode") else 20)
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {r.get('error') or ''} {r.get('tokens')} tokens in {r.get('s', 0):.1f} s; "
              f"ends '{r.get('text', '')[-60:]!r}'", flush=True)
    return bad


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "flags":
        flags(sys.argv[2], sys.argv[3], **dict(kv.split("=", 1) for kv in sys.argv[4:]))
    elif cmd == "jitter":
        sys.exit(1 if jitter(sys.argv[2].rstrip("/"), sys.argv[3], sys.argv[4]) else 0)
    elif cmd == "long":
        sys.exit(1 if long(sys.argv[2].rstrip("/"), sys.argv[3], sys.argv[4]) else 0)
    elif cmd == "same":
        sys.exit(1 if same(sys.argv[2].rstrip("/"), sys.argv[3], sys.argv[4]) else 0)
    elif cmd == "mixed":
        sys.exit(1 if mixed(sys.argv[2].rstrip("/")) else 0)
    elif cmd == "decode":
        r_ = chat(sys.argv[2].rstrip("/"), ARTICLE % "mathematics", int(sys.argv[3]), temperature=1.0, top_p=1.0, ignore_eos=True)
        print(f"{r_['tokens']} tokens in {r_['s']:.1f} s ({r_['tokens'] / r_['s']:.1f} tok/s)")
