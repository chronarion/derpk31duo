"""duo.sh status: the front's /duo/health (stdin, JSON) in a few plain lines. ROLE: this station (A or B); URL: the
service's address."""
import json
import os
import sys
import time


def main() -> None:
    h = json.load(sys.stdin)
    me, url = os.environ.get("ROLE", "A"), os.environ.get("URL", "")
    state, c = h["state"], h["counters"]

    def name(s: str) -> str:
        return "this station" if s == me else "the other station"
    if state == "LOCK":
        lead = "serving, both stations as one" if h["ready"] else "both stations are up; their first requests compile kernels"
    elif state == "START":
        lead = "starting: waiting for both engines"
    elif state == "HOMES":
        lead = "serving, the two stations apart for a moment (they join again once no request runs)"
    elif state.startswith("SOLO"):
        lead = f"serving, {name(state[-1])} alone: the other one is down (./duo.sh restart brings both back)"
    else:
        lead = "both stations are down (./duo.sh restart)"
    print(f"{lead}; {url}")
    print(f"  requests     {c['requests']} so far, {h['in_flight']} running, {c['failed']} failed")
    print(f"  agreement    {c['same']} answers alike on both stations, {c['differ']} not; left the lockstep "
          f"{c['left_lockstep']} times")
    for s in sorted("AB", key=lambda x: x != me):
        e = h["engines"].get(s) or {}
        t = e.get("tally")                       # (the words in the lockstep / after this station left it: duomode.py)
        v = t["lockstep"] if t else (e.get("status") or []) + [0] * 5
        after = sum(t["after_leaving"][:4]) if t else 0
        print(f"  {name(s):<18} " + ("down" if s in h["down"] else f"up; {e.get('seq', 0)} steps together, {v[0]} "
                                     f"messages lost, {v[1]} inputs unlike the other station's"
                                     + (f"; after the other station left: {after} (expected)" if after else "")))
    for t, text in h["log"][-3:]:
        print(f"  {time.strftime('%H:%M:%S', time.localtime(t))}     {text}")


if __name__ == "__main__":
    main()
