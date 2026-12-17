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
    roles = sorted(h.get("engines") or ("A", "B"))
    two = len(roles) == 2

    def name(s: str) -> str:
        return "this station" if s == me else ("the other station" if two else f"station {s}")
    if state == "LOCK":
        if two:
            lead = "serving, both stations as one" if h["ready"] else "both stations are up; their first requests compile kernels"
        else:
            lead = f"serving, all {len(roles)} stations as one" if h["ready"] else f"all {len(roles)} stations are up; their first requests compile kernels"
    elif state == "START":
        lead = "starting: waiting for both engines" if two else f"starting: waiting for all {len(roles)} engines"
    elif state == "HOMES":
        lead = ("serving, the two stations apart for a moment (they join again once no request runs)" if two else
                f"serving, all {len(roles)} stations apart for a moment (they join again once no request runs)")
    elif state.startswith("HOMES-"):
        lead = f"serving, stations {state.split('-', 1)[1]} apart: {', '.join(h['down'])} down"
    elif state.startswith("SOLO"):
        lead = (f"serving, {name(state[-1])} alone: the other one is down (./duo.sh restart brings both back)" if two else
                f"serving, {name(state.split('-', 1)[1])} alone: {', '.join(h['down'])} down")
    else:
        lead = "both stations are down (./duo.sh restart)" if two else "all stations are down"
    print(f"{lead}; {url}")
    print(f"  requests     {c['requests']} so far, {h['in_flight']} running, {c['failed']} failed")
    print(f"  agreement    {c['same']} answers alike on {'both' if two else 'all'} stations, {c['differ']} not; left the lockstep "
          f"{c['left_lockstep']} times")
    for s in sorted(roles, key=lambda x: (x != me, x)):
        e = h["engines"].get(s) or {}
        t = e.get("tally")                       # (the words in the lockstep / after this station left it: duomode.py)
        v = t["lockstep"] if t else (e.get("status") or []) + [0] * 5
        after = sum(t["after_leaving"][:4]) if t else 0
        other = "the other station's" if two else "peers'"
        print(f"  {name(s):<18} " + ("down" if s in h["down"] else f"up; {e.get('seq', 0)} steps together, {v[0]} "
                                     f"messages lost, {v[1]} inputs unlike {other}"
                                     + (f"; after {'the other station' if two else 'a peer'} left: {after} (expected)" if after else "")))
    for t, text in h["log"][-3:]:
        print(f"  {time.strftime('%H:%M:%S', time.localtime(t))}     {text}")


if __name__ == "__main__":
    main()
