"""B's clocks on A's, from the armed clock pings (Duo.ping: run in bursts around each K31_DUO_DUMP) and the stamps
both sides keep per request seq; then every request's times on A's clock.

The GPU timers and the host clocks disagree by seconds and drift apart by tens of ppm (station A, 12-09: GPU - host
-7.11 s, +20 ppm), so only GPU stamps are compared across stations, and B's host clock is mapped through the pings.
A's stamps (the dump's "stamps" from "first" on): [0] request sent (doorbells rung), [1] the shared rows' wait ended,
[2] the main stream at the join, [3] the fold's wait (ns; bit 63: a miss), or for a ping its header's doorbell; on
A's GPU timer. B's b-stamps-N[-S].npy (bsvc.py --engine): seq, the dispatcher saw the header (B's host
CLOCK_REALTIME), then B's GPU timer: [0] request 1 seen by the graph, [1] peer answer sent, [2] shared answer sent,
[3] request 2 seen.

An armed ping's request lands while B's kernel waits for it, and A's wait runs from before its answer lands, so:
B saw - A sent = theta + transit, A saw - B sent = -theta + transit back; theta (B's GPU timer - A's) = half the
difference, per burst on the quarter with the shortest round trips, interpolated linearly between bursts. B's host
clock: the ping's header landed (B's GPU time) = B saw the request - (A's request doorbell - A's header doorbell);
B's dispatcher saw it at its host time: host - GPU on B, per burst on the lowest quarter (the poll adds lag).
   python3 -I clockmap.py --a A.json --b b-stamps-1-1.npy [--same-station]
--same-station (A and B on one GPU: one timer, theta is 0): every ping and every request must be in causal order on
that timer (A's header doorbell <= A's request doorbell <= B saw it <= B answered <= A saw the answer; A sent <= B saw
<= B answered): this checks the plumbing (seqs, columns, units). The offset itself is printed, not judged: two
processes time-slice one GPU, so a ping waits for context switches (round trips of about 200 us) and a burst's offset
can be off by a time slice; its precision shows only between two stations (round trips of about 12 us).
Plain Python (the hosts have no numpy): the .npy files are read directly."""
import argparse
import ast
import json
import statistics
import struct

MISS = 1 << 63
WAITED_US = 4.0      # main "waited" at the join past this: the stamp kernel and the wait kernel alone are ~2 us apart


def _npy(path: str) -> list:
    """Rows of a 2-D little-endian int64 .npy file."""
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path}: not a .npy file")
        major = f.read(2)[0]
        hl = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
        hdr = ast.literal_eval(f.read(hl).decode("latin1"))
        if hdr["descr"] != "<i8" or hdr["fortran_order"] or len(hdr["shape"]) != 2:
            raise ValueError(f"{path}: {hdr} (expected a 2-D <i8 array)")
        n, cols = hdr["shape"]
        data = struct.unpack(f"<{n * cols}q", f.read(8 * n * cols))
    return [data[i * cols:(i + 1) * cols] for i in range(n)]


def _q(v: list, f: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round(f * (len(v) - 1)))))]


def load_a(path: str) -> dict:
    """seq -> A's 4 stamps, the ping bursts (lists of seqs) and the dump's counters."""
    d = json.load(open(path))
    rows = {d["first"] + i: [int(v) for v in r] for i, r in enumerate(d["stamps"])}
    bursts = d.get("ping_bursts") or ([d["pings"]] if d.get("pings") else [])
    return {"rows": rows, "bursts": [[int(s) for s in b] for b in bursts if b], "dump": d}


def load_b(path: str) -> dict:
    """seq -> [B saw (host ns), B's 4 GPU stamps]."""
    return {int(r[0]): [int(v) for v in r[1:]] for r in _npy(path)}


def _burst(a: dict, b: dict, seqs: list, keep: float) -> dict:
    pts, hosts = [], []
    for s in seqs:
        ra, rb = a["rows"].get(s), b.get(s)
        if ra is None or rb is None or not (ra[0] and ra[1] and rb[1] and rb[3]):
            continue
        fwd = rb[1] - ra[0]                  # B's kernel saw the request - A sent it
        ret = ra[1] - rb[3]                  # A saw the answer - B sent it
        pts.append(((fwd - ret) / 2.0, fwd + ret, ra[0]))
        if ra[3] and rb[0]:                  # B's host saw the header; it landed at B saw - (A's two doorbells' gap)
            hosts.append(rb[0] - (rb[1] - (ra[0] - ra[3])))
    if not pts:
        return {}
    pts.sort(key=lambda p: p[1])
    n = max(1, min(len(pts), int(round(len(pts) * keep)), max(3, len(pts) // 4)))
    best = pts[:n]
    th = [p[0] for p in best]
    hosts.sort()
    return {"t": statistics.median(p[2] for p in pts), "theta": statistics.median(th), "n": len(pts), "used": n,
            "theta_spread_us": (max(th) - min(th)) / 1e3, "rtt_min_us": pts[0][1] / 1e3,
            "rtt_p50_us": statistics.median(p[1] for p in pts) / 1e3,
            "host": statistics.median(hosts[:max(1, len(hosts) // 4)]) if hosts else None}


def clock(a: dict, b: dict, keep: float = 0.25) -> dict:
    """theta(t) and B's host - GPU offset(t), t on A's clock: per burst, linear between the first and last bursts."""
    bs = [x for x in (_burst(a, b, s, keep) for s in a["bursts"]) if x]
    if not bs:
        return {"bursts": []}
    f, l_ = bs[0], bs[-1]
    span = l_["t"] - f["t"]
    drift = (l_["theta"] - f["theta"]) / span if span > 0 else 0.0
    hdrift = ((l_["host"] - f["host"]) / span) if span > 0 and f["host"] is not None and l_["host"] is not None else 0.0
    # the requests the map covers: between the first and last bursts (50 ms margins); with one burst, 150 ms around
    # it (the GPU timers drift a few ppm: 4.3 between the two stations, G4)
    pad = 50e6 if len(bs) > 1 else 150e6
    return {"bursts": bs, "drift_ppm": drift * 1e6, "host_drift_ppm": hdrift * 1e6, "t0": f["t"], "theta0": f["theta"],
            "drift": drift, "host0": f["host"], "hdrift": hdrift, "t_lo": f["t"] - pad, "t_hi": l_["t"] + pad}


def theta_at(c: dict, t: float) -> float:
    return c["theta0"] + c["drift"] * (t - c["t0"])


def host_at(c: dict, t: float):
    return None if c["host0"] is None else c["host0"] + c["hdrift"] * (t - c["t0"])


def calls(a: dict, b: dict, c: dict) -> dict:
    """The requests both sides stamped (pings left out) on A's clock, us: hop1 (A sent -> B's host saw the header),
    D (-> B's graph saw request 1), both (A sent -> B's graph saw it: no host clock), B's shared / peer compute (its
    graph saw request 1 -> answer sent), request 2 seen after request 1, B sent the shared rows -> main at the join
    (positive: before the join, the transit still to come), main's wait at the join, the fold's wait."""
    pings = {s for bb in a["bursts"] for s in bb}
    out = {k: [] for k in ("hop1", "d", "d_shared_calls", "d_wing_calls", "hop1_d", "b_shared", "b_peer", "b_req2",
                           "shared_sent_to_join", "peer_sent_to_join", "join_wait", "fold_wait", "sent_to_join",
                           "req2_after_req1", "req2_transit", "peer_back", "fold_start_after_req1",
                           "b_req2_to_peer")}
    misses = 0
    for s, ra in a["rows"].items():
        rb = b.get(s)
        if s in pings or rb is None or not ra[0] or not c["t_lo"] <= ra[0] <= c["t_hi"]:
            continue
        saw, g0, g1, g2, g3 = rb[:5]
        a4 = ra[4] if len(ra) > 4 else 0                 # request 2 sent (8-column builds)
        a5 = ra[5] if len(ra) > 5 else 0                 # the fold began
        th = theta_at(c, ra[0])
        ho = host_at(c, ra[0])
        if g0:
            out["hop1_d"].append((g0 - th - ra[0]) / 1e3)
            if saw and ho is not None:
                out["hop1"].append((saw - ho - th - ra[0]) / 1e3)
                d_ = (g0 - (saw - ho)) / 1e3
                out["d"].append(d_)
                out["d_wing_calls" if (g1 or g3) else "d_shared_calls"].append(d_)
            if g2:
                out["b_shared"].append((g2 - g0) / 1e3)
            if g1:
                out["b_peer"].append((g1 - g0) / 1e3)
            if g3:
                out["b_req2"].append((g3 - g0) / 1e3)
        if ra[2] and ra[1] and abs(ra[1] - ra[2]) < 10_000_000:
            out["join_wait"].append((ra[1] - ra[2]) / 1e3)
            out["sent_to_join"].append((ra[2] - ra[0]) / 1e3)
            if g2:
                out["shared_sent_to_join"].append((ra[2] - (g2 - th)) / 1e3)
            if g1:
                out["peer_sent_to_join"].append((ra[2] - (g1 - th)) / 1e3)
        if ra[3]:
            if ra[3] & MISS:
                misses += 1
            out["fold_wait"].append((ra[3] & (MISS - 1)) / 1e3)
        if a4:
            out["req2_after_req1"].append((a4 - ra[0]) / 1e3)
            if g3:
                out["req2_transit"].append((g3 - th - a4) / 1e3)     # B's graph waits for it: g3 is its arrival
        if g3 and g1:
            out["b_req2_to_peer"].append((g1 - g3) / 1e3)
        if a5:
            out["fold_start_after_req1"].append((a5 - ra[0]) / 1e3)
            w_ = ra[3] & (MISS - 1)
            # the fold waited for them (> 2 us: its own first loads take up to ~1 us): its end is the rows' landing.
            # (G4B's summary used > 0.5 us and counted calls whose fold began long after the rows had landed)
            if g1 and w_ > 2000 and not ra[3] & MISS:
                out["peer_back"].append((a5 + w_ - (g1 - th)) / 1e3)

    def q(v):
        if not v:
            return None
        return {"n": len(v), "p10": round(_q(v, 0.1), 2), "p50": round(float(statistics.median(v)), 2),
                "p90": round(_q(v, 0.9), 2), "p99": round(_q(v, 0.99), 2)}
    rep = {k: q(v) for k, v in out.items()}
    jw = out["join_wait"]
    rep["main_waited_share"] = (sum(x > WAITED_US for x in jw) / len(jw)) if jw else None
    rep["fold_misses"] = misses
    return rep


def report(a_path: str, b_path: str) -> dict:
    a, b = load_a(a_path), load_b(b_path)
    c = clock(a, b)
    rep = {"clock": {k: v for k, v in c.items() if k in ("bursts", "drift_ppm", "host_drift_ppm")}}
    if c["bursts"]:
        rep["calls"] = calls(a, b, c)
    return rep


def causal(a: dict, b: dict) -> dict:
    """One GPU (one timer): the pings' and the requests' stamps in causal order; counts of checked and out of order."""
    pings = {s for bb in a["bursts"] for s in bb}
    n_p = bad_p = n_c = bad_c = missing = 0
    for s in sorted(pings):
        ra, rb = a["rows"].get(s), b.get(s)
        if ra is None or rb is None:
            missing += 1
            continue
        n_p += 1
        bad_p += int(not (0 < ra[3] <= ra[0] <= rb[1] <= rb[3] <= ra[1]))
    for s, ra in a["rows"].items():
        rb = b.get(s)
        if s in pings or rb is None or not ra[0]:
            continue
        n_c += 1
        bad_c += int(not (ra[0] <= rb[1] and (not rb[3] or rb[1] <= rb[3]) and (not rb[2] or rb[1] <= rb[2])))
    return {"pings": n_p, "pings_out_of_order": bad_p, "pings_missing": missing, "calls": n_c,
            "calls_out_of_order": bad_c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--same-station", action="store_true")
    x = ap.parse_args()
    rep = report(x.a, x.b)
    if x.same_station:
        rep["causal"] = cz = causal(load_a(x.a), load_b(x.b))
    print(json.dumps(rep, indent=1))
    if x.same_station:
        bs = rep["clock"]["bursts"]
        good = bool(bs) and cz["pings"] > 0 and not cz["pings_missing"] and not cz["pings_out_of_order"] \
            and cz["calls"] > 0 and not cz["calls_out_of_order"]
        th = ", ".join(f"{p['theta'] / 1e3:+.2f} us (round trip min {p['rtt_min_us']:.0f} us)" for p in bs)
        print(f"{'PASS' if good else 'FAIL'}  one GPU's timer: {cz['pings']} pings ({cz['pings_missing']} without B's "
              f"stamps) and {cz['calls']} requests, {cz['pings_out_of_order']} / {cz['calls_out_of_order']} out of "
              f"causal order; offset per burst (time-sliced, not judged) {th or 'none'}")
        print("CLOCK MAP: " + ("ALL PASS" if good else "FAILED"))
        raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
