"""Which RDMA port carries an IPv4 address: the ConnectX port, its RoCE v2 GID index and its network interface, read
from sysfs and /proc/net/route (no root, no tools; inside a container with the host's network too).

  python3 -I duo/rdmaaddr.py ADDRESS     "DEVICE PORT GID NETDEV ADDRESS" of the RoCE v2 entry for ADDRESS: this
                                         station's own address, or the other station's (then the local port whose
                                         interface routes to it); nothing and exit status 1 if there is none
  python3 -I duo/rdmaaddr.py --list      every RoCE v2 IPv4 entry here: DEVICE PORT GID NETDEV ADDRESS STATE
  python3 -I duo/rdmaaddr.py --pick      one address of this station on an active RDMA port (the lowest), for tests
                                         that only need some address on the cable
  python3 -I duo/rdmaaddr.py --check-peers SPEC
                                         verify a K31_LS_PEERS string against this host's active RoCE v2 ports

DUO_SYSROOT (default /) is put in front of /sys and /proc: the tests point it at fake trees.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import struct
import sys
from typing import NamedTuple

ROOT = os.environ.get("DUO_SYSROOT", "/")
V4MAPPED = "0000:0000:0000:0000:0000:ffff:"


class Entry(NamedTuple):
    dev: str          # mlx5_1
    port: int         # 1
    gid: int          # the GID table's index of the RoCE v2 entry
    netdev: str       # the network interface of that entry
    addr: str         # its IPv4 address
    active: bool      # the port's state is ACTIVE


def _p(root: str, path: str) -> str:
    return os.path.join(root, path.lstrip("/"))


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def _ls(path: str) -> list:
    try:
        return os.listdir(path)
    except OSError:
        return []


def _key(s: str):
    return (int(s), s) if s.isdigit() else (1 << 30, s)


def entries(root: str = "") -> list:
    """Every RoCE v2 GID entry that holds an IPv4 address, by device, port and index."""
    root = root or ROOT
    out = []
    ib = _p(root, "/sys/class/infiniband")
    for dev in sorted(_ls(ib)):
        for port in sorted(_ls(os.path.join(ib, dev, "ports")), key=_key):
            if not port.isdigit():
                continue
            pd = os.path.join(ib, dev, "ports", port)
            active = "ACTIVE" in _read(os.path.join(pd, "state"))
            for g in sorted(_ls(os.path.join(pd, "gids")), key=_key):
                if not g.isdigit():
                    continue
                v = _read(os.path.join(pd, "gids", g))
                if not v.startswith(V4MAPPED):
                    continue
                if "v2" not in _read(os.path.join(pd, "gid_attrs", "types", g)):
                    continue
                try:
                    hi, lo = v[len(V4MAPPED):].split(":")
                    addr = str(ipaddress.IPv4Address((int(hi, 16) << 16) | int(lo, 16)))
                except ValueError:
                    continue
                nd = _read(os.path.join(pd, "gid_attrs", "ndevs", g))
                out.append(Entry(dev, int(port), int(g), nd, addr, active))
    return out


def routes(root: str = "") -> list:
    """IPv4 routes of the main table: (interface, network, prefix length), from /proc/net/route."""
    root = root or ROOT
    out = []
    try:
        with open(_p(root, "/proc/net/route")) as f:
            next(f, None)
            for line in f:
                p = line.split()
                if len(p) < 8:
                    continue
                try:
                    dest = socket.inet_ntoa(struct.pack("<I", int(p[1], 16)))
                    mask = socket.inet_ntoa(struct.pack("<I", int(p[7], 16)))
                    net = ipaddress.IPv4Network(f"{dest}/{mask}", strict=False)
                except (ValueError, OSError):
                    continue
                out.append((p[0], net))
    except OSError:
        pass
    return out


def find(addr: str, root: str = ""):
    """The RoCE v2 entry for `addr`: this station's own address, or else the local port whose interface has the most
    specific route to it (the other station's address on the direct cable). None if neither."""
    es = entries(root)
    for e in es:
        if e.addr == addr:
            return e
    try:
        a = ipaddress.IPv4Address(addr)
    except ValueError:
        return None
    best = None
    for nd, net in routes(root):
        if a in net and net.prefixlen > 0 and (best is None or net.prefixlen > best[1].prefixlen):
            if any(e.netdev == nd for e in es):
                best = (nd, net)
    if best is None:
        return None
    mine = [e for e in es if e.netdev == best[0]]
    inside = [e for e in mine if ipaddress.IPv4Address(e.addr) in best[1]]
    return (inside or mine)[0]


def pick(root: str = ""):
    """Some address of this station on an active RDMA port (the lowest), or None."""
    es = sorted((e for e in entries(root) if e.active), key=lambda e: ipaddress.IPv4Address(e.addr))
    return es[0] if es else None


def here_addr() -> str:
    """pick()'s address, for tests started without one; exits with a plain message if there is none."""
    e = pick()
    if e is None:
        raise SystemExit("no address on an active RDMA (RoCE v2) port here: give this station's cable address")
    return e.addr


def _parse_peer_item(item: str) -> dict:
    """Parse one K31_LS_PEERS entry 'RANK=host:port[@dev[:gid]]' into a dict."""
    if "=" not in item:
        raise ValueError(f"expected RANK=host:port[@dev[:gid]], got {item!r}")
    r_str, ep = item.split("=", 1)
    r_str = r_str.strip()
    if r_str.isdigit():
        rank = int(r_str)
    elif len(r_str) == 1 and "A" <= r_str <= "H":
        rank = ord(r_str) - ord("A")
    else:
        raise ValueError(f"invalid peer rank {r_str!r} (expected A..H or 0..7)")
    if not 0 <= rank < 8:
        raise ValueError(f"peer rank {r_str!r} out of range 0..7")
    peer = chr(ord("A") + rank)
    ep = ep.strip()
    dev_s, gid_i = "", -1
    if "@" in ep:
        hp, dg = ep.split("@", 1)
        if not dg:
            raise ValueError(f"empty @dev in {item!r}")
        if ":" in dg:
            dev_s, gid_s = dg.rsplit(":", 1)
            if not dev_s:
                raise ValueError(f"empty @dev in {item!r}")
            try:
                gid_i = int(gid_s)
            except ValueError as ex:
                raise ValueError(f"invalid GID index {gid_s!r} in {item!r}") from ex
            if gid_i < 0:
                raise ValueError(f"negative GID index {gid_i} in {item!r}")
        else:
            dev_s = dg
    else:
        hp = ep
    if ":" not in hp:
        raise ValueError(f"expected host:port in {item!r}")
    host, port_s = hp.rsplit(":", 1)
    try:
        port = int(port_s)
    except ValueError as ex:
        raise ValueError(f"invalid port {port_s!r} in {item!r}") from ex
    if not host or not 1 <= port <= 65535:
        raise ValueError(f"invalid host:port in {item!r}")
    return {"rank": rank, "peer": peer, "host": host, "port": port, "dev": dev_s, "gid": gid_i}


def resolve_peers(spec: str, root: str = "") -> list:
    """Parse a K31_LS_PEERS string and verify each entry's @dev[:gid] (or routed RDMA port) exists and is active RoCE v2.
    Returns a list of structured dicts: {rank, peer, host, port, dev, gid, entry, ok, error}."""
    raw = (spec or "").strip()
    if not raw:
        return [{"rank": -1, "peer": "", "host": "", "port": 0, "dev": "", "gid": -1,
                 "entry": None, "ok": False, "error": "empty K31_LS_PEERS"}]
    items = [x.strip() for x in raw.split(",") if x.strip()]
    if not items:
        return [{"rank": -1, "peer": "", "host": "", "port": 0, "dev": "", "gid": -1,
                 "entry": None, "ok": False, "error": "empty K31_LS_PEERS"}]
    es = entries(root)
    seen = set()
    out = []
    for item in items:
        try:
            p = _parse_peer_item(item)
        except ValueError as ex:
            out.append({"rank": -1, "peer": "", "host": "", "port": 0, "dev": "", "gid": -1,
                        "entry": None, "ok": False, "error": str(ex)})
            continue
        if p["rank"] in seen:
            out.append({**p, "entry": None, "ok": False, "error": f"duplicate peer rank {p['peer']}"})
            continue
        seen.add(p["rank"])
        dev_s, gid_i, host = p["dev"], p["gid"], p["host"]
        if dev_s and gid_i >= 0:
            m = [e for e in es if e.dev == dev_s and e.gid == gid_i]
            if not m:
                out.append({**p, "entry": None, "ok": False, "error": f"no RoCE v2 IPv4 entry for {dev_s}:{gid_i}"})
            elif not m[0].active:
                out.append({**p, "entry": m[0], "ok": False, "error": f"{dev_s}:{gid_i} ({m[0].netdev or '-'}) is DOWN"})
            else:
                out.append({**p, "entry": m[0], "ok": True, "error": ""})
        elif dev_s:
            m = [e for e in es if e.dev == dev_s]
            if not m:
                out.append({**p, "entry": None, "ok": False, "error": f"no RoCE v2 IPv4 entry for device {dev_s}"})
            else:
                routed = find(host, root)
                if routed is not None and routed.dev == dev_s:
                    e = routed
                else:
                    act = [x for x in m if x.active]
                    e = act[0] if act else m[0]
                if not e.active:
                    out.append({**p, "entry": e, "ok": False, "error": f"{dev_s} ({e.netdev or '-'}) is DOWN"})
                else:
                    out.append({**p, "entry": e, "ok": True, "error": ""})
        else:
            e = find(host, root)
            if e is None:
                out.append({**p, "entry": None, "ok": False, "error": f"no RDMA (RoCE v2) port routes to {host}"})
            elif not e.active:
                out.append({**p, "entry": e, "ok": False, "error": f"{e.dev}:{e.gid} ({e.netdev or '-'}) for {host} is DOWN"})
            else:
                out.append({**p, "entry": e, "ok": True, "error": ""})
    return out


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 2
    if argv[0] == "--list":
        for e in entries():
            print(e.dev, e.port, e.gid, e.netdev or "-", e.addr, "ACTIVE" if e.active else "DOWN")
        return 0
    if argv[0] == "--check-peers":
        if len(argv) != 2:
            print("usage: rdmaaddr.py --check-peers SPEC", file=sys.stderr)
            return 2
        res = resolve_peers(argv[1])
        ok = bool(res) and all(r["ok"] for r in res)
        for r in res:
            if r["ok"]:
                e = r["entry"]
                print(f"ok {r['peer']} {r['host']}:{r['port']} {e.dev} {e.port} {e.gid} {e.netdev or '-'} {e.addr} ACTIVE")
            else:
                ep = f"{r['host']}:{r['port']}" if r["host"] else "-"
                print(f"PROBLEM {r['peer'] or '-'} {ep} {r['error']}")
        return 0 if ok else 1
    e = pick() if argv[0] == "--pick" else find(argv[0])
    if e is None:
        return 1
    print(e.dev, e.port, e.gid, e.netdev or "-", e.addr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
