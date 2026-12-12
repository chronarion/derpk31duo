"""Which RDMA port carries an IPv4 address: the ConnectX port, its RoCE v2 GID index and its network interface, read
from sysfs and /proc/net/route (no root, no tools; inside a container with the host's network too).

  python3 -I duo/rdmaaddr.py ADDRESS     "DEVICE PORT GID NETDEV ADDRESS" of the RoCE v2 entry for ADDRESS: this
                                         station's own address, or the other station's (then the local port whose
                                         interface routes to it); nothing and exit status 1 if there is none
  python3 -I duo/rdmaaddr.py --list      every RoCE v2 IPv4 entry here: DEVICE PORT GID NETDEV ADDRESS STATE
  python3 -I duo/rdmaaddr.py --pick      one address of this station on an active RDMA port (the lowest), for tests
                                         that only need some address on the cable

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


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 2
    if argv[0] == "--list":
        for e in entries():
            print(e.dev, e.port, e.gid, e.netdev or "-", e.addr, "ACTIVE" if e.active else "DOWN")
        return 0
    e = pick() if argv[0] == "--pick" else find(argv[0])
    if e is None:
        return 1
    print(e.dev, e.port, e.gid, e.netdev or "-", e.addr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
