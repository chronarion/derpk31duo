"""What one station needs for the direct cable(s), as commands (./duo.sh net prints them for both stations, and runs
them only with --apply after asking). It reads; it changes nothing.

  python3 -I duo/netplan.py --link ADDRESS --peer ADDRESS [--link2 ADDRESS --peer2 ADDRESS]

For each cable: the ConnectX-8 port that gets the address (the one that has it already, or else the next port with a
carrier), a NetworkManager profile with the address, MTU 9000 and pause frames on, or the changes an existing setup
still needs. Output lines: "say TEXT" (an explanation) and "run COMMAND" (a command for this station, as root).
DUO_SYSROOT and PATH as in hostcheck.py (the tests' fake hosts).
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdmaaddr  # noqa: E402

ROOT = os.environ.get("DUO_SYSROOT", "/")


def rd(path: str) -> str:
    try:
        with open(os.path.join(ROOT, path.lstrip("/"))) as f:
            return f.read().strip()
    except OSError:
        return ""


def run(cmd: list) -> tuple:
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        return r.returncode, r.stdout.decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return 127, ""


def cx_ports() -> list:
    """(RDMA device, interface) of every RDMA port, by device name."""
    out = []
    ib = os.path.join(ROOT, "sys/class/infiniband")
    for dev in sorted(os.listdir(ib)) if os.path.isdir(ib) else []:
        nets = os.path.join(ib, dev, "device", "net")
        for nd in sorted(os.listdir(nets)) if os.path.isdir(nets) else []:
            out.append((dev, nd))
    return out


def prefix(a: str, b: str) -> int:
    """The longest prefix (at most /30) that holds both addresses."""
    x, y = int(ipaddress.IPv4Address(a)), int(ipaddress.IPv4Address(b))
    n = 30
    while n > 0 and (x >> (32 - n)) != (y >> (32 - n)):
        n -= 1
    return n


def main(argv) -> int:
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--link", required=True)
    ap.add_argument("--peer", required=True)
    ap.add_argument("--link2", default="")
    ap.add_argument("--peer2", default="")
    a = ap.parse_args(argv)
    ROOT = os.environ.get("DUO_SYSROOT", "/")
    used = set()
    cables = [(1, a.link, a.peer)] + ([(2, a.link2, a.peer2)] if a.link2 else [])
    for n, link, peer in cables:
        try:
            pf = prefix(link, peer)
        except ValueError:
            print(f"say PROBLEM cable {n}: {link} / {peer} are not IPv4 addresses")
            return 1
        name = f"duo-cable{n}"
        e = rdmaaddr.find(link, ROOT)
        if e is not None and e.addr == link:
            nd = e.netdev
            used.add(nd)
            print(f"say cable {n}: {link} is already on {nd} ({e.dev})")
            rc, con = run(["nmcli", "-g", "GENERAL.CONNECTION", "device", "show", nd])
            con = con.strip()
            changes = []
            if int(rd(f"/sys/class/net/{nd}/mtu") or 0) < 9000:
                changes.append("802-3-ethernet.mtu 9000")
            rc, o = run(["ethtool", "-a", nd])
            if rc == 0 and not (re.search(r"^RX:\s*on", o, re.M) and re.search(r"^TX:\s*on", o, re.M)):
                changes.append("ethtool.pause-autoneg off ethtool.pause-rx on ethtool.pause-tx on")
            if not changes:
                print(f"say cable {n}: MTU 9000 and pause frames are on: nothing to change")
            elif con:
                print(f"say cable {n}: its NetworkManager profile '{con}' gets: {'; '.join(changes)}")
                print(f"run nmcli connection modify {shlex.quote(con)} {' '.join(changes)}")
                print(f"run nmcli connection up {shlex.quote(con)}")
            else:
                print(f"say cable {n}: {nd} is not managed by NetworkManager: set {'; '.join(changes)} where its "
                      "address is set (or `ip link set dev IF mtu 9000` and `ethtool -A IF rx on tx on` at each boot)")
            continue
        free = [(dev, nd) for dev, nd in cx_ports() if nd not in used and rd(f"/sys/class/net/{nd}/carrier") == "1"]
        mine = [(dev, nd) for dev, nd in free if not any(x.netdev == nd for x in rdmaaddr.entries(ROOT))]
        if not mine:
            print(f"say PROBLEM cable {n}: no ConnectX port here has a carrier and no address yet: is the cable in? "
                  "(the ports: " + ", ".join(f"{nd} carrier {rd(f'/sys/class/net/{nd}/carrier') or '?'}"
                                             for _, nd in cx_ports()) + ")")
            return 1
        dev, nd = mine[0]
        used.add(nd)
        print(f"say cable {n}: {link}/{pf} goes on {nd} ({dev}, the {'first' if n == 1 else 'next'} ConnectX port "
              "with a carrier), MTU 9000, pause frames on, no IPv6, up at every boot")
        print(f"run nmcli connection add type ethernet con-name {name} ifname {nd} ipv4.method manual ipv4.addresses "
              f"{link}/{pf} ipv4.never-default yes ipv6.method disabled 802-3-ethernet.mtu 9000 ethtool.pause-autoneg off "
              "ethtool.pause-rx on ethtool.pause-tx on connection.autoconnect yes")
        print(f"run nmcli connection up {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
