"""What one station needs for the direct cable(s), as commands (./duo.sh net prints them for both stations, and runs
them only with --apply after asking). It reads; it changes nothing.

  python3 -I duo/netplan.py --link ADDRESS --peer ADDRESS [--link2 ADDRESS --peer2 ADDRESS]
  python3 -I duo/netplan.py --edge PEER:LOCAL_IP[/PFX]:PEER_IP [--edge ...] [--role A] [--meet-port 18116]
  python3 -I duo/netplan.py --mesh A,B,C [--base 10.10] [--prefix 30] [--meet-port 18116] [--format text|env|yaml]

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


def _parse_role(raw: str) -> int:
    s = (raw or "").strip()
    if len(s) == 1 and "A" <= s <= "H":
        return ord(s) - ord("A")
    raise ValueError(f"role {raw!r}: expected A..H")


def _role_name(rank: int) -> str:
    return chr(ord("A") + rank)


def _parse_edge(raw: str) -> tuple:
    """Parse 'PEER:LOCAL_IP[/PFX]:PEER_IP' -> (peer_rank, peer_name, local_ip, pf, peer_ip, network)."""
    parts = raw.split(":")
    if len(parts) != 3:
        raise ValueError(f"edge {raw!r}: expected PEER:LOCAL_IP[/PFX]:PEER_IP")
    peer_s, local_s, peer_ip_s = (p.strip() for p in parts)
    pr = _parse_role(peer_s)
    if "/" in local_s:
        lip_s, pf_s = local_s.split("/", 1)
        try:
            pf = int(pf_s)
        except ValueError as ex:
            raise ValueError(f"link to {peer_s}: invalid prefix /{pf_s} in {raw!r}") from ex
        if not 1 <= pf <= 30:
            raise ValueError(f"link to {peer_s}: prefix /{pf} out of range 1..30")
    else:
        lip_s, pf = local_s, None
    try:
        lip = ipaddress.IPv4Address(lip_s)
        pip = ipaddress.IPv4Address(peer_ip_s)
    except ValueError as ex:
        raise ValueError(f"link to {peer_s}: {lip_s} / {peer_ip_s} are not IPv4 addresses") from ex
    if lip == pip:
        raise ValueError(f"link to {peer_s}: local and peer addresses are the same ({lip})")
    if pf is None:
        pf = prefix(str(lip), str(pip))
        if pf <= 0:
            raise ValueError(f"link to {peer_s}: {lip} / {pip} do not share a point-to-point subnet")
    net = ipaddress.IPv4Network(f"{lip}/{pf}", strict=False)
    if pip not in net:
        raise ValueError(f"link to {peer_s}: peer {pip} is outside {net}")
    return pr, peer_s, str(lip), pf, str(pip), net


def plan_edges(a) -> int:
    """Per-station full-mesh mode: validate edges, detect subnet/port collisions, emit NM commands and K31_LS_PEERS."""
    if not 1 <= a.meet_port <= 65535 - 7:
        print(f"say PROBLEM --meet-port {a.meet_port}: expected 1..{65535 - 7}")
        return 1
    parsed = []
    seen_peers = set()
    for raw in a.edge:
        try:
            ed = _parse_edge(raw)
        except ValueError as ex:
            print(f"say PROBLEM {ex}")
            return 1
        if ed[0] in seen_peers:
            print(f"say PROBLEM duplicate --edge for peer {ed[1]}")
            return 1
        seen_peers.add(ed[0])
        parsed.append(ed)
    if a.role:
        try:
            me_rank = _parse_role(a.role)
        except ValueError as ex:
            print(f"say PROBLEM --role {ex}")
            return 1
        if me_rank in seen_peers:
            print(f"say PROBLEM link to {a.role}: peer cannot equal this station's own --role {a.role}")
            return 1
    else:
        n_guess = len(seen_peers) + 1
        missing = sorted(set(range(n_guess)) - seen_peers)
        if len(missing) == 1 and max(seen_peers) < n_guess:
            me_rank = missing[0]
        else:
            print("say PROBLEM --role A..H is required when this station's role cannot be inferred from --edge")
            return 1
    me_name = _role_name(me_rank)
    parsed.sort(key=lambda x: x[0])
    # zero subnet overlap between any two edges
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            if parsed[i][5].overlaps(parsed[j][5]):
                print(f"say PROBLEM overlapping subnets: link to {parsed[i][1]} ({parsed[i][5]}) overlaps "
                      f"link to {parsed[j][1]} ({parsed[j][5]})")
                return 1
    # check port collisions among already-configured edges first
    used = {}
    existing = {}
    for pr, peer_s, lip, pf, pip, net in parsed:
        e = rdmaaddr.find(lip, ROOT)
        if e is not None and e.addr == lip:
            nd = e.netdev
            if nd in used:
                print(f"say PROBLEM link to {peer_s}: {lip} shares ConnectX port {nd} with link to {used[nd]}")
                return 1
            used[nd] = peer_s
            existing[pr] = e
    peer_specs = []
    for pr, peer_s, lip, pf, pip, net in parsed:
        name = f"duo-link-{me_name.lower()}-{peer_s.lower()}"
        port = a.meet_port + min(me_rank, pr)
        accepter_ip = pip if me_rank < pr else lip
        e = existing.get(pr)
        if e is not None:
            nd = e.netdev
            print(f"say link to {peer_s}: {lip} is already on {nd} ({e.dev})")
            rc, con = run(["nmcli", "-g", "GENERAL.CONNECTION", "device", "show", nd])
            con = con.strip()
            changes = []
            if int(rd(f"/sys/class/net/{nd}/mtu") or 0) < 9000:
                changes.append("802-3-ethernet.mtu 9000")
            rc, o = run(["ethtool", "-a", nd])
            if rc == 0 and not (re.search(r"^RX:\s*on", o, re.M) and re.search(r"^TX:\s*on", o, re.M)):
                changes.append("ethtool.pause-autoneg off ethtool.pause-rx on ethtool.pause-tx on")
            if not changes:
                print(f"say link to {peer_s}: MTU 9000 and pause frames are on: nothing to change")
            elif con:
                print(f"say link to {peer_s}: its NetworkManager profile '{con}' gets: {'; '.join(changes)}")
                print(f"run nmcli connection modify {shlex.quote(con)} {' '.join(changes)}")
                print(f"run nmcli connection up {shlex.quote(con)}")
            else:
                print(f"say link to {peer_s}: {nd} is not managed by NetworkManager: set {'; '.join(changes)} where its "
                      "address is set (or `ip link set dev IF mtu 9000` and `ethtool -A IF rx on tx on` at each boot)")
            peer_specs.append(f"{peer_s}={accepter_ip}:{port}@{e.dev}:{e.gid}")
            continue
        free = [(dev, nd) for dev, nd in cx_ports() if nd not in used and rd(f"/sys/class/net/{nd}/carrier") == "1"]
        mine = [(dev, nd) for dev, nd in free if not any(x.netdev == nd for x in rdmaaddr.entries(ROOT))]
        if not mine:
            print(f"say PROBLEM link to {peer_s}: no ConnectX port here has a carrier and no address yet: is the cable in? "
                  "(the ports: " + ", ".join(f"{nd} carrier {rd(f'/sys/class/net/{nd}/carrier') or '?'}"
                                             for _, nd in cx_ports()) + ")")
            return 1
        dev, nd = mine[0]
        if nd in used:
            print(f"say PROBLEM link to {peer_s}: ConnectX port {nd} collides with link to {used[nd]}")
            return 1
        used[nd] = peer_s
        print(f"say link to {peer_s}: {lip}/{pf} goes on {nd} ({dev}), MTU 9000, pause frames on, no IPv6, up at every boot")
        print(f"run nmcli connection add type ethernet con-name {name} ifname {nd} ipv4.method manual ipv4.addresses "
              f"{lip}/{pf} ipv4.never-default yes ipv6.method disabled 802-3-ethernet.mtu 9000 ethtool.pause-autoneg off "
              "ethtool.pause-rx on ethtool.pause-tx on connection.autoconnect yes")
        print(f"run nmcli connection up {name}")
        peer_specs.append(f"{peer_s}={accepter_ip}:{port}@{dev}")
    print("say K31_LS_PEERS=" + ",".join(peer_specs))
    return 0


def plan_mesh(a) -> int:
    """Offline full-mesh subnet & K31_LS_PEERS planner (--mesh A,B,C [--base 10.10] [--prefix 30] [--format ...])."""
    raw_roles = [r.strip() for r in a.mesh.split(",") if r.strip()]
    if not 2 <= len(raw_roles) <= 8:
        print(f"say PROBLEM --mesh {a.mesh!r}: expected 2..8 stations (A..H)")
        return 1
    ranks = []
    for r in raw_roles:
        try:
            rk = _parse_role(r)
        except ValueError as ex:
            print(f"say PROBLEM --mesh {ex}")
            return 1
        if rk in ranks:
            print(f"say PROBLEM --mesh {a.mesh!r}: duplicate station {r}")
            return 1
        ranks.append(rk)
    ranks.sort()
    roles = [_role_name(r) for r in ranks]
    base_parts = a.base.split(".")
    if len(base_parts) != 2 or not all(p.isdigit() and 0 <= int(p) <= 255 for p in base_parts):
        print(f"say PROBLEM --base {a.base!r}: expected two IPv4 octets like 10.10")
        return 1
    if not 24 <= a.prefix <= 30:
        print(f"say PROBLEM --prefix {a.prefix}: expected 24..30")
        return 1
    if not 1 <= a.meet_port <= 65535 - 7:
        print(f"say PROBLEM --meet-port {a.meet_port}: expected 1..{65535 - 7}")
        return 1
    base = f"{int(base_parts[0])}.{int(base_parts[1])}"
    edges = []
    by_station = {r: [] for r in roles}
    for idx_i in range(len(ranks)):
        for idx_j in range(idx_i + 1, len(ranks)):
            ri, rj = ranks[idx_i], ranks[idx_j]
            ni, nj = roles[idx_i], roles[idx_j]
            oct3 = (ri + 1) * 10 + (rj + 1)
            net = ipaddress.IPv4Network(f"{base}.{oct3}.0/{a.prefix}", strict=True)
            ip_i = f"{base}.{oct3}.1"
            ip_j = f"{base}.{oct3}.2"
            port = a.meet_port + min(ri, rj)
            edges.append((ni, nj, net, ip_i, ip_j, port))
            by_station[ni].append((rj, nj, ip_i, ip_j, ip_j, port))
            by_station[nj].append((ri, ni, ip_j, ip_i, ip_j, port))
    for r in roles:
        by_station[r].sort(key=lambda x: x[0])
    peers_env = {
        r: ",".join(f"{peer_n}={acc_ip}:{port}" for _, peer_n, _, _, acc_ip, port in by_station[r])
        for r in roles
    }
    if a.format == "text":
        print(f"# full-mesh plan: {len(roles)} stations ({','.join(roles)}), {len(edges)} links "
              f"({base}.XY.0/{a.prefix}, meet port {a.meet_port})")
        for ni, nj, net, ip_i, ip_j, port in edges:
            print(f"{ni}-{nj}  {net}  {ni}={ip_i}/{a.prefix}  {nj}={ip_j}/{a.prefix}  port={port}")
        print()
        for r in roles:
            print(f"station {r}: K31_LS_PEERS={peers_env[r]}")
            edge_flags = " ".join(f"--edge {pn}:{lip}/{a.prefix}:{pip}" for _, pn, lip, pip, _, _ in by_station[r])
            print(f"  netplan.py --role {r} --meet-port {a.meet_port} {edge_flags}")
    elif a.format == "env":
        print(f"# full-mesh link block ({','.join(roles)}; {base}.XY.0/{a.prefix}, meet port {a.meet_port})")
        print(f"K31_LS_RANKS={len(roles)}")
        print(f"MEET_PORT={a.meet_port}")
        for ni, nj, _, ip_i, ip_j, _ in edges:
            print(f"LINK_{ni}_{nj}={ip_i}")
            print(f"LINK_{nj}_{ni}={ip_j}")
        print()
        for r in roles:
            print(f"# Station {r}: K31_LS={r} K31_LS_PEERS={peers_env[r]}")
            print(f"K31_LS_PEERS_{r}={peers_env[r]}")
    elif a.format == "yaml":
        for k, r in enumerate(roles):
            if k:
                print("---")
            print(f"# Station {r} (/etc/netplan/60-derpk31-mesh.yaml)")
            print("# Pause frames (not natively in netplan v2; enable on each ConnectX interface at boot):")
            print("#   sudo ethtool -A <IFACE> autoneg off rx on tx on")
            print(f"# K31_LS_PEERS={peers_env[r]}")
            print("network:")
            print("  version: 2")
            print("  ethernets:")
            for _, pn, lip, _, _, _ in by_station[r]:
                print(f"    <IFACE_{r}_{pn}>:")
                print(f"      addresses: [{lip}/{a.prefix}]")
                print("      mtu: 9000")
                print("      link-local: []")
    return 0


def main(argv) -> int:
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--link", default="")
    ap.add_argument("--peer", default="")
    ap.add_argument("--link2", default="")
    ap.add_argument("--peer2", default="")
    ap.add_argument("--edge", action="append", default=[], help="PEER:LOCAL_IP[/PFX]:PEER_IP (repeat for N > 2 mesh)")
    ap.add_argument("--role", default="", help="this station's role A..H (for --edge)")
    ap.add_argument("--meet-port", type=int, default=18116, help="base TCP rendezvous port (default 18116)")
    ap.add_argument("--mesh", default="", help="offline full-mesh planner: comma-separated roles (e.g. A,B,C)")
    ap.add_argument("--base", default="10.10", help="first two IPv4 octets for --mesh (default 10.10)")
    ap.add_argument("--prefix", type=int, default=30, help="subnet prefix length for --mesh (24..30, default 30)")
    ap.add_argument("--format", choices=("text", "env", "yaml"), default="text", help="output format for --mesh")
    a = ap.parse_args(argv)
    ROOT = os.environ.get("DUO_SYSROOT", "/")
    if a.mesh:
        if a.edge or a.link or a.peer or a.link2 or a.peer2:
            ap.error("--mesh cannot be combined with --edge or --link/--peer")
        return plan_mesh(a)
    if a.edge:
        if a.link or a.peer or a.link2 or a.peer2:
            ap.error("--edge cannot be combined with --link/--peer")
        return plan_edges(a)
    if not a.link or not a.peer:
        ap.error("the following arguments are required: --link, --peer (or use --edge / --mesh)")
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
