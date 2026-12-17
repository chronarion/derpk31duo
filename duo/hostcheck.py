"""Machine checks of one DGX Station for derpk31duo: what would stop the pair or make it slower, each in one plain
sentence with the fix. It only reads; it changes nothing on the host.

  python3 -I duo/hostcheck.py full  [--link A --peer B] [--link2 A --peer2 B] [--config FILE]
  python3 -I duo/hostcheck.py full  [--edge PEER:LOCAL:PEER ...] [--peers-env SPEC] [--config FILE]
  python3 -I duo/hostcheck.py quick [the same]

full: every check, for `./duo.sh check` (a few seconds; it runs nvidia-smi, ethtool, ibv_devinfo, docker, timedatectl
and ping, and reads a few records from the model drive unless an engine runs). quick: the ones that read files only
(sysfs, /proc, /etc, the store's directory) and nvidia-smi once, for an engine's start (well under a second).
Every line starts with ok, note, warn or PROBLEM (a PROBLEM stops ./duo.sh up; a warn is slower but works); then come
"fact KEY VALUE" lines that duo.sh compares between the two stations.

DUO_SYSROOT (default /) is put in front of every file it reads (/sys, /proc, /etc, /var, /usr/lib): the tests point it
at fake trees of a stock host and of a tuned one; the programs are found on PATH (the tests put stand-ins there).
DUO_PAGESIZE overrides the page size (tests).
"""
from __future__ import annotations

import argparse
import glob
import ipaddress
import mmap
import os
import random
import re
import shlex
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdmaaddr  # noqa: E402

ROOT = os.environ.get("DUO_SYSROOT", "/")
CONTEXT = ""        # CONTEXT (1M: conversations of up to 1,048,576 tokens), from the environment or config.env (main)
SHELF = ""          # SHELF_GB (the lo2 shelf: auto, a number of GiB, 0: off; unset: the default), from the environment
                    # or config.env
PIECE = ""          # K31_PROMPT_PIECE (8192, or 16384: no shelf by default), from the environment or config.env
OUT: list = []                                  # (level, text)
FACTS: dict = {}

# what the numbers in the messages come from: the stations' cable with and without Data Direct (docs/operations.md)
DD_TEXT = ("the cable then carries about 227 Gb/s instead of about 390, and each message across it takes about 2 "
           "microseconds longer")
DD_FIX = ("to turn it on: `sudo apt install doca-basic-userspace` (NVIDIA's rdma-core, 54 or newer, and rdma_topo), "
          "`sudo rdma_topo write-grub-acs`, a reboot, then `sudo rdma_topo check` (docs/operations.md, \"The direct "
          "path\")")


def say(level: str, text: str) -> None:
    OUT.append((level, text))


def fact(k: str, v) -> None:
    FACTS[k] = str(v).replace(" ", "_") if v is not None and v != "" else "-"


def P(path: str) -> str:
    return os.path.join(ROOT, path.lstrip("/"))


def rd(path: str) -> str:
    try:
        with open(P(path), errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def ls(path: str) -> list:
    try:
        return sorted(os.listdir(P(path)))
    except OSError:
        return []


def run(cmd: list, timeout: float = 5.0) -> tuple:
    """(exit status, output) of a program; (127, '') if it is not there, (124, '') if it took too long."""
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                           stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout.decode(errors="replace")
    except FileNotFoundError:
        for d in ("/usr/sbin", "/sbin"):                # (a PATH without the system folders: ethtool lives there)
            if ROOT in ("", "/") and os.path.exists(os.path.join(d, cmd[0])):
                return run([os.path.join(d, cmd[0])] + list(cmd[1:]), timeout)
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""
    except OSError as ex:
        return 126, str(ex)


# --------------------------------------------------------------------------------------------- the cable
def check_cable(link: str, peer: str, name: str, key: str, full: bool) -> None:
    """One cable: the local address on a ConnectX port, the port up at 400 Gb/s, MTU 9000, RoCE MTU 4096, pause
    frames on, the other station answering with 9,000-byte frames."""
    e = rdmaaddr.find(link, ROOT)
    if e is None or e.addr != link:
        say("PROBLEM", f"{name}: no RDMA (RoCE v2) port here has the address {link}. Give the ConnectX-8 port with the "
                       f"cable that address (`./duo.sh net` prints how), or correct it in pair.env")
        return
    nd = e.netdev
    fact(f"{key}_dev", f"{e.dev}/{e.port}/gid{e.gid}/{nd}")
    say("ok", f"{name}: {link} is on {nd} (RDMA device {e.dev}, port {e.port}, RoCE v2 GID index {e.gid})")
    port = f"/sys/class/infiniband/{e.dev}/ports/{e.port}"
    if not e.active:
        say("PROBLEM", f"{name}: the port {nd} is down ({rd(port + '/state') or 'state unknown'}): is the cable in, "
                       f"on both stations?")
        return
    rate = rd(port + "/rate")
    m = re.match(r"(\d+)", rate)
    gbs = int(m.group(1)) if m else 0
    fact(f"{key}_gbs", gbs)
    if gbs and gbs < 400:
        say("warn", f"{name}: the port runs at {gbs} Gb/s instead of 400: every message across takes longer. Use a "
                    f"400 Gb/s QSFP cable between the two ConnectX-8 ports, without a switch")
    mtu = int(rd(f"/sys/class/net/{nd}/mtu") or 0)
    fact(f"{key}_mtu", mtu)
    if mtu and mtu < 9000:
        say("warn", f"{name}: {nd} has MTU {mtu}: RoCE then sends packets of 1,024 or 2,048 bytes instead of 4,096, "
                    f"slower for the large messages of prompts. Set MTU 9000 on both ends (`./duo.sh net`)")
    if full:
        rc, o = run(["ibv_devinfo", "-d", e.dev, "-i", str(e.port)])
        m = re.search(r"active_mtu:\s*(\d+)", o)
        if m:
            fact(f"{key}_roce_mtu", m.group(1))
            if int(m.group(1)) < 4096:
                say("warn", f"{name}: RoCE runs with {m.group(1)}-byte packets (4,096 is best): set MTU 9000 on "
                            f"{nd} on both stations")
        rc, o = run(["ethtool", "-a", nd])
        if rc == 0 and o:
            rx = re.search(r"^RX:\s*(\w+)", o, re.M)
            tx = re.search(r"^TX:\s*(\w+)", o, re.M)
            on = bool(rx and tx and rx.group(1) == "on" and tx.group(1) == "on")
            fact(f"{key}_pause", "on" if on else "off")
            if not on:
                say("warn", f"{name}: flow control (pause frames) is off on {nd}: under load the link drops packets "
                            f"and RoCE resends them, which makes some steps much slower. `sudo ethtool -A {nd} rx on "
                            f"tx on` on both stations (`./duo.sh net` makes it permanent)")
        elif rc == 127:
            say("note", f"{name}: ethtool is not installed: flow control (pause frames) not checked")
        rc, _ = run(["ping", "-c", "1", "-W", "1", "-M", "do", "-s", "8972", peer], timeout=4)
        if rc == 0:
            say("ok", f"{name}: the other station answers on {peer} with 9,000-byte frames")
        elif run(["ping", "-c", "1", "-W", "1", peer], timeout=4)[0] == 0:
            say("warn", f"{name}: {peer} answers, but not to 9,000-byte frames: set MTU 9000 on both ends of the cable")
        else:
            say("PROBLEM", f"{name}: {peer} does not answer: is the cable in, and is the address set on both "
                           f"stations? (pair.env: the other station's address)")


def _edge_prefix(a: str, b: str) -> int:
    x, y = int(ipaddress.IPv4Address(a)), int(ipaddress.IPv4Address(b))
    n = 30
    while n > 0 and (x >> (32 - n)) != (y >> (32 - n)):
        n -= 1
    return n


def _parse_edge(raw: str) -> tuple:
    """Parse 'PEER:LOCAL_IP[/PFX]:PEER_IP' -> (rank, peer, local_ip, peer_ip, network)."""
    parts = raw.split(":")
    if len(parts) != 3:
        raise ValueError(f"edge {raw!r}: expected PEER:LOCAL_IP[/PFX]:PEER_IP")
    peer_s, local_s, peer_ip_s = (p.strip() for p in parts)
    if len(peer_s) != 1 or not ("A" <= peer_s <= "H"):
        raise ValueError(f"edge {raw!r}: invalid peer role {peer_s!r} (expected A..H)")
    rank = ord(peer_s) - ord("A")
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
        pf = _edge_prefix(str(lip), str(pip))
        if pf <= 0:
            raise ValueError(f"link to {peer_s}: {lip} / {pip} do not share a point-to-point subnet")
    net = ipaddress.IPv4Network(f"{lip}/{pf}", strict=False)
    if pip not in net:
        raise ValueError(f"link to {peer_s}: peer {pip} is outside {net}")
    return rank, peer_s, str(lip), str(pip), net


def check_edges(raw_edges: list, peers_env: str, full: bool) -> None:
    """Full-mesh cable checks: per-edge check_cable, non-overlapping subnets, distinct ConnectX ports, K31_LS_PEERS."""
    parsed = []
    seen_peers = set()
    for raw in raw_edges:
        try:
            ed = _parse_edge(raw)
        except ValueError as ex:
            say("PROBLEM", str(ex))
            continue
        if ed[1] in seen_peers:
            say("PROBLEM", f"duplicate --edge for peer {ed[1]}")
            continue
        seen_peers.add(ed[1])
        parsed.append(ed)
    parsed.sort(key=lambda x: x[0])
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            if parsed[i][4].overlaps(parsed[j][4]):
                say("PROBLEM", f"links to {parsed[i][1]} ({parsed[i][4]}) and {parsed[j][1]} ({parsed[j][4]}) "
                               "have overlapping subnets: each peer cable needs its own non-overlapping subnet")
    for _, peer, local_ip, peer_ip, _ in parsed:
        check_cable(local_ip, peer_ip, f"link to {peer}", f"edge_{peer}", full)
    resolved = []
    for _, peer, local_ip, _, _ in parsed:
        e = rdmaaddr.find(local_ip, ROOT)
        if e is not None and e.addr == local_ip:
            resolved.append((peer, local_ip, e))
    if len(resolved) >= 2:
        by_port = {}
        shared = []
        for peer, local_ip, e in resolved:
            key = (e.dev, e.port)
            if key in by_port:
                prev_peer, prev_ip = by_port[key]
                if prev_ip != local_ip:
                    shared.append((prev_peer, peer, e.dev, e.port, e.netdev))
            else:
                by_port[key] = (peer, local_ip)
        if shared:
            for p1, p2, dev, port, nd in shared:
                say("warn", f"links to {p1} and {p2} share ConnectX port {dev}/{port} ({nd}): a full mesh runs best "
                            "with one dedicated ConnectX port per peer")
        elif len(resolved) == len(parsed) and len(by_port) == len(resolved):
            desc = ", ".join(f"{p}={e.dev}/{e.port}" for p, _, e in resolved)
            say("ok", f"all {len(resolved)} peer links use distinct ConnectX ports ({desc})")
    if peers_env:
        res = rdmaaddr.resolve_peers(peers_env, ROOT)
        edge_by_peer = {peer: (local_ip, peer_ip) for _, peer, local_ip, peer_ip, _ in parsed}
        bad_env = False
        for r in res:
            if not r["ok"]:
                say("PROBLEM", f"K31_LS_PEERS ({r['peer'] or '-'}): {r['error']}")
                bad_env = True
        env_peers = {r["peer"] for r in res if r["peer"]}
        if env_peers != set(edge_by_peer):
            say("PROBLEM", f"K31_LS_PEERS peers {sorted(env_peers)} do not match --edge peers {sorted(edge_by_peer)}")
            bad_env = True
        for r in res:
            p = r["peer"]
            if p not in edge_by_peer:
                continue
            local_ip, peer_ip = edge_by_peer[p]
            if r["host"] not in (local_ip, peer_ip):
                say("PROBLEM", f"K31_LS_PEERS entry for {p}: host {r['host']} matches neither local {local_ip} nor peer {peer_ip}")
                bad_env = True
            if r["dev"]:
                e_loc = rdmaaddr.find(local_ip, ROOT)
                if e_loc is None or e_loc.addr != local_ip:
                    bad_env = True
                elif r["dev"] != e_loc.dev or (r["gid"] >= 0 and r["gid"] != e_loc.gid):
                    want_dg = f"{e_loc.dev}:{e_loc.gid}"
                    got_dg = f"{r['dev']}:{r['gid']}" if r["gid"] >= 0 else r["dev"]
                    say("PROBLEM", f"K31_LS_PEERS entry for {p}: @{got_dg} does not match local port {want_dg} for {local_ip}")
                    bad_env = True
        if not bad_env and res:
            say("ok", f"K31_LS_PEERS matches all {len(edge_by_peer)} peer links and local RDMA devices")


# --------------------------------------------------------------------------------------------- Data Direct
def rdma_core_version() -> tuple:
    """(major version of the host's rdma-core libmlx5, whether it has the Data Direct functions); (0, False) if none."""
    for d in ("/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib"):
        p = P(d + "/libmlx5.so.1")
        if os.path.exists(p):
            real = os.path.realpath(p)
            m = re.search(r"libmlx5\.so\.1\.\d+\.(\d+)", os.path.basename(real))
            ver = int(m.group(1)) if m else 0
            try:
                with open(real, "rb") as f:
                    dd = b"mlx5dv_get_data_direct_sysfs_path" in f.read()
            except OSError:
                dd = False
            return ver, dd
    return 0, False


def pci(bdf: str, k: str) -> str:
    return rd(f"/sys/bus/pci/devices/{bdf}/{k}")


def iommu_group(bdf: str) -> str:
    try:
        return os.path.basename(os.readlink(P(f"/sys/bus/pci/devices/{bdf}/iommu_group")))
    except OSError:
        return ""


def check_direct() -> None:
    """Data Direct: the ConnectX-8's DMA function on the GPU's PCIe switch, bound to its driver; ACS letting it reach
    the GPU (the two in one IOMMU group, as `rdma_topo check` tests too); rdma-core 54+ on the host."""
    devs = ls("/sys/bus/pci/devices")
    ddf = [b for b in devs if pci(b, "vendor") == "0x15b3" and pci(b, "device") == "0x2100"]
    gpus = [b for b in devs if pci(b, "vendor") == "0x10de" and pci(b, "class").startswith("0x0302")]
    ver, sym = rdma_core_version()
    fact("rdma_core", ver or "-")
    why = []
    if not ddf:
        fact("dd", "none")
        say("note", "this ConnectX card shows no Data Direct function: the cable carries GPU memory through the CPU's "
                    "PCIe link (about 227 Gb/s; a DGX Station GB300 has the function)")
        return
    bound = [b for b in ddf if os.path.exists(P(f"/sys/bus/pci/devices/{b}/driver"))]
    if not bound:
        why.append("the Data Direct function has no driver (the kernel's mlx5_ib is older than Linux 6.12 or not "
                   "loaded)")
    near = [g for g in gpus if g.split(":")[0] == ddf[0].split(":")[0]] or gpus
    if near:
        ga, gb = iommu_group(ddf[0]), iommu_group(near[0])
        if not ga or ga != gb:
            why.append("PCI ACS isolates the network card's Data Direct function from the GPU (they are in different "
                       "IOMMU groups" + ("" if "config_acs=" in rd("/proc/cmdline") else
                                         "; the kernel's command line has no pci=config_acs= setting") + ")")
    if not ver and not sym:
        why.append("no rdma-core here (libmlx5)")
    elif not sym and ver < 54:
        why.append(f"rdma-core {ver} is older than 54, the first that registers GPU memory through Data Direct")
    if why:
        fact("dd", "no")
        say("warn", "no Data Direct here: " + "; ".join(why) + f". It works without it, but {DD_TEXT}; {DD_FIX}")
    else:
        fact("dd", "yes")
        say("ok", f"Data Direct: the network card reaches GPU memory without the CPU (function {ddf[0]}, in the GPU's "
                  f"IOMMU group; rdma-core {ver or '54+'})")


# --------------------------------------------------------------------------------------------- GPUs
def gpus() -> list:
    """[(name, uuid, persistence, driver, bus id)] from nvidia-smi; None if it does not answer."""
    rc, o = run(["nvidia-smi", "--query-gpu=name,uuid,persistence_mode,driver_version,pci.bus_id",
                 "--format=csv,noheader"], timeout=10)
    if rc != 0:
        return None
    out = []
    for line in o.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5:
            out.append(tuple(p[:5]))
    return out


def check_gpus() -> None:
    g = gpus()
    if g is None:
        say("PROBLEM", "nvidia-smi does not answer: the NVIDIA driver is not loaded (after a kernel update, the driver "
                       "modules must match the kernel)")
        return
    gb = [x for x in g if "GB300" in x[0]]
    rtx = [x for x in g if "RTX PRO 6000" in x[0]]
    if gb:
        fact("gb300", gb[0][1])
        fact("driver", gb[0][3])
        say("ok", f"GB300 {gb[0][1]}, driver {gb[0][3]}")
        if gb[0][2].lower() != "enabled":
            say("warn", "the GPUs' persistence mode is off: the driver sets the GPUs up again for every program, so "
                        "starts take longer and the first steps can stall. `sudo nvidia-smi -pm 1` (or enable the "
                        "nvidia-persistenced service)")
    else:
        say("PROBLEM", "no GB300 found (nvidia-smi): derpk31duo runs on DGX Station GB300s only")
    if rtx:
        fact("rtx", rtx[0][1])
        say("ok", f"RTX PRO 6000 {rtx[0][1]}")
    else:
        fact("rtx", "-")
        say("PROBLEM", "no RTX PRO 6000 found: the duo profile computes part of the experts on it, and its engine does "
                       "not start without one (there is no duo profile without it yet)")
    params = rd("/proc/driver/nvidia/params")
    m = re.search(r'CoherentGPUMemoryMode:\s*"?(\w+)', params)
    mode = m.group(1) if m else ""
    fact("cdmm", mode or "-")
    if params and mode != "driver":
        say("warn", "the GB300's memory is managed as a NUMA node (the driver's CoherentGPUMemoryMode is "
                    f"{mode or 'not driver'}): Linux can put its file cache into GPU memory while the engine reads its "
                    "550 GB of model files, and the engine then finds too little GPU memory. Use driver 615 or newer "
                    "(CDMM, the driver's default there), or drop the file cache before a start")


# --------------------------------------------------------------------------------------------- the host
def pagesize() -> int:
    v = os.environ.get("DUO_PAGESIZE", "")
    return int(v) if v.isdigit() else os.sysconf("SC_PAGE_SIZE")


def logind_removeipc() -> bool:
    val = "yes"
    files = [P("/etc/systemd/logind.conf")]
    for d in ("/usr/lib/systemd/logind.conf.d", "/usr/local/lib/systemd/logind.conf.d", "/etc/systemd/logind.conf.d",
              "/run/systemd/logind.conf.d"):
        files += sorted(glob.glob(P(d) + "/*.conf"))
    for f in files:
        try:
            for line in open(f, errors="replace"):
                m = re.match(r"\s*RemoveIPC\s*=\s*(\S+)", line)
                if m:
                    val = m.group(1).lower()
        except OSError:
            pass
    return val in ("yes", "true", "1", "on")


def user_name() -> str:
    try:
        import pwd
        return pwd.getpwuid(os.getuid()).pw_name
    except (KeyError, ImportError):
        return os.environ.get("USER", str(os.getuid()))


def check_shelf(mt: int, eng: int) -> None:
    """SHELF_GB (the lo2 shelf, docs/prefill.md; since 1.6 auto when not given, at 262,144 tokens with 8,192-token
    pieces, and off by default with CONTEXT=1M or 16,384-token pieces, where a size or auto is refused): k31.sh raises
    the engine's memory limit by the shelf's size, never past the host's memory; the engine sizes an automatic shelf at
    start-up to what the host then has beside a 20 GiB reserve (52 GiB at most). An exact size beyond the room stops the
    start. fact shelf_room_gib: the room here."""
    v = (SHELF or "").strip().lower()
    big = CONTEXT.lower() == "1m"
    wide = (PIECE or "8192").strip() != "8192"
    if v == "0" or not mt:
        return
    if v == "":                                  # the default
        if big or wide:
            return                               # (off there)
        v, given = "auto", False
    else:
        given = True
        if big or wide:
            say("PROBLEM", f"SHELF_GB={SHELF}: the lo2 shelf is not offered with "
                           f"{'CONTEXT=1M' if big else 'K31_PROMPT_PIECE=' + PIECE.strip()} yet (the engines refuse to "
                           f"start): leave SHELF_GB unset there (the shelf is then off) or set SHELF_GB=0")
            return
    room = max(0, mt - eng)
    fact("shelf_room_gib", room)
    if v == "auto" and not given:                # (the default: a line only when the host holds less than the full shelf)
        if room < 52:
            say("note", f"the lo2 shelf (on by default, up to 52 GiB): the engine's memory limit leaves {room} GiB of "
                        f"this station's {mt} GiB, so its shelf will be smaller: whole layers from 72 on, as much as "
                        f"keeps 20 GiB available; long prompts gain less closeness. SHELF_GB=0 turns it off")
    elif v == "auto":
        say("note", f"the lo2 shelf (SHELF_GB=auto): the engine's memory limit leaves "
                    f"{room} GiB of this station's {mt} GiB; the engine takes up to {min(52, room)} GiB of it at "
                    f"start-up, as much as keeps 20 GiB available (51.6 GiB holds layers 72-92 and 48-59 on a duo "
                    f"station; less holds whole layers from 72 on). The other station sizes its own: a host with less "
                    f"memory gets a smaller shelf. A number of GiB in pair.env (SHELF_GB=N) gives both the same")
    elif v.isdigit():
        if int(v) > room:
            say("PROBLEM", f"SHELF_GB={v}: the lo2 shelf does not fit beside the engine's {eng} GB in this station's "
                           f"{mt} GiB of memory: SHELF_GB={room} or less, or SHELF_GB=auto (sized to the host)")
    else:
        say("PROBLEM", f"SHELF_GB={SHELF}: a whole number of GiB, auto (sized to the host) or 0 (off)")


def check_host() -> None:
    cmd = rd("/proc/cmdline")
    groups = ls("/sys/kernel/iommu_groups")
    types = {rd(f"/sys/kernel/iommu_groups/{g}/type") for g in groups} - {""}
    fact("iommu", ",".join(sorted(types)) or "-")
    if types and types != {"identity"}:
        say("warn", f"the IOMMU translates the devices' memory addresses (IOMMU groups of type {', '.join(sorted(types - {'identity'}))}): "
                    "every transfer of the network card and the GPU pays for it. DGX OS runs it in passthrough "
                    "(iommu.passthrough=1 on the kernel's command line)")
    nb = rd("/proc/sys/kernel/numa_balancing")
    if nb not in ("", "0") and "numa_balancing=disable" not in cmd:
        say("warn", "the kernel's automatic NUMA balancing is on: it moves memory pages while the GPU and the network "
                    "card use them, which stalls them now and then. NVIDIA's Grace tuning turns it off: "
                    "numa_balancing=disable on the kernel's command line (or `sudo sysctl kernel.numa_balancing=0`)")
    if "init_on_alloc=0" not in cmd:
        say("note", "the kernel zeroes every page of memory it hands out (no init_on_alloc=0 on its command line): "
                    "the engines' 430 GB of host memory take a little longer to set up at each start. DGX OS sets "
                    "init_on_alloc=0")
    ps = pagesize()
    fact("pagesize", ps)
    if ps < 65536:
        say("warn", f"this kernel uses {ps // 1024} KiB memory pages: derpk31duo is built and measured on NVIDIA's "
                    "64 KiB-page kernel (linux-nvidia-64k, DGX OS's default); with small pages the engine's large "
                    "pinned buffers take longer to set up and the GPU's access to host memory may be slower")
    govs = {rd(f"/sys/devices/system/cpu/{c}/cpufreq/scaling_governor") for c in ls("/sys/devices/system/cpu")
            if re.match(r"cpu\d+$", c)} - {""}
    fact("governor", ",".join(sorted(govs)) or "-")
    if govs and govs != {"performance"}:
        say("note", f"the CPU frequency governor is {', '.join(sorted(govs))}, not performance: the cores that send "
                    "messages run flat out anyway, but other engine threads may wake slower. `sudo cpupower "
                    "frequency-set -g performance` if steps are uneven")
    mt = 0
    for line in rd("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            mt = int(line.split()[1]) // 1048576
    fact("mem_gib", mt)
    # the engine's memory limit (fast.env's 420g, and since 1.4 the drafter's keys and values pinned in host memory:
    # 10 GiB more, 25 GiB with CONTEXT=1M) and the 20 GiB k31.sh keeps free beside it
    big = CONTEXT.lower() == "1m"
    need, eng = (465, 445) if big else (450, 430)
    if mt and mt < need:
        say("PROBLEM", f"{mt} GiB of memory: each engine needs about {eng} GB of host memory"
                       f"{' with CONTEXT=1M' if big else ''} and 20 GB beside it ({need} GiB)")
    check_shelf(mt, eng)
    user = user_name()
    linger = os.path.exists(P(f"/var/lib/systemd/linger/{user}"))
    if os.getuid() >= 1000 and logind_removeipc() and not linger:
        say("warn", f"when {user} has no login session left on this station, systemd-logind deletes {user}'s files "
                    "in /dev/shm (RemoveIPC=yes, its default), and the engine's link to its RTX PRO 6000 keeps its "
                    f"shared memory there: a running engine would fail. `sudo loginctl enable-linger {user}` (or "
                    "RemoveIPC=no in /etc/systemd/logind.conf)")
    spec = [f for f in ("/var/run/cdi/nvidia.yaml", "/etc/cdi/nvidia.yaml", "/run/cdi/nvidia.yaml")
            if os.path.exists(P(f))]
    uu = FACTS.get("gb300", "")
    if not spec:
        say("PROBLEM", "no CDI specification of the GPUs (/var/run/cdi/nvidia.yaml or /etc/cdi/nvidia.yaml): Docker "
                       "cannot hand the GPUs to the engine by name. Install the NVIDIA Container Toolkit, then `sudo "
                       "nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml`")
    elif uu and uu != "-" and not any(uu in rd(f) for f in spec):
        say("PROBLEM", f"the CDI specification ({spec[0]}) does not list the GB300 {uu}: it is older than the driver. "
                       "`sudo nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml`")


def check_docker() -> None:
    rc, o = run(["docker", "info"], timeout=15)
    if rc == 127:
        say("PROBLEM", "Docker is not installed")
        return
    if rc != 0:
        say("PROBLEM", "`docker info` fails: Docker is not running, or this user may not use it (`sudo usermod -aG "
                       "docker $USER`, then log in again)")
        return
    if "rootless" in o:
        say("PROBLEM", "Docker runs rootless: it cannot give the engines the locked memory and devices they need. Use "
                       "the system's Docker daemon")
    uu = FACTS.get("gb300", "")
    if "CDI spec directories" not in o and "Discovered Devices" not in o:
        say("PROBLEM", "this Docker does not use CDI device names (nvidia.com/gpu=...): Docker 25 or newer with CDI "
                       "enabled is needed (DGX OS's Docker has it)")
    elif uu and uu != "-" and f"nvidia.com/gpu={uu}" not in o and "Discovered Devices" in o:
        say("PROBLEM", f"Docker does not list the GB300 as a CDI device (nvidia.com/gpu={uu}): `sudo nvidia-ctk cdi "
                       "generate --output=/var/run/cdi/nvidia.yaml`, then try again")


def check_clock() -> None:
    fact("time", f"{time.time():.3f}")
    rc, o = run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"])
    if rc == 0 and o.strip() == "no":
        say("warn", "this station's clock is not synchronized (NTP): the two stations' logs will not line up, which "
                    "makes a failure hard to follow. `sudo timedatectl set-ntp true`")


# --------------------------------------------------------------------------------------------- the model data
def read_config(paths: list) -> dict:
    """The variables that config.env (and config.local.env after it, if given) set, as bash would (sourced in a clean
    shell)."""
    paths = [p for p in paths if p and os.path.exists(p)]
    if not paths:
        return {}
    keys = ("MODEL", "HI2_DIR", "DRAFT", "MEANS_DIR", "STATE", "CONTEXT", "SHELF_GB")
    script = "set -a; " + "".join(f". {shlex.quote(p)} > /dev/null 2>&1; " for p in paths) + \
        "; ".join(f'echo "{k}=${{{k}:-}}"' for k in keys)
    rc, o = run(["bash", "-c", script], timeout=5)
    out = {}
    for line in o.splitlines():
        k, _, v = line.partition("=")
        if k in keys and v:
            out[k] = v
    return out


def store_fraction(d: str) -> tuple:
    """(layers with both files, the share of their bytes that is written, files with holes) of a record store."""
    hi = sorted(glob.glob(os.path.join(d, "L*.hi2")))
    lo = sorted(glob.glob(os.path.join(d, "L*.lo2")))
    size = alloc = holes = 0
    for f in hi + lo:
        try:
            st = os.stat(f)
            size += st.st_size
            alloc += min(st.st_size, st.st_blocks * 512)
            with open(f, "rb") as fh:
                if os.lseek(fh.fileno(), 0, os.SEEK_HOLE) < st.st_size:
                    holes += 1
        except (OSError, AttributeError):
            pass
    layers = len({os.path.basename(f)[:-4] for f in hi} & {os.path.basename(f)[:-4] for f in lo})
    return layers, (alloc / size if size else 0.0), holes


def manifest_missing(root: str) -> tuple:
    """(files listed in root/MANIFEST.sha256, of them missing or empty here)"""
    n, bad = 0, []
    try:
        for line in open(os.path.join(root, "MANIFEST.sha256"), errors="replace"):
            p = line.split(None, 1)
            if len(p) != 2:
                continue
            n += 1
            f = os.path.join(root, p[1].strip().lstrip("*"))
            if not os.path.exists(f) or (os.path.getsize(f) == 0 and not f.endswith((".gitattributes",))):
                bad.append(p[1].strip())
    except OSError:
        return 0, []
    return n, bad


def drive_test(store: str, budget: float = 2.0) -> tuple:
    """(GB/s with 8 readers, records read) of random 8 MiB pieces of the store's hi2 files read cold (O_DIRECT where
    the file system allows it); (0, 0) if nothing could be read."""
    files = sorted(glob.glob(os.path.join(store, "L*.hi2")))
    try:
        small = min(os.path.getsize(f) for f in files) if files else 0
    except OSError:
        small = 0
    R = min(8 << 20, small // 4096 * 4096)          # (a record is about 8 MiB)
    if R < (1 << 20):                               # (a store of tiny files, as the tests make: nothing to time)
        return -1.0, 0
    rng = random.Random()
    picks = []
    for _ in range(256):
        f = rng.choice(files)
        try:
            n = os.path.getsize(f) // R
        except OSError:
            continue
        if n > 0:
            picks.append((f, rng.randrange(n) * R))
    lock = threading.Lock()
    done = {"bytes": 0, "n": 0}
    t_end = time.perf_counter() + budget

    def work():
        buf = mmap.mmap(-1, R)
        fds = {}
        try:
            while time.perf_counter() < t_end:
                with lock:
                    if not picks:
                        return
                    f, pos = picks.pop()
                if f not in fds:
                    try:
                        fds[f] = os.open(f, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
                    except OSError:
                        fds[f] = os.open(f, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fds[f], 0, 0, os.POSIX_FADV_RANDOM)
                    except OSError:
                        pass
                try:
                    n = os.preadv(fds[f], [buf], pos)
                except OSError:
                    os.close(fds.pop(f))
                    fds[f] = os.open(f, os.O_RDONLY)
                    n = os.preadv(fds[f], [buf], pos)
                with lock:
                    done["bytes"] += n
                    done["n"] += 1
        finally:
            for fd in fds.values():
                os.close(fd)
    t0 = time.perf_counter()
    th = [threading.Thread(target=work, daemon=True) for _ in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join(budget + 1.0)
    dt = time.perf_counter() - t0
    return (done["bytes"] / dt / 1e9 if dt > 0 else 0.0), done["n"]


def check_data(configs: list, full: bool, engine_running: bool) -> None:
    c = read_config(configs)
    if not c:
        say("PROBLEM", f"no config.env here ({configs[0]}): copy config.example.env to config.env and set the paths "
                       "(./duo.sh sync copies this station's to the other one)")
        return
    for k, what in (("MODEL", "the stripped checkpoint"), ("HI2_DIR", "the record store"), ("DRAFT", "the drafter"),
                    ("MEANS_DIR", "the average-output tables")):
        v = c.get(k, "")
        if v and os.path.exists(v):
            say("ok", f"{what}: {v}")
        else:
            say("PROBLEM", f"{what} ({k} in config.env): {v or 'not set'}" + (" does not exist" if v else ""))
    store = c.get("HI2_DIR", "")
    if not store or not os.path.isdir(store):
        return
    layers, frac, holes = store_fraction(store)
    fact("store_layers", layers)
    fact("store_share", f"{frac:.2f}")
    if layers != 92:
        say("PROBLEM", f"the record store has {layers} of 92 layers (an L??.hi2 and an L??.lo2 file each) in {store}: "
                       "a download or copy stopped part way; run it again (it fetches only what is missing)")
    elif holes:
        fact("store_whole", "no")
        say("note", f"the record store holds only part of the experts ({100 * frac:.0f}% of its bytes are written, "
                    f"the rest are holes): this station can serve together with the other one, but not alone. "
                    f"pair.env's ALONE must leave it out (duo.sh check says which value fits)")
    else:
        fact("store_whole", "yes")
        say("ok", f"the record store holds every expert ({layers} layers)")
    top = os.path.dirname(os.path.normpath(store))
    if os.path.dirname(os.path.normpath(c.get("MODEL", "") or "/x")) == top and os.path.exists(
            os.path.join(top, "MANIFEST.sha256")):
        n, bad = manifest_missing(top)
        fact("manifest", f"{n - len(bad)}/{n}")
        if bad:
            say("PROBLEM", f"{len(bad)} of the {n} files in {top}/MANIFEST.sha256 are missing or empty (the first: "
                           f"{bad[0]}): the download stopped part way; the same `hf download` fetches what is missing")
        else:
            say("ok", f"all {n} files of the model data's MANIFEST.sha256 are there (`./duo.sh sync --data` checks "
                      "their contents on the other station)")
    if full and not engine_running and layers:
        gbs, n = drive_test(store)
        fact("drive_gbs", f"{gbs:.1f}")
        if gbs < 0:
            pass
        elif n == 0:
            say("warn", f"the model drive did not return one record in 2 s ({store}): it is extremely slow or stuck")
        elif gbs < 3:
            say("warn", f"the model drive reads {gbs:.1f} GB/s here (a fast Gen5 NVMe drive gives about 10-14): the "
                        "engines will run slower and further from the official model, because experts arrive late. "
                        "Likely causes: another program using the drive, a network or RAID volume instead of a local "
                        "NVMe drive, or a hot drive (the engine's log says more at its start)")
        elif gbs < 6:
            say("note", f"the model drive reads {gbs:.1f} GB/s here (a fast Gen5 NVMe drive gives about 10-14): it "
                        "works, with experts following the conversation more slowly")
        else:
            say("ok", f"the model drive reads {gbs:.1f} GB/s")


# --------------------------------------------------------------------------------------------- main
def main(argv) -> int:
    global ROOT, CONTEXT, SHELF, PIECE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("full", "quick"))
    ap.add_argument("--link", default="")
    ap.add_argument("--peer", default="")
    ap.add_argument("--link2", default="")
    ap.add_argument("--peer2", default="")
    ap.add_argument("--edge", action="append", default=[], help="PEER:LOCAL_IP[/PFX]:PEER_IP (repeat for N > 2 mesh)")
    ap.add_argument("--peers-env", default="", help="K31_LS_PEERS spec to verify against --edge and local RDMA ports")
    ap.add_argument("--config", action="append", default=[], help="config.env, then config.local.env (repeat)")
    ap.add_argument("--engine-running", action="store_true", help="skip the drive's read test")
    ap.add_argument("--skip", default="", help="checks to leave out: cable,direct,gpus,host,docker,clock,data")
    a = ap.parse_args(argv)
    ROOT = os.environ.get("DUO_SYSROOT", "/")
    full = a.mode == "full"
    skip = set(a.skip.split(",")) - {""}
    CONTEXT = os.environ.get("CONTEXT", "")                 # (as duo.sh exports it; else config.env's, for the host check)
    SHELF = os.environ.get("SHELF_GB", "")                  # (the same)
    PIECE = os.environ.get("K31_PROMPT_PIECE", "")          # (the same: duo.sh exports pair.env's K31_*)
    if (not CONTEXT or not SHELF or not PIECE) and "host" not in skip:
        cf = read_config(a.config or ["config.env"])
        CONTEXT = CONTEXT or cf.get("CONTEXT", "")
        SHELF = SHELF or cf.get("SHELF_GB", "")
        PIECE = PIECE or cf.get("K31_PROMPT_PIECE", "")
    steps = [("gpus", check_gpus), ("host", check_host)]
    if full:
        steps += [("docker", check_docker), ("clock", check_clock)]
    for name, fn in steps:
        if name not in skip:
            fn()
    if "cable" not in skip:
        if not rdmaaddr.entries(ROOT) and not ls("/sys/class/infiniband"):
            say("PROBLEM", "no RDMA device here: the ConnectX-8's RDMA driver (mlx5_ib) is not loaded")
        elif a.edge:
            check_edges(a.edge, a.peers_env, full)
        elif a.link:
            check_cable(a.link, a.peer, "cable", "cable", full)
            if a.link2:
                check_cable(a.link2, a.peer2, "second cable", "cable2", full)
        elif a.peers_env:
            for r in rdmaaddr.resolve_peers(a.peers_env, ROOT):
                if r["ok"]:
                    e = r["entry"]
                    say("ok", f"K31_LS_PEERS {r['peer']} ({r['host']}:{r['port']}): "
                              f"{e.dev}/{e.port}/gid{e.gid} ({e.netdev or '-'}) ACTIVE")
                else:
                    say("PROBLEM", f"K31_LS_PEERS ({r['peer'] or '-'}): {r['error']}")
    if "direct" not in skip:
        check_direct()
    if "data" not in skip:
        check_data(a.config or ["config.env"], full, a.engine_running)
    for level, text in OUT:
        print(f"{level} {text}")
    for k, v in FACTS.items():
        print(f"fact {k} {v}")
    return 1 if any(level == "PROBLEM" for level, _ in OUT) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
