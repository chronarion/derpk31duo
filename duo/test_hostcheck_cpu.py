"""duo/hostcheck.py and duo/rdmaaddr.py against fake hosts (CPU only, stdlib; on the host or in the vLLM image):
  python3 -I duo/test_hostcheck_cpu.py          -> "HOSTCHECK CPU: ALL PASS"
Two fake sysfs / proc / etc trees and stand-ins for nvidia-smi, ethtool, ibv_devinfo, ping, docker and timedatectl:
  tuned  a DGX Station as we run it: two cables, Data Direct with ACS set, CDMM, 64 KiB pages, IOMMU passthrough,
         NVIDIA's kernel options, linger on
  stock  the same hardware as delivered elsewhere: 4 KiB pages, IOMMU translating, no ACS setting, rdma-core 50, MTU 1500,
         pause frames off, persistence off, NUMA-mode driver, RemoveIPC at its default without linger
The tuned host must pass with nothing to say but ok; the stock host must warn about each difference, in a line that
names the fix, and never refuse (no PROBLEM). Then the record store (whole, half of it in holes, layers missing), the
model data's MANIFEST, and the cable's address (unknown address, the other station's address, a port that is down).
"""
import os
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rdmaaddr  # noqa: E402

FAIL = []
GB_UUID = "GPU-00000000-0000-0000-0000-0000000000b3"
RTX_UUID = "GPU-00000000-0000-0000-0000-000000000060"
A1, B1, A2, B2 = "192.0.2.1", "192.0.2.2", "198.51.100.1", "198.51.100.2"


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAIL.append(what)


def w(root, path, text="", mode=None):
    p = os.path.join(root, path.lstrip("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)
    if mode:
        os.chmod(p, mode)
    return p


def link(root, path, target):
    p = os.path.join(root, path.lstrip("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    os.symlink(target, p)


def v4gid(addr):
    a = [int(x) for x in addr.split(".")]
    return "0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x" % tuple(a)


def rdma_port(root, dev, nd, addr, state="4: ACTIVE", rate="400 Gb/sec (4X NDR)", mtu=9000):
    pd = f"/sys/class/infiniband/{dev}/ports/1"
    w(root, pd + "/state", state + "\n")
    w(root, pd + "/rate", rate + "\n")
    gids = ["fe80:0000:0000:0000:4ebb:47ff:feb1:5127"] * 2 + [v4gid(addr)] * 2
    for i, g in enumerate(gids):
        w(root, f"{pd}/gids/{i}", g + "\n")
        w(root, f"{pd}/gid_attrs/types/{i}", ("RoCE v2" if i % 2 else "IB/RoCE v1") + "\n")
        w(root, f"{pd}/gid_attrs/ndevs/{i}", nd + "\n")
    for i in range(4, 8):                                   # (unused entries, as the kernel shows them)
        w(root, f"{pd}/gids/{i}", "0000:0000:0000:0000:0000:0000:0000:0000\n")
    w(root, f"/sys/class/net/{nd}/mtu", f"{mtu}\n")


def route_line(nd, net, mask):
    le = lambda a: "%08X" % int.from_bytes(bytes(int(x) for x in a.split(".")), "little")   # noqa: E731
    return f"{nd}\t{le(net)}\t00000000\t0001\t0\t0\t0\t{le(mask)}\t0\t0\t0\n"


def host(root, tuned=True, cable2=True):
    """A fake DGX Station GB300 under root."""
    rdma_port(root, "mlx5_1", "enp1s0f1np1", A1, mtu=9000 if tuned else 1500)
    if cable2:
        rdma_port(root, "mlx5_0", "enp1s0f0np0", A2, mtu=9000 if tuned else 1500)
    w(root, "/proc/net/route", "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
      + route_line("eth0", "0.0.0.0", "0.0.0.0").replace("\t00000000\t0001", "\t0101A8C0\t0003", 1)
      + route_line("enp1s0f1np1", "192.0.2.0", "255.255.255.252")
      + (route_line("enp1s0f0np0", "198.51.100.0", "255.255.255.252") if cable2 else ""))
    pci = "/sys/bus/pci/devices"
    w(root, f"{pci}/0009:03:00.0/vendor", "0x15b3\n")
    w(root, f"{pci}/0009:03:00.0/device", "0x2100\n")
    w(root, f"{pci}/0009:03:00.0/class", "0x080100\n")
    os.makedirs(os.path.join(root, "sys/bus/pci/drivers/mlx5_ib"), exist_ok=True)
    link(root, f"{pci}/0009:03:00.0/driver", "../../drivers/mlx5_ib")
    w(root, f"{pci}/0009:06:00.0/vendor", "0x10de\n")
    w(root, f"{pci}/0009:06:00.0/device", "0x31c2\n")
    w(root, f"{pci}/0009:06:00.0/class", "0x030200\n")
    for g in ("31", "32"):
        w(root, f"/sys/kernel/iommu_groups/{g}/type", ("identity" if tuned else "DMA-FQ") + "\n")
    link(root, f"{pci}/0009:03:00.0/iommu_group", "../../../../kernel/iommu_groups/31")
    link(root, f"{pci}/0009:06:00.0/iommu_group", "../../../../kernel/iommu_groups/" + ("31" if tuned else "32"))
    w(root, "/proc/cmdline", "BOOT_IMAGE=/boot/vmlinuz ro quiet splash"
      + (" init_on_alloc=0 numa_balancing=disable pci=config_acs=xx111x0@0009:00:00.0" if tuned else "") + "\n")
    w(root, "/proc/sys/kernel/numa_balancing", ("0" if tuned else "1") + "\n")
    w(root, "/proc/driver/nvidia/params", 'EnableStreamMemOPs: 0\n' + ('CoherentGPUMemoryMode: "driver"\n' if tuned else ""))
    for c in range(4):
        w(root, f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor", ("performance" if tuned else "schedutil") + "\n")
    w(root, "/proc/meminfo", "MemTotal:       518000000 kB\nMemFree:        400000000 kB\n")
    if tuned:
        w(root, "/etc/systemd/logind.conf", "[Login]\n#RemoveIPC=yes\n")
        w(root, "/etc/systemd/logind.conf.d/duo.conf", "[Login]\nRemoveIPC=no\n")
    else:
        w(root, "/etc/systemd/logind.conf", "[Login]\n#RemoveIPC=yes\n")
    w(root, "/var/run/cdi/nvidia.yaml", f"devices:\n- name: {GB_UUID}\n- name: {RTX_UUID}\n")
    lib = "/usr/lib/aarch64-linux-gnu"
    if tuned:
        w(root, f"{lib}/libmlx5.so.1.25.58.0", "\x7fELF ... mlx5dv_reg_dmabuf_mr mlx5dv_get_data_direct_sysfs_path ...")
        link(root, f"{lib}/libmlx5.so.1", "libmlx5.so.1.25.58.0")
    else:
        w(root, f"{lib}/libmlx5.so.1.1.50.0", "\x7fELF ... mlx5dv_reg_dmabuf_mr ...")
        link(root, f"{lib}/libmlx5.so.1", "libmlx5.so.1.1.50.0")


def stubs(bindir, tuned=True, peer_up=True):
    os.makedirs(bindir, exist_ok=True)
    pm, pause, mtu = ("Enabled", "on", "4096") if tuned else ("Disabled", "off", "1024")
    s = {
        "nvidia-smi": f'echo "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, {RTX_UUID}, {pm}, 615.71.09, '
                      f'00000004:01:00.0"\necho "NVIDIA GB300, {GB_UUID}, {pm}, 615.71.09, 00000009:06:00.0"\n',
        "ethtool": f'printf "Pause parameters for %s:\\nAutonegotiate:\\toff\\nRX:\\t\\t{pause}\\nTX:\\t\\t{pause}\\n" "$2"\n',
        "ibv_devinfo": f'printf "hca_id:\\t%s\\n\\t\\t\\tstate:\\t\\t\\tPORT_ACTIVE (4)\\n\\t\\t\\tactive_mtu:\\t\\t{mtu} (5)\\n" "$2"\n',
        "ping": "exit 0\n" if peer_up else "exit 1\n",
        "docker": f'echo " CDI spec directories:"\necho "  /var/run/cdi"\necho " Discovered Devices:"\n'
                  f'echo "  cdi: nvidia.com/gpu={GB_UUID}"\necho "  cdi: nvidia.com/gpu={RTX_UUID}"\n',
        "timedatectl": 'echo ' + ("yes" if tuned else "no") + '\n',
    }
    for k, v in s.items():
        w(bindir, "/" + k, "#!/bin/bash\n" + v, 0o755)


def store(d, layers=92, half=False, size=1 << 16):
    os.makedirs(d, exist_ok=True)
    for i in range(1, layers + 1):
        for ext in ("hi2", "lo2"):
            with open(os.path.join(d, f"L{i:02d}.{ext}"), "wb") as f:
                if half:                                     # the first half written, the second a hole
                    f.write(b"\1" * (size // 2))
                    f.truncate(size)
                else:
                    f.write(b"\1" * size)


def config(root, data):
    for k in ("stripped", "Inferact/Kimi-K3.1-Pro-DSpark", "means"):
        os.makedirs(os.path.join(data, k), exist_ok=True)
    return w(root, "/cfg/config.env", f"MODEL={data}/stripped\nHI2_DIR={data}/store\nDRAFT={data}/Inferact/"
             f"Kimi-K3.1-Pro-DSpark\nMEANS_DIR={data}/means\n")


def hc(root, bindir, *args, page=65536, extra=None):
    env = dict(os.environ, DUO_SYSROOT=root, PATH=bindir + ":/usr/bin:/bin", DUO_PAGESIZE=str(page))
    env.pop("CONTEXT", None)
    env.pop("SHELF_GB", None)
    env.update(extra or {})
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "hostcheck.py")] + list(args), env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    out = r.stdout.decode()
    lines = [l for l in out.splitlines() if not l.startswith("fact ")]
    facts = dict(l.split(" ", 2)[1:] for l in out.splitlines() if l.startswith("fact ") and len(l.split(" ", 2)) == 3)
    return r.returncode, lines, facts, out


def has(lines, level, *words):
    return any(l.startswith(level + " ") and all(x in l for x in words) for l in lines)


def main():
    top = tempfile.mkdtemp(prefix="hostcheck-")
    try:
        # ---- rdmaaddr on a tuned host with two cables
        t = os.path.join(top, "tuned")
        host(t)
        es = rdmaaddr.entries(t)
        check([(e.dev, e.gid, e.addr) for e in es] == [("mlx5_0", 3, A2), ("mlx5_1", 3, A1)],
              f"rdmaaddr: the RoCE v2 IPv4 entries of both ports ({[(e.dev, e.gid, e.addr) for e in es]})")
        e = rdmaaddr.find(A1, t)
        check(e is not None and (e.dev, e.port, e.gid, e.netdev) == ("mlx5_1", 1, 3, "enp1s0f1np1"),
              "rdmaaddr: this station's own address -> its device, port, GID index and interface")
        e = rdmaaddr.find(B2, t)
        check(e is not None and (e.dev, e.addr) == ("mlx5_0", A2), "rdmaaddr: the other station's address -> the local "
              "port whose interface routes to it")
        check(rdmaaddr.find("203.0.113.9", t) is None and rdmaaddr.find("not-an-address", t) is None,
              "rdmaaddr: an address no RDMA port reaches (the default route is an ordinary port) -> none")
        check(rdmaaddr.pick(t).addr == A1, "rdmaaddr --pick: the lowest address on an active port")
        import duolink                                       # (the engine's own lookup: port_for)
        old_root, rdmaaddr.ROOT = rdmaaddr.ROOT, t
        try:
            check(duolink.port_for(B1, "mlx5_7", 9) == ("mlx5_7", 9), "port_for: device and GID index as given")
            check(duolink.port_for(B1) == ("mlx5_1", 3) and duolink.port_for(A2) == ("mlx5_0", 3),
                  "port_for: found from the other station's address, and from this station's")
            check(duolink.port_for("", "mlx5_0") == ("mlx5_0", 3), "port_for: a device without its GID index")
            check(duolink.port_for(B1, "", 7) == ("mlx5_1", 7), "port_for: a GID index without its device")
            check(duolink.port_for("") == ("mlx5_1", 3), "port_for: no address (loopback tests): the lowest address")
            try:
                duolink.port_for("203.0.113.5")
                check(False, "port_for: an address no port reaches raises")
            except RuntimeError as ex:
                check("K31_DUO_DEV" in str(ex), "port_for: an address no port reaches raises, naming K31_DUO_DEV")
        finally:
            rdmaaddr.ROOT = old_root

        # ---- the tuned host: ok only
        data = os.path.join(top, "data-t")
        store(os.path.join(data, "store"))
        cfg = config(t, data)
        bt = os.path.join(top, "bin-t")
        stubs(bt, tuned=True)
        rc, lines, facts, out = hc(t, bt, "full", "--link", A1, "--peer", B1, "--link2", A2, "--peer2", B2, "--config",
                                   cfg, "--engine-running")
        bad = [l for l in lines if not l.startswith("ok ")]
        check(rc == 0 and not bad, f"tuned host, full: every line ok (rc {rc}; others: {bad[:3]})")
        check(facts.get("dd") == "yes" and facts.get("cable_dev") == "mlx5_1/1/gid3/enp1s0f1np1"
              and facts.get("cable2_dev") == "mlx5_0/1/gid3/enp1s0f0np0" and facts.get("store_whole") == "yes"
              and facts.get("driver") == "615.71.09" and facts.get("cable_pause") == "on",
              f"tuned host: the facts duo.sh compares ({ {k: facts.get(k) for k in ('dd', 'cable_dev', 'store_whole')} })")
        rc, lines, facts, out = hc(t, bt, "quick", "--link", A1, "--peer", B1, "--config", cfg)
        check(rc == 0 and all(l.startswith("ok ") for l in lines), "tuned host, quick: every line ok")
        # ---- the memory a station needs (since 1.4): 450 GiB, 465 with CONTEXT=1M (the environment or config.env)
        nocfg = os.path.join(t, "cfg/none.env")                       # (no config.env: the default context)

        def mem(gib, *cfgs, extra=None):                              # the host check on `gib` GiB of memory
            w(t, "/proc/meminfo", "MemTotal:       %d kB\n" % (gib << 20))
            return hc(t, bt, "quick", "--skip", "cable,gpus,direct,data", *(cfgs or ("--config", nocfg)),
                      extra=extra)[1]

        check(not has(mem(455), "PROBLEM", "GiB of memory"), "455 GiB: enough by default")
        check(has(mem(449), "PROBLEM", "449 GiB of memory", "430 GB", "450 GiB"), "449 GiB: a PROBLEM by default")
        check(has(mem(455, extra={"CONTEXT": "1M"}), "PROBLEM", "455 GiB of memory", "445 GB", "CONTEXT=1M", "465 GiB"),
              "455 GiB with CONTEXT=1M in the environment: a PROBLEM")
        check(not has(mem(466, extra={"CONTEXT": "1M"}), "PROBLEM", "GiB of memory"), "466 GiB with CONTEXT=1M: enough")
        w(t, "/cfg/ctx.env", "CONTEXT=1M\n")
        check(has(mem(455, "--config", cfg, "--config", os.path.join(t, "cfg/ctx.env")), "PROBLEM", "465 GiB"),
              "455 GiB with CONTEXT=1M in config.local.env: a PROBLEM")
        # ---- the lo2 shelf (SHELF_GB, 1.6): the room beside the engine's limit, a note for auto, a PROBLEM for a size
        # beyond it or a word; nothing without it
        def shelf(gib, extra, *cfgs):
            w(t, "/proc/meminfo", "MemTotal:       %d kB\n" % (gib << 20))
            r = hc(t, bt, "quick", "--skip", "cable,gpus,direct,data", *(cfgs or ("--config", nocfg)), extra=extra)
            return r[1], r[2]

        ln, fa = shelf(494, None)
        check(not any("shelf" in l for l in ln) and fa.get("shelf_room_gib") == "64",
              "no SHELF_GB (1.6's default, auto) on 494 GiB: room for the full 52 GiB, no line (fact shelf_room_gib 64)")
        ln, fa = shelf(470, None)
        check(has(ln, "note", "on by default", "leaves 40 GiB of this station's 470 GiB", "smaller", "SHELF_GB=0")
              and fa.get("shelf_room_gib") == "40" and not has(ln, "PROBLEM", "shelf"),
              "no SHELF_GB on 470 GiB: a note, the shelf will be smaller (room 40 GiB)")
        ln, fa = shelf(494, {"CONTEXT": "1M"})
        check(not any("shelf" in l for l in ln) and "shelf_room_gib" not in fa,
              "no SHELF_GB with CONTEXT=1M: off there by default, nothing about the shelf")
        ln, fa = shelf(494, {"K31_PROMPT_PIECE": "16384"})
        check(not any("shelf" in l for l in ln) and "shelf_room_gib" not in fa,
              "no SHELF_GB with 16,384-token pieces: off there by default, nothing about the shelf")
        ln, fa = shelf(494, {"SHELF_GB": "0"})
        check(not any("shelf" in l for l in ln) and "shelf_room_gib" not in fa, "SHELF_GB=0: nothing about the shelf")
        ln, fa = shelf(494, {"SHELF_GB": "auto"})
        check(has(ln, "note", "SHELF_GB=auto", "leaves 64 GiB of this station's 494 GiB", "up to 52 GiB", "pair.env")
              and fa.get("shelf_room_gib") == "64" and not has(ln, "PROBLEM", "shelf"),
              "SHELF_GB=auto on 494 GiB: a note, up to 52 GiB, room 64 GiB (fact shelf_room_gib)")
        ln, fa = shelf(494, {"SHELF_GB": "auto", "CONTEXT": "1M"})
        check(has(ln, "PROBLEM", "SHELF_GB=auto", "not offered with CONTEXT=1M") and "shelf_room_gib" not in fa,
              "SHELF_GB=auto with CONTEXT=1M: a PROBLEM (the engines refuse it)")
        ln, fa = shelf(494, {"SHELF_GB": "52", "K31_PROMPT_PIECE": "16384"})
        check(has(ln, "PROBLEM", "SHELF_GB=52", "K31_PROMPT_PIECE=16384"), "SHELF_GB=52 with 16,384-token pieces: a PROBLEM")
        ln, _ = shelf(494, {"SHELF_GB": "52"})
        check(not any(l.startswith("PROBLEM") and "shelf" in l for l in ln), "SHELF_GB=52 on 494 GiB: fits")
        ln, _ = shelf(494, {"SHELF_GB": "70"})
        check(has(ln, "PROBLEM", "SHELF_GB=70", "SHELF_GB=64 or less"), "SHELF_GB=70 on 494 GiB: a PROBLEM naming 64")
        ln, _ = shelf(494, {"SHELF_GB": "lots"})
        check(has(ln, "PROBLEM", "SHELF_GB=lots", "whole number"), "SHELF_GB=lots: a PROBLEM")
        w(t, "/cfg/shelf.env", "SHELF_GB=auto\n")
        ln, fa = shelf(494, None, "--config", cfg, "--config", os.path.join(t, "cfg/shelf.env"))
        check(has(ln, "note", "SHELF_GB=auto") and fa.get("shelf_room_gib") == "64", "SHELF_GB=auto in config.local.env: read")
        w(t, "/proc/meminfo", "MemTotal:       518000000 kB\nMemFree:        400000000 kB\n")     # (as host() wrote it)

        # ---- the stock host: a warning for each difference, no PROBLEM
        s = os.path.join(top, "stock")
        host(s, tuned=False)
        cfg = config(s, data)
        bs = os.path.join(top, "bin-s")
        stubs(bs, tuned=False)
        rc, lines, facts, out = hc(s, bs, "full", "--link", A1, "--peer", B1, "--link2", A2, "--peer2", B2,
                                   "--config", cfg, "--engine-running", page=4096)
        check(rc == 0 and not any(l.startswith("PROBLEM") for l in lines), f"stock host: runs, no PROBLEM (rc {rc})")
        want = [("warn", "Data Direct", "ACS", "227", "390", "rdma_topo write-grub-acs", "reboot", "rdma-core 50"),
                ("warn", "IOMMU", "passthrough"), ("warn", "NUMA balancing", "numa_balancing=disable"),
                ("note", "init_on_alloc=0"), ("warn", "4 KiB", "64 KiB"), ("note", "governor", "performance"),
                ("warn", "logind", "enable-linger"), ("warn", "MTU 1500", "9000"), ("warn", "1024-byte"),
                ("warn", "pause frames", "ethtool -A"), ("warn", "persistence mode", "nvidia-smi -pm 1"),
                ("warn", "NUMA node", "CDMM"), ("warn", "not synchronized", "set-ntp")]
        for lv, *words in want:
            check(has(lines, lv, *words), f"stock host: {lv} line with {words[:2]}")
        check(facts.get("dd") == "no" and facts.get("rdma_core") == "50", "stock host: facts dd no, rdma-core 50")
        rc, lines, facts, out = hc(s, bs, "quick", "--link", A1, "--peer", B1, "--config", cfg, page=4096)
        check(rc == 0 and has(lines, "warn", "Data Direct") and not has(lines, "warn", "pause frames"),
              "stock host, quick: the file checks warn, the programs' checks are left to full")

        # ---- the record store, the MANIFEST
        half = os.path.join(top, "data-h")
        store(os.path.join(half, "store"), half=True)
        cfg = config(t, half)
        rc, lines, facts, out = hc(t, bt, "quick", "--config", cfg, "--skip", "cable,direct")
        check(rc == 0 and has(lines, "note", "together", "not alone") and facts.get("store_whole") == "no"
              and facts.get("store_share") == "0.50", f"half store: a note (together, not alone), not a PROBLEM "
              f"(share {facts.get('store_share')})")
        part = os.path.join(top, "data-p")
        store(os.path.join(part, "store"), layers=90)
        cfg = config(t, part)
        rc, lines, facts, out = hc(t, bt, "quick", "--config", cfg, "--skip", "cable,direct")
        check(rc == 1 and has(lines, "PROBLEM", "90 of 92 layers"), "a store with layers missing: PROBLEM")
        man = os.path.join(top, "data-m")
        store(os.path.join(man, "store"))
        cfg = config(t, man)
        w(man, "/stripped/layer-00.safetensors", "x")
        w(man, "/MANIFEST.sha256", "0" * 64 + "  stripped/layer-00.safetensors\n" + "0" * 64 + "  store/L01.hi2\n")
        rc, lines, facts, out = hc(t, bt, "quick", "--config", cfg, "--skip", "cable,direct")
        check(rc == 0 and has(lines, "ok", "all 2 files", "MANIFEST"), "MANIFEST: every file there -> ok")
        w(man, "/MANIFEST.sha256", "0" * 64 + "  stripped/layer-01.safetensors\n" + "0" * 64 + "  store/L01.hi2\n")
        rc, lines, facts, out = hc(t, bt, "quick", "--config", cfg, "--skip", "cable,direct")
        check(rc == 1 and has(lines, "PROBLEM", "1 of the 2 files", "layer-01"), "MANIFEST: a file missing -> PROBLEM")
        rc, lines, facts, out = hc(t, bt, "quick", "--config", os.path.join(top, "nothing.env"), "--skip", "cable,direct")
        check(rc == 1 and has(lines, "PROBLEM", "no config.env"), "no config.env: PROBLEM")
        big = os.path.join(top, "data-b")
        store(os.path.join(big, "store"), size=16 << 20, layers=2)
        cfg = config(t, big)
        rc, lines, facts, out = hc(t, bt, "full", "--config", cfg, "--skip", "cable,direct,gpus,host,docker,clock")
        check(float(facts.get("drive_gbs", "0")) > 0, f"the drive's read test reads ({facts.get('drive_gbs')} GB/s)")

        # ---- the cable
        rc, lines, facts, out = hc(t, bt, "quick", "--link", "203.0.113.1", "--peer", "203.0.113.2", "--config", cfg,
                                   "--skip", "data")
        check(rc == 1 and has(lines, "PROBLEM", "no RDMA (RoCE v2) port", "203.0.113.1"), "an address on no RDMA port: PROBLEM")
        d = os.path.join(top, "down")
        host(d, cable2=False)
        w(d, "/sys/class/infiniband/mlx5_1/ports/1/state", "1: DOWN\n")
        w(d, "/sys/class/infiniband/mlx5_1/ports/1/rate", "200 Gb/sec (2X NDR)\n")
        rc, lines, facts, out = hc(d, bt, "quick", "--link", A1, "--peer", B1, "--config", cfg, "--skip", "data")
        check(rc == 1 and has(lines, "PROBLEM", "down", "cable in"), "a port that is down: PROBLEM")
        w(d, "/sys/class/infiniband/mlx5_1/ports/1/state", "4: ACTIVE\n")
        rc, lines, facts, out = hc(d, bt, "quick", "--link", A1, "--peer", B1, "--config", cfg, "--skip", "data")
        check(rc == 0 and has(lines, "warn", "200 Gb/s"), "a port at 200 Gb/s: warn")
        bn = os.path.join(top, "bin-n")
        stubs(bn, tuned=True, peer_up=False)
        rc, lines, facts, out = hc(t, bn, "full", "--link", A1, "--peer", B1, "--config", cfg, "--skip", "data")
        check(rc == 1 and has(lines, "PROBLEM", B1, "does not answer"), "the other station does not answer: PROBLEM")
        e = os.path.join(top, "empty")
        os.makedirs(e)
        rc, lines, facts, out = hc(e, bt, "quick", "--link", A1, "--peer", B1, "--config", cfg, "--skip", "data,gpus,host")
        check(rc == 1 and has(lines, "PROBLEM", "no RDMA device"), "no RDMA device at all: PROBLEM")
    finally:
        shutil.rmtree(top, ignore_errors=True)
    print("HOSTCHECK CPU: ALL PASS" if not FAIL else f"HOSTCHECK CPU: FAIL {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
