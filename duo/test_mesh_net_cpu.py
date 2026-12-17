"""Part 4B triangle-mesh networking, diagnostics, and multi-target datasync tests (CPU only, stdlib, OS-independent):
  python3 -I duo/test_mesh_net_cpu.py          -> "MESH NET CPU: ALL PASS"
Covers:
  1. duo/netplan.py: --edge per-station mesh (NM profiles, subnet overlap, port collision, canonical K31_LS_PEERS,
     accepter/port symmetry across A/B/C), --mesh offline planner (text/env/yaml, /30 & /24, N=3 & N=4), legacy --link
  2. duo/rdmaaddr.py: resolve_peers() & --check-peers (active @dev:gid, @dev, routed, missing/DOWN/malformed/dup)
  3. duo/hostcheck.py: --edge & --peers-env (edge_<P>_* facts, jumbo 8972-byte ping, distinct vs shared ConnectX ports,
     subnet overlap PROBLEM, K31_LS_PEERS peer/host/dev/gid validation), legacy --link compatibility
  4. duo/datasync.py: sync_one() refactor, --target JSON_SPEC (sequential & --parallel 2 with [label] thread-safe
     prefixing), --pull rejected for >1 target, legacy single-target output unchanged (no prefix)
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasync  # noqa: E402
import rdmaaddr  # noqa: E402
import test_hostcheck_cpu as T  # noqa: E402

FAIL = []


def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        FAIL.append(what)


def run_py(script, args, root="", bindir="", extra_env=None):
    env = dict(os.environ)
    if root:
        env["DUO_SYSROOT"] = root
    if bindir:
        env["PATH"] = bindir + ":" + env.get("PATH", "/usr/bin:/bin")
    if extra_env:
        env.update(extra_env)
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, script)] + list(args),
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    return r.returncode, r.stdout


def make_mesh_host(root, port_specs, extra_gids=None, mtu=9000):
    """Build a fake sysfs/proc host with ConnectX ports [(dev, nd, addr, carrier, state)]."""
    route_lines = ["Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n",
                   T.route_line("eth0", "0.0.0.0", "0.0.0.0").replace("\t00000000\t0001", "\t0101A8C0\t0003", 1)]
    for dev, nd, addr, carrier, state in port_specs:
        os.makedirs(os.path.join(root, f"sys/class/infiniband/{dev}/device/net/{nd}"), exist_ok=True)
        T.w(root, f"/sys/class/net/{nd}/carrier", f"{carrier}\n")
        T.w(root, f"/sys/class/net/{nd}/mtu", f"{mtu}\n")
        pd = f"/sys/class/infiniband/{dev}/ports/1"
        T.w(root, pd + "/state", state + "\n")
        T.w(root, pd + "/rate", "400 Gb/sec (4X NDR)\n")
        if addr:
            gids = ["fe80:0000:0000:0000:4ebb:47ff:feb1:5127"] * 2 + [T.v4gid(addr)] * 2
            for i, g in enumerate(gids):
                T.w(root, f"{pd}/gids/{i}", g + "\n")
                T.w(root, f"{pd}/gid_attrs/types/{i}", ("RoCE v2" if i % 2 else "IB/RoCE v1") + "\n")
                T.w(root, f"{pd}/gid_attrs/ndevs/{i}", nd + "\n")
            octs = addr.split(".")
            net = f"{octs[0]}.{octs[1]}.{octs[2]}.0"
            route_lines.append(T.route_line(nd, net, "255.255.255.252"))
    if extra_gids:
        for dev, nd, gid_idx, addr in extra_gids:
            pd = f"/sys/class/infiniband/{dev}/ports/1"
            T.w(root, f"{pd}/gids/{gid_idx}", T.v4gid(addr) + "\n")
            T.w(root, f"{pd}/gid_attrs/types/{gid_idx}", "RoCE v2\n")
            T.w(root, f"{pd}/gid_attrs/ndevs/{gid_idx}", nd + "\n")
            octs = addr.split(".")
            route_lines.append(T.route_line(nd, f"{octs[0]}.{octs[1]}.{octs[2]}.0", "255.255.255.252"))
    T.w(root, "/proc/net/route", "".join(route_lines))


def make_stubs(bindir, ping_log="", pause="on", roce_mtu="4096"):
    os.makedirs(bindir, exist_ok=True)
    T.w(bindir, "/ethtool",
        f'#!/bin/bash\nprintf "Pause parameters for %s:\\nAutonegotiate:\\toff\\nRX:\\t\\t{pause}\\nTX:\\t\\t{pause}\\n" "$2"\n',
        0o755)
    T.w(bindir, "/ibv_devinfo",
        f'#!/bin/bash\nprintf "hca_id:\\t%s\\n\\t\\t\\tstate:\\t\\t\\tPORT_ACTIVE (4)\\n\\t\\t\\tactive_mtu:\\t\\t{roce_mtu} (5)\\n" "$2"\n',
        0o755)
    log_cmd = f'echo "$*" >> {ping_log}\n' if ping_log else ""
    T.w(bindir, "/ping", f"#!/bin/bash\n{log_cmd}exit 0\n", 0o755)
    T.w(bindir, "/nmcli", '#!/bin/bash\necho "Wired connection 1"\n', 0o755)


def main() -> int:
    top = tempfile.mkdtemp(prefix="mesh-net-")
    try:
        bindir = os.path.join(top, "bin")
        ping_log = os.path.join(top, "ping.log")
        make_stubs(bindir, ping_log=ping_log)

        # ---- 1. netplan.py --mesh offline planner
        rc, out = run_py("netplan.py", ["--mesh", "A,B,C", "--format", "text"])
        check(rc == 0 and "A-B  10.10.12.0/30" in out and "A-C  10.10.13.0/30" in out and "B-C  10.10.23.0/30" in out
              and "station A: K31_LS_PEERS=B=10.10.12.2:18116,C=10.10.13.2:18116" in out
              and "station B: K31_LS_PEERS=A=10.10.12.2:18116,C=10.10.23.2:18117" in out
              and "station C: K31_LS_PEERS=A=10.10.13.2:18116,B=10.10.23.2:18117" in out,
              "netplan --mesh A,B,C text: 3 non-overlapping /30 subnets + canonical K31_LS_PEERS", out)

        rc, out = run_py("netplan.py", ["--mesh", "A,B,C", "--base", "10.20", "--prefix", "24", "--meet-port", "19000",
                                        "--format", "env"])
        check(rc == 0 and "K31_LS_RANKS=3" in out and "MEET_PORT=19000" in out
              and "LINK_A_B=10.20.12.1" in out and "LINK_C_B=10.20.23.2" in out
              and "K31_LS_PEERS_C=A=10.20.13.2:19000,B=10.20.23.2:19001" in out,
              "netplan --mesh env format with /24, custom base and meet-port", out)

        rc, out = run_py("netplan.py", ["--mesh", "A,B,C", "--format", "yaml"])
        check(rc == 0 and "version: 2" in out and "mtu: 9000" in out and "link-local: []" in out
              and "ethtool -A" in out and "10.10.12.1/30" in out and "10.10.23.2/30" in out,
              "netplan --mesh yaml format: netplan v2, mtu 9000, link-local [], pause-frame note", out)

        rc, out = run_py("netplan.py", ["--mesh", "A,B,C,D", "--format", "text"])
        check(rc == 0 and all(f"10.10.{s}.0/30" in out for s in ("12", "13", "14", "23", "24", "34")),
              "netplan --mesh A,B,C,D generates all 6 non-overlapping subnets", out)

        for bad_args in (["--mesh", "A"], ["--mesh", "A,A"], ["--mesh", "A,Z"], ["--mesh", "A,B", "--prefix", "16"]):
            rc, out = run_py("netplan.py", bad_args)
            check(rc != 0 and "PROBLEM" in out, f"netplan --mesh rejects invalid args {bad_args}", out)

        # ---- 2. netplan.py --edge per-station mesh (fresh + configured + B/C symmetry + errors)
        fresh = os.path.join(top, "fresh")
        make_mesh_host(fresh, [
            ("mlx5_0", "enp1s0f0np0", "", 1, "4: ACTIVE"),
            ("mlx5_1", "enp1s0f1np1", "", 1, "4: ACTIVE"),
        ])
        rc, out = run_py("netplan.py", ["--role", "A", "--edge", "B:10.10.12.1/30:10.10.12.2",
                                        "--edge", "C:10.10.13.1/30:10.10.13.2"], root=fresh, bindir=bindir)
        check(rc == 0
              and "con-name duo-link-a-b ifname enp1s0f0np0 ipv4.method manual ipv4.addresses 10.10.12.1/30" in out
              and "con-name duo-link-a-c ifname enp1s0f1np1 ipv4.method manual ipv4.addresses 10.10.13.1/30" in out
              and "802-3-ethernet.mtu 9000 ethtool.pause-autoneg off ethtool.pause-rx on ethtool.pause-tx on" in out
              and "ipv4.never-default yes ipv6.method disabled" in out and "connection.autoconnect yes" in out
              and "say K31_LS_PEERS=B=10.10.12.2:18116@mlx5_0,C=10.10.13.2:18116@mlx5_1" in out,
              "netplan --edge fresh station A: deterministic NM profiles + K31_LS_PEERS", out)

        # configured stations A, B, C
        ha = os.path.join(top, "ha")
        make_mesh_host(ha, [
            ("mlx5_0", "enp1s0f0np0", "10.10.12.1", 1, "4: ACTIVE"),
            ("mlx5_1", "enp1s0f1np1", "10.10.13.1", 1, "4: ACTIVE"),
        ])
        rc, out = run_py("netplan.py", ["--role", "A", "--edge", "C:10.10.13.1/30:10.10.13.2",
                                        "--edge", "B:10.10.12.1/30:10.10.12.2"], root=ha, bindir=bindir)
        check(rc == 0 and "nothing to change" in out
              and "say K31_LS_PEERS=B=10.10.12.2:18116@mlx5_0:3,C=10.10.13.2:18116@mlx5_1:3" in out,
              "netplan --edge station A configured: canonical ascending order + @dev:gid", out)

        hb = os.path.join(top, "hb")
        make_mesh_host(hb, [
            ("mlx5_0", "enp1s0f0np0", "10.10.12.2", 1, "4: ACTIVE"),
            ("mlx5_1", "enp1s0f1np1", "10.10.23.1", 1, "4: ACTIVE"),
        ])
        rc, out = run_py("netplan.py", ["--edge", "C:10.10.23.1/30:10.10.23.2",
                                        "--edge", "A:10.10.12.2/30:10.10.12.1"], root=hb, bindir=bindir)
        check(rc == 0 and "say K31_LS_PEERS=A=10.10.12.2:18116@mlx5_0:3,C=10.10.23.2:18117@mlx5_1:3" in out,
              "netplan --edge station B (inferred role): accepter_ip & port symmetry", out)

        hc = os.path.join(top, "hc")
        make_mesh_host(hc, [
            ("mlx5_0", "enp1s0f0np0", "10.10.13.2", 1, "4: ACTIVE"),
            ("mlx5_1", "enp1s0f1np1", "10.10.23.2", 1, "4: ACTIVE"),
        ])
        rc, out = run_py("netplan.py", ["--role", "C", "--meet-port", "18116",
                                        "--edge", "A:10.10.13.2:10.10.13.1", "--edge", "B:10.10.23.2:10.10.23.1"],
                         root=hc, bindir=bindir)
        check(rc == 0 and "say K31_LS_PEERS=A=10.10.13.2:18116@mlx5_0:3,B=10.10.23.2:18117@mlx5_1:3" in out,
              "netplan --edge station C: accepts A on 18116, B on 18117", out)

        # subnet overlap, same local/peer IP, port collision, invalid role
        rc, out = run_py("netplan.py", ["--role", "A", "--edge", "B:10.10.12.1/24:10.10.12.2",
                                        "--edge", "C:10.10.12.5/24:10.10.12.6"], root=fresh, bindir=bindir)
        check(rc == 1 and "say PROBLEM overlapping subnets" in out, "netplan --edge rejects overlapping subnets", out)

        rc, out = run_py("netplan.py", ["--role", "A", "--edge", "B:10.10.12.1:10.10.12.1"], root=fresh, bindir=bindir)
        check(rc == 1 and "say PROBLEM" in out and "same" in out, "netplan --edge rejects local_ip == peer_ip", out)

        rc, out = run_py("netplan.py", ["--role", "I", "--edge", "B:10.10.12.1:10.10.12.2"], root=fresh, bindir=bindir)
        check(rc == 1 and "say PROBLEM" in out, "netplan --edge rejects invalid --role I", out)

        coll = os.path.join(top, "coll")
        make_mesh_host(coll, [("mlx5_0", "enp1s0f0np0", "10.10.12.1", 1, "4: ACTIVE")],
                       extra_gids=[("mlx5_0", "enp1s0f0np0", 5, "10.10.13.1")])
        rc, out = run_py("netplan.py", ["--role", "A", "--edge", "B:10.10.12.1/30:10.10.12.2",
                                        "--edge", "C:10.10.13.1/30:10.10.13.2"], root=coll, bindir=bindir)
        check(rc == 1 and "say PROBLEM" in out and "shares ConnectX port" in out,
              "netplan --edge detects ConnectX port collision", out)

        # legacy --link/--peer untouched
        rc, out = run_py("netplan.py", ["--link", "10.10.12.1", "--peer", "10.10.12.2",
                                        "--link2", "10.10.13.1", "--peer2", "10.10.13.2"], root=ha, bindir=bindir)
        check(rc == 0 and "say cable 1: 10.10.12.1 is already on enp1s0f0np0 (mlx5_0)" in out
              and "say cable 2: 10.10.13.1 is already on enp1s0f1np1 (mlx5_1)" in out
              and "K31_LS_PEERS" not in out, "netplan legacy --link/--link2 output preserved", out)

        # ---- 3. rdmaaddr.py resolve_peers & --check-peers
        spec_ok = "B=10.10.12.2:18116@mlx5_0:3,C=10.10.13.2:18116@mlx5_1:3"
        res = rdmaaddr.resolve_peers(spec_ok, ha)
        check(len(res) == 2 and all(r["ok"] for r in res) and res[0]["entry"].dev == "mlx5_0" and res[1]["entry"].dev == "mlx5_1",
              "rdmaaddr.resolve_peers valid @dev:gid", str(res))
        rc, out = run_py("rdmaaddr.py", ["--check-peers", spec_ok], root=ha)
        check(rc == 0 and "ok B 10.10.12.2:18116 mlx5_0 1 3" in out and "ok C 10.10.13.2:18116 mlx5_1 1 3" in out,
              "rdmaaddr --check-peers valid exits 0", out)
        rc, out = run_py("rdmaaddr.py", ["--check-peers", "B=10.10.12.2:18116@mlx5_0,C=10.10.13.2:18116"], root=ha)
        check(rc == 0 and "ok B" in out and "ok C" in out,
              "rdmaaddr --check-peers accepts @dev without :gid and routed without @dev", out)
        rc, out = run_py("rdmaaddr.py", ["--check-peers", "B=10.10.12.2:18116@mlx5_9:3"], root=ha)
        check(rc == 1 and "PROBLEM B" in out, "rdmaaddr --check-peers rejects unknown @dev", out)
        down_h = os.path.join(top, "down_h")
        make_mesh_host(down_h, [("mlx5_0", "enp1s0f0np0", "10.10.12.1", 0, "1: DOWN")])
        rc, out = run_py("rdmaaddr.py", ["--check-peers", "B=10.10.12.2:18116@mlx5_0:3"], root=down_h)
        check(rc == 1 and "PROBLEM B" in out and "DOWN" in out, "rdmaaddr --check-peers rejects DOWN port", out)

        # ---- 4. hostcheck.py --edge & --peers-env
        if os.path.exists(ping_log):
            os.unlink(ping_log)
        rc, out = run_py("hostcheck.py", [
            "full", "--skip", "gpus,host,docker,clock,direct,data",
            "--edge", "B:10.10.12.1:10.10.12.2", "--edge", "C:10.10.13.1:10.10.13.2",
            "--peers-env", spec_ok,
        ], root=ha, bindir=bindir)
        pings = open(ping_log).read() if os.path.exists(ping_log) else ""
        check(rc == 0
              and "fact edge_B_dev mlx5_0/1/gid3/enp1s0f0np0" in out
              and "fact edge_C_dev mlx5_1/1/gid3/enp1s0f1np1" in out
              and "fact edge_B_gbs 400" in out and "fact edge_C_gbs 400" in out
              and "fact edge_B_mtu 9000" in out and "fact edge_C_mtu 9000" in out
              and "fact edge_B_roce_mtu 4096" in out and "fact edge_C_roce_mtu 4096" in out
              and "fact edge_B_pause on" in out and "fact edge_C_pause on" in out
              and "ok all 2 peer links use distinct ConnectX ports (B=mlx5_0/1, C=mlx5_1/1)" in out
              and "ok K31_LS_PEERS matches all 2 peer links and local RDMA devices" in out
              and "-s 8972 10.10.12.2" in pings and "-s 8972 10.10.13.2" in pings,
              "hostcheck --edge + --peers-env full: facts, jumbo pings, distinct ports, K31_LS_PEERS ok", out)

        # shared ConnectX port -> warn (not PROBLEM)
        rc, out = run_py("hostcheck.py", [
            "quick", "--skip", "gpus,host,docker,clock,direct,data",
            "--edge", "B:10.10.12.1:10.10.12.2", "--edge", "C:10.10.13.1:10.10.13.2",
        ], root=coll, bindir=bindir)
        check(rc == 0 and "warn links to B and C share ConnectX port mlx5_0/1" in out,
              "hostcheck --edge warns when two peer links share a ConnectX port", out)

        # overlapping subnets -> PROBLEM
        rc, out = run_py("hostcheck.py", [
            "quick", "--skip", "gpus,host,docker,clock,direct,data",
            "--edge", "B:10.10.12.1/24:10.10.12.2", "--edge", "C:10.10.12.5/24:10.10.12.6",
        ], root=ha, bindir=bindir)
        check(rc == 1 and "PROBLEM links to B" in out and "overlapping subnets" in out,
              "hostcheck --edge reports PROBLEM on overlapping subnets", out)

        # --peers-env mismatch cases -> PROBLEM
        for tag, bad_spec in (
            ("missing peer C", "B=10.10.12.2:18116@mlx5_0:3"),
            ("wrong host IP", "B=10.10.99.2:18116@mlx5_0:3,C=10.10.13.2:18116@mlx5_1:3"),
            ("swapped @dev", "B=10.10.12.2:18116@mlx5_1:3,C=10.10.13.2:18116@mlx5_0:3"),
            ("wrong @dev:gid", "B=10.10.12.2:18116@mlx5_0:9,C=10.10.13.2:18116@mlx5_1:3"),
        ):
            rc, out = run_py("hostcheck.py", [
                "quick", "--skip", "gpus,host,docker,clock,direct,data",
                "--edge", "B:10.10.12.1:10.10.12.2", "--edge", "C:10.10.13.1:10.10.13.2",
                "--peers-env", bad_spec,
            ], root=ha, bindir=bindir)
            check(rc == 1 and "PROBLEM" in out, f"hostcheck --peers-env catches {tag}", out)

        # ---- 5. datasync.py sync_one, --target sequential & --parallel, --pull rejection, legacy compat
        orig_listing, orig_free = datasync.listing, datasync.free_bytes
        try:
            datasync.listing = lambda d, remote="": ({"a.bin": (1000, 10), "b.bin": (2000, 20)} if not remote else {})
            datasync.free_bytes = lambda d, remote="": 10**12

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = datasync.main(["--ssh", "ssh", "--addr", "10.10.12.2", "--other", "ssh B",
                                    "--pair", "/src=/dst", "--streams", "2", "--dry-run"])
            out_leg = buf.getvalue()
            check(rc == 0 and out_leg.startswith("0.0 GB in 1 folder(s);") and "2 rsync streams over 10.10.12.2 (dry run" in out_leg
                  and "[B]" not in out_leg,
                  "datasync legacy CLI: no prefix, exact stdout format preserved", out_leg)

            t_b = json.dumps({"label": "B", "ssh": "ssh", "addrs": ["10.10.12.2"], "other": "ssh B",
                              "pairs": ["/src=/dstB"], "manifest": ""})
            t_c = json.dumps({"label": "C", "ssh": "ssh", "addrs": ["10.10.13.2"], "other": "ssh C",
                              "pairs": [["/src", "/dstC"]], "manifest": ""})

            # sequential (--parallel 1)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = datasync.main(["--target", t_b, "--target", t_c, "--parallel", "1", "--streams", "2", "--dry-run"])
            out_seq = buf.getvalue()
            lines_seq = out_seq.splitlines()
            check(rc == 0 and all(l.startswith(("[B] ", "[C] ")) for l in lines_seq)
                  and any(l.startswith("[B] 2 rsync streams over 10.10.12.2") for l in lines_seq)
                  and any(l.startswith("[C] 2 rsync streams over 10.10.13.2") for l in lines_seq),
                  "datasync --target sequential (--parallel 1): [B] and [C] prefixed cleanly", out_seq)

            # parallel (--parallel 2)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = datasync.main(["--target", t_b, "--target", t_c, "--parallel", "2", "--streams", "2", "--dry-run"])
            out_par = buf.getvalue()
            lines_par = out_par.splitlines()
            check(rc == 0 and len(lines_par) == len(lines_seq)
                  and all(l.startswith(("[B] ", "[C] ")) for l in lines_par)
                  and any(l.startswith("[B] 2 rsync streams over 10.10.12.2") for l in lines_par)
                  and any(l.startswith("[C] 2 rsync streams over 10.10.13.2") for l in lines_par),
                  "datasync --target --parallel 2: thread-safe [B]/[C] line prefixing", out_par)

            # --pull with >1 target rejected
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = datasync.main(["--target", t_b, "--target", t_c, "--pull", "--dry-run"])
            check(rc == 1 and "PROBLEM --pull requires a single source station" in buf.getvalue(),
                  "datasync --pull with >1 target rejected", buf.getvalue())

            # --pull with 1 target accepted
            datasync.listing = lambda d, remote="": ({"a.bin": (1000, 10)} if remote else {})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = datasync.main(["--target", t_b, "--pull", "--dry-run"])
            check(rc == 0 and "[B] 0.0 GB in 1 folder(s);" in buf.getvalue(),
                  "datasync --pull with 1 target succeeds", buf.getvalue())

            # invalid JSON target rejected
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = datasync.main(["--target", "{bad-json"])
            check(rc == 1 and "PROBLEM invalid --target" in buf.getvalue(),
                  "datasync rejects malformed --target JSON", buf.getvalue())
        finally:
            datasync.listing, datasync.free_bytes = orig_listing, orig_free
    finally:
        shutil.rmtree(top, ignore_errors=True)
    print("MESH NET CPU: ALL PASS" if not FAIL else f"MESH NET CPU: FAIL {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
