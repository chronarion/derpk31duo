"""Part 4D end-to-end CPU tests for derpk31trio ops: trio.env profile, 3-station duo.sh mesh orchestration,
and N-way inspection/diagnostic tools (CPU only; runs on host and inside the vLLM serving image):
  python3 -I duo/test_trio_ops_cpu.py          -> "TRIO OPS CPU: ALL PASS"

Covers:
  1. engine/profiles/trio.env profile resolution:
     - default 256K context & CONTEXT=1M
     - K31_LS_DEV2 rejected (fail-closed)
     - K31_PROMPT_ROWS_SPLIT=kda and =1 rejected (fail-closed)
     - K31_PROMPT_ROWS_SPLIT=dsa default, K31_BANK_OWN=1, K31_RANK per A/B/C, unset K31_BANK_MAP
  2. duo.sh multi-station orchestration across 3 fake stations (A, B, C) with a multi-host SSH stub:
     - check: all-ok across A/B/C, MTU mismatch on B-C edge, driver mismatch on C,
       ALONE=A,B,C vs half store on C, and clock skew detection
     - _engine_mesh up for A, B, and C: K31_LS_RANKS=3, ascending K31_LS_PEERS with distinct @dev:gid
       and canonical edge ports (A-B=18116, A-C=18116, B-C=18117), K31_LS_VSPLIT_DEV/K31_LS_DEV2/
       K31_DUO_DEV/K31_DUO_GID unset, coordinator-facing HOST & K31_DUO_CTL, K31_RANK per role
     - net (per-station commands + K31_LS_PEERS for A/B/C), sync (gated on rsync),
       up (front.py --engines/--ctls/--roles/--homes + remote engine.state=failed abort via down),
       status, logs B & logs C, down
  3. N-way diagnostic tools (lsdump.py, lsstamps.py, lsphase.py, reslayers.py, status.py):
     - 3-station synthetic inputs and 2-station backward compatibility on all 5 tools
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PROFILES = os.path.join(REPO, "engine", "profiles")
sys.path.insert(0, HERE)
import test_hostcheck_cpu as T  # noqa: E402

FAIL = []

# Canonical K_3 triangle mesh links matching trio.example.env
MESH_LINKS = {
    "A": [("B", "10.10.12.1", "10.10.12.2", "mlx5_0", "enp1s0f0np0"),
          ("C", "10.10.13.1", "10.10.13.2", "mlx5_1", "enp1s0f1np1")],
    "B": [("A", "10.10.12.2", "10.10.12.1", "mlx5_0", "enp1s0f0np0"),
          ("C", "10.10.23.1", "10.10.23.2", "mlx5_1", "enp1s0f1np1")],
    "C": [("A", "10.10.13.2", "10.10.13.1", "mlx5_0", "enp1s0f0np0"),
          ("B", "10.10.23.2", "10.10.23.1", "mlx5_1", "enp1s0f1np1")],
}


def check(ok, what, out=""):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAIL.append(what)
        if out:
            print("      " + str(out).replace("\n", "\n      ")[:3000], flush=True)


def make_store(d, layers=92, half=False, size=1 << 16):
    """Create a synthetic record store. When half=True, half of the layer files are pure sparse holes so
    os.lseek(SEEK_HOLE) < st_size detects holes reliably on both Linux (ext4/xfs/tmpfs) and macOS (APFS)."""
    os.makedirs(d, exist_ok=True)
    cut = layers // 2
    for i in range(1, layers + 1):
        for ext in ("hi2", "lo2"):
            with open(os.path.join(d, f"L{i:02d}.{ext}"), "wb") as f:
                if half and i > cut:
                    f.truncate(size)
                else:
                    f.write(b"\1" * size)


def ensure_portable_bins(bindir):
    """Provide lightweight fallbacks ONLY when missing from host /usr/bin:/bin (e.g. macOS lacks setsid
    and keeps sha256sum in /sbin). On Linux, real /usr/bin tools are untouched."""
    if not shutil.which("setsid", path="/usr/bin:/bin"):
        T.w(bindir, "/setsid", '#!/bin/bash\nexec "$@"\n', 0o755)
    if not shutil.which("sha256sum", path="/usr/bin:/bin"):
        if os.path.exists("/sbin/sha256sum"):
            T.w(bindir, "/sha256sum", '#!/bin/bash\nexec /sbin/sha256sum "$@"\n', 0o755)
        else:
            T.w(bindir, "/sha256sum", '#!/bin/bash\nexec shasum -a 256 "$@"\n', 0o755)


def make_mesh_host_tree(root, role, tuned=True, mtu_by_peer=None):
    """Build a fake GB300 host sysfs/proc/etc tree for station `role` in the K_3 triangle."""
    T.host(root, tuned=tuned, cable2=False)
    ib_dir = os.path.join(root, "sys/class/infiniband")
    if os.path.isdir(ib_dir):
        shutil.rmtree(ib_dir)
    net_dir = os.path.join(root, "sys/class/net")
    if os.path.isdir(net_dir):
        shutil.rmtree(net_dir)
    route_lines = [
        "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n",
        T.route_line("eth0", "0.0.0.0", "0.0.0.0").replace("\t00000000\t0001", "\t0101A8C0\t0003", 1),
    ]
    mtu_by_peer = mtu_by_peer or {}
    for peer, local_ip, _peer_ip, dev, nd in MESH_LINKS[role]:
        mtu = mtu_by_peer.get(peer, 9000 if tuned else 1500)
        T.rdma_port(root, dev, nd, local_ip, mtu=mtu)
        os.makedirs(os.path.join(root, f"sys/class/infiniband/{dev}/device/net/{nd}"), exist_ok=True)
        T.w(root, f"/sys/class/net/{nd}/carrier", "1\n")
        octs = local_ip.split(".")
        route_lines.append(T.route_line(nd, f"{octs[0]}.{octs[1]}.{octs[2]}.0", "255.255.255.252"))
    T.w(root, "/proc/net/route", "".join(route_lines))


def make_station(top, role, tuned=True, half=False, driver="615.71.09", mtu_by_peer=None, k31_fail=False):
    """Create one fake station home with duo.sh, duo/ helpers, fake host tree, model data, and tool stubs."""
    home = os.path.join(top, role.lower())
    code = os.path.join(home, "duo")
    os.makedirs(os.path.join(code, "duo"))
    for d in ("engine", "sidecar", "tools", "third_party", "docs"):
        os.makedirs(os.path.join(code, d), exist_ok=True)
    shutil.copy(os.path.join(REPO, "duo.sh"), code)
    for f in ("rdmaaddr.py", "hostcheck.py", "datasync.py", "netplan.py", "status.py"):
        shutil.copy(os.path.join(HERE, f), os.path.join(code, "duo"))
    T.w(code, "/build.sh", "#!/bin/bash\n", 0o755)
    T.w(code, "/duo/build.sh", "#!/bin/bash\n", 0o755)
    for f in ("README.md", "LICENSE", "NOTICE", "pair.example.env", "trio.example.env", "config.example.env"):
        T.w(code, "/" + f, f + "\n")
    k31_up_body = (
        'if [ "$1" = down ]; then\n'
        '  echo "down" > "$(dirname "$0")/../k31-down.txt"\n'
        '  rm -f "$(dirname "$0")/../k31-up.flag"\n'
        '  exit 0\n'
        'fi\n'
        'env | grep -E "^(K31_|NAME=|BAND_SEG=|HOST=|PORT=|VISION|CONTEXT|PROFILE)" | sort > "$(dirname "$0")/../k31-env.txt"\n'
        'echo "k31.sh $*"\n'
    )
    if k31_fail:
        k31_up_body += 'echo "synthetic k31 boot failure on station"\nexit 1\n'
    else:
        k31_up_body += 'touch "$(dirname "$0")/../k31-up.flag"\nexit 0\n'
    T.w(code, "/engine/k31.sh", "#!/bin/bash\n" + k31_up_body, 0o755)
    root = os.path.join(home, "host")
    make_mesh_host_tree(root, role, tuned=tuned, mtu_by_peer=mtu_by_peer)
    data = os.path.join(home, "models")
    make_store(os.path.join(data, "store"), half=half)
    for k in ("stripped", "drafter", "means"):
        os.makedirs(os.path.join(data, k), exist_ok=True)
    T.w(code, "/config.env",
        f"MODEL={data}/stripped\nHI2_DIR={data}/store\nDRAFT={data}/drafter\nMEANS_DIR={data}/means\n")
    bindir = os.path.join(home, "bin")
    T.stubs(bindir, tuned=tuned)
    ensure_portable_bins(bindir)
    T.w(bindir, "/nvidia-smi",
        '#!/bin/bash\ncase "$*" in *query-compute-apps*) exit 0;; esac\n'
        f'echo "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, {T.RTX_UUID}, Enabled, {driver}, 00000004:01:00.0"\n'
        f'echo "NVIDIA GB300, {T.GB_UUID}, Enabled, {driver}, 00000009:06:00.0"\n', 0o755)
    dd_line = (f"[k31] K31_LS={role}: GPU memory: K31_LS_DD=1, every region through Data Direct (never both: one "
               "ordering domain): 4 region(s) through Data Direct, 0 plain dma-buf (x)")
    T.w(bindir, "/docker",
        '#!/bin/bash\ncase "$1 $2" in\n'
        '  "image inspect") case "$*" in *"{{.Id}}"*) echo sha256:0123456789abcdef;; esac; exit 0;;\n'
        '  "inspect -f") exit 1;;\n'
        '  "info "*|"info") echo " CDI spec directories:"; echo " Discovered Devices:"; '
        f'echo "  cdi: nvidia.com/gpu={T.GB_UUID}";;\n'
        f'  "logs "*) echo "LOG-STATION-{role}"; echo "{dd_line}";;\n'
        'esac\nexit 0\n', 0o755)
    T.w(bindir, "/nmcli", '#!/bin/bash\necho "Wired connection 1"\n', 0o755)
    return {"role": role, "home": home, "code": code, "root": root, "bin": bindir, "data": data}


def install_multi_ssh(stations):
    """Install a multi-host ssh stub on station A routing station-b/station-c and cable IPs to B/C."""
    sa, sb, sc = stations["A"], stations["B"], stations["C"]
    script = (
        "#!/bin/bash\n"
        'if [ "$1" = -G ]; then\n'
        '  printf "user tester\\nhostname %s\\nport 22\\nidentityfile ~/.ssh/none\\n" "$2"\n'
        "  exit 0\n"
        "fi\n"
        "while [ $# -gt 0 ]; do\n"
        '  case "$1" in\n'
        "    -[oplicFJbeLRDWwSOQEm]) shift 2;;\n"
        "    -*) shift;;\n"
        "    *) break;;\n"
        "  esac\n"
        "done\n"
        'host=$1; shift\n'
        'case "$host" in\n'
        f'  station-b|10.10.12.2|10.10.23.1) th={sb["home"]}; tr={sb["root"]}; tb={sb["bin"]};;\n'
        f'  station-c|10.10.13.2|10.10.23.2) th={sc["home"]}; tr={sc["root"]}; tb={sc["bin"]};;\n'
        f'  station-a|10.10.12.1|10.10.13.1) th={sa["home"]}; tr={sa["root"]}; tb={sa["bin"]};;\n'
        '  *) echo "ssh: unknown host $host" >&2; exit 255;;\n'
        "esac\n"
        'cd "$th" && exec env -u CONTEXT -u KV_FORMAT -u KV_DRAFT -u PROFILE -u CLUSTER_ENV -u STATIONS -u ROLE '
        'HOME="$th" DUO_SYSROOT="$tr" DUO_PAGESIZE=65536 PATH="$tb:/usr/bin:/bin" bash -c "$*"\n'
    )
    T.w(sa["bin"], "/ssh", script, 0o755)


def write_trio_env(code, alone="all", role="A"):
    T.w(code, "/trio.env",
        "STATIONS=\"A B C\"\n"
        f"ROLE={role}\n"
        "PROFILE=trio\n"
        "SSH_B=station-b\n"
        "DIR_B=duo\n"
        "SSH_C=station-c\n"
        "DIR_C=duo\n"
        "LINK_A_B=10.10.12.1\n"
        "LINK_B_A=10.10.12.2\n"
        "LINK_A_C=10.10.13.1\n"
        "LINK_C_A=10.10.13.2\n"
        "LINK_B_C=10.10.23.1\n"
        "LINK_C_B=10.10.23.2\n"
        "SERVE_HOST=127.0.0.1\n"
        "SERVE_PORT=8113\n"
        f"ALONE={alone}\n"
        "ENGINE_PORT=18114\n")


def run_duo(st, *args, env=None, timeout=120):
    e = {
        "HOME": st["home"],
        "PATH": st["bin"] + ":/usr/bin:/bin",
        "DUO_SYSROOT": st["root"],
        "DUO_PAGESIZE": "65536",
    }
    e.update(env or {})
    r = subprocess.run(["bash", os.path.join(st["code"], "duo.sh")] + list(args),
                       cwd=st["code"], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode, r.stdout.decode(errors="replace")


# -------------------------------------------------------------------------------------- 1. trio.env profile
def test_trio_profile():
    keys = ("K31_LS_RANKS", "K31_LS_SPLIT", "K31_HBM_MAP", "K31_BAND_MAP", "K31_BANK_MAP", "K31_BANK",
            "K31_BANK_OWN", "K31_RANK", "K31_PROMPT_ROWS_SPLIT", "K31_LS_DEV2", "K31_LS_GID2",
            "KV_BYTES", "KV_DRAFT", "K31_RES_PROMPT_NB", "K31_PROMPT_JOIN", "K31_PROMPT_FOLD")

    def source_trio(extra=None):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("K31_") and k not in ("CONTEXT", "KV_BYTES", "KV_DRAFT", "MAX_SEQS", "MAXLEN")}
        if extra:
            env.update(extra)
        dump = "; ".join(f'echo "{k}=${{{k}:-}}"' for k in keys)
        r = subprocess.run(["bash", "-c", f". ./trio.env && {{ {dump}; }}"],
                           cwd=PROFILES, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        vals = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
        return r.returncode, vals, r.stdout

    rc, v, out = source_trio()
    check(rc == 0 and v.get("K31_LS_RANKS") == "3" and v.get("K31_LS_SPLIT") == "uniform:3"
          and v.get("K31_HBM_MAP") == "/engine/profiles/hbm-map-trio.json"
          and v.get("K31_BAND_MAP") == "/engine/profiles/band-map-trio.json"
          and v.get("K31_PROMPT_ROWS_SPLIT") == "dsa" and v.get("K31_BANK_OWN") == "1"
          and v.get("K31_BANK_MAP") == "" and v.get("K31_BANK") == "300"
          and v.get("K31_LS_DEV2") == "" and v.get("K31_RANK") == "/rank/rank-pass1-own-trio-A.json"
          and v.get("KV_BYTES") == "18360565760" and v.get("KV_DRAFT") == "fp8"
          and v.get("K31_PROMPT_JOIN") == "4096",
          "trio.env default 256K: N=3, uniform:3, dsa split, BANK_OWN=1, zero BANK_MAP, fp8 draft KV", out)

    rc, v, out = source_trio({"CONTEXT": "1M"})
    check(rc == 0 and v.get("KV_BYTES") == "23622320128" and v.get("KV_DRAFT") == "bf16"
          and v.get("K31_PROMPT_JOIN") == "" and v.get("K31_PROMPT_ROWS_SPLIT") == "dsa"
          and v.get("K31_BANK_MAP") == "" and v.get("K31_BANK_OWN") == "1",
          "trio.env CONTEXT=1M: 22 GiB KV_BYTES, bf16 KV_DRAFT, no PROMPT_JOIN, dsa split", out)

    for role in ("A", "B", "C"):
        rc, v, out = source_trio({"K31_LS": role})
        check(rc == 0 and v.get("K31_RANK") == f"/rank/rank-pass1-own-trio-{role}.json"
              and v.get("K31_BANK_MAP") == "" and v.get("K31_BANK_OWN") == "1",
              f"trio.env K31_LS={role}: K31_RANK=/rank/rank-pass1-own-trio-{role}.json, zero K31_BANK_MAP", out)

    rc, _, out = source_trio({"K31_LS_DEV2": "mlx5_1"})
    check(rc != 0 and "K31_LS_DEV2" in out and "K31_LS_PEERS" in out,
          "trio.env rejects K31_LS_DEV2 (fail-closed)", out)

    for bad in ("kda", "1"):
        rc, _, out = source_trio({"K31_PROMPT_ROWS_SPLIT": bad})
        check(rc != 0 and "unsupported for N > 2" in out,
              f"trio.env rejects K31_PROMPT_ROWS_SPLIT={bad} (fail-closed)", out)

    rc, v, out = source_trio()                           # 1.9's prompt fold: duo.env's default, not trio.env's
    check(rc == 0 and v.get("K31_PROMPT_FOLD", "") in ("", "0"), "trio.env leaves 1.9's prompt fold off by default", out)
    rc, _, out = source_trio({"K31_PROMPT_FOLD": "1"})
    check(rc != 0 and "K31_PROMPT_FOLD=1" in out and "two stations only" in out,
          "trio.env rejects K31_PROMPT_FOLD=1 (fail-closed: measured with two stations only)", out)
    rc, v, out = source_trio({"K31_PROMPT_FOLD": "0"})
    check(rc == 0, "trio.env takes K31_PROMPT_FOLD=0", out)


# -------------------------------------------------------------------------------------- 2. 3-station duo.sh
def test_duosh_mesh():
    top = tempfile.mkdtemp(prefix="trio-ops-")
    try:
        stations = {r: make_station(top, r) for r in ("A", "B", "C")}
        install_multi_ssh(stations)
        sa, sb, sc = stations["A"], stations["B"], stations["C"]
        write_trio_env(sa["code"], alone="all")

        # 2a. check: all-ok across A, B, C
        rc, out = run_duo(sa, "check")
        check(rc == 0 and "this station (A)" in out and "station B" in out and "station C" in out
              and "all stations" in out and "everything is in place" in out
              and "PROBLEM" not in out and "warn " not in out,
              "duo.sh check (3 stations): all-ok across A, B, C", out)

        # 2b. check: MTU mismatch on B-C edge
        T.w(sc["root"], "/sys/class/net/enp1s0f1np1/mtu", "1500\n")
        rc, out = run_duo(sa, "check")
        check(rc == 0 and "warn link B-C has different MTUs (9000 on B, 1500 on C)" in out,
              "duo.sh check: MTU mismatch on B-C edge warns cleanly", out)
        T.w(sc["root"], "/sys/class/net/enp1s0f1np1/mtu", "9000\n")

        # 2c. check: driver mismatch on C
        T.w(sc["bin"], "/nvidia-smi",
            '#!/bin/bash\ncase "$*" in *query-compute-apps*) exit 0;; esac\n'
            f'echo "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, {T.RTX_UUID}, Enabled, 615.80.01, 00000004:01:00.0"\n'
            f'echo "NVIDIA GB300, {T.GB_UUID}, Enabled, 615.80.01, 00000009:06:00.0"\n', 0o755)
        rc, out = run_duo(sa, "check")
        check(rc == 0 and "warn the stations run different NVIDIA drivers" in out and "C=615.80.01" in out,
              "duo.sh check: driver mismatch on C warns cleanly", out)
        T.w(sc["bin"], "/nvidia-smi",
            '#!/bin/bash\ncase "$*" in *query-compute-apps*) exit 0;; esac\n'
            f'echo "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, {T.RTX_UUID}, Enabled, 615.71.09, 00000004:01:00.0"\n'
            f'echo "NVIDIA GB300, {T.GB_UUID}, Enabled, 615.71.09, 00000009:06:00.0"\n', 0o755)

        # 2d. check: ALONE=A,B,C vs half store on C, then ALONE=A,B passes
        shutil.rmtree(os.path.join(sc["data"], "store"))
        make_store(os.path.join(sc["data"], "store"), half=True)
        write_trio_env(sa["code"], alone="A,B,C")
        rc, out = run_duo(sa, "check")
        check(rc != 0 and "PROBLEM ALONE=A,B,C lets station(s) (C) go on alone" in out and "set ALONE=A,B" in out,
              "duo.sh check: ALONE=A,B,C with half store on C -> PROBLEM suggesting ALONE=A,B", out)
        write_trio_env(sa["code"], alone="A,B")
        rc, out = run_duo(sa, "check")
        check(rc == 0 and "ok ALONE=A,B: only stations with the whole record store (A,B) go on alone" in out,
              "duo.sh check: ALONE=A,B with half store on C -> passes", out)
        shutil.rmtree(os.path.join(sc["data"], "store"))
        make_store(os.path.join(sc["data"], "store"), half=False)
        write_trio_env(sa["code"], alone="all")

        # 2e. check: clock skew detection on C
        T.w(sc["bin"], "/date",
            f'#!/bin/bash\nexec {sys.executable} -c "import time; print(f\'{{time.time() + 5.0:.3f}}\')"\n', 0o755)
        rc, out = run_duo(sa, "check")
        check(rc == 0 and "warn station A and station C clocks are" in out and "s apart" in out,
              "duo.sh check: clock skew on C detected and warned", out)
        os.unlink(os.path.join(sc["bin"], "date"))

        # 2f. _engine_mesh up for A, B, and C
        engine_cases = [
            ("A", "10.10.12.1",
             ["--edge", "C:10.10.13.1:10.10.13.2:10.10.13.2:18116",
              "--edge", "B:10.10.12.1:10.10.12.2:10.10.12.2:18116"],
             "B=10.10.12.2:18116@mlx5_0:3,C=10.10.13.2:18116@mlx5_1:3"),
            ("B", "10.10.12.2",
             ["--edge", "A:10.10.12.2:10.10.12.1:10.10.12.2:18116",
              "--edge", "C:10.10.23.1:10.10.23.2:10.10.23.2:18117"],
             "A=10.10.12.2:18116@mlx5_0:3,C=10.10.23.2:18117@mlx5_1:3"),
            ("C", "10.10.13.2",
             ["--edge", "B:10.10.23.2:10.10.23.1:10.10.23.2:18117",
              "--edge", "A:10.10.13.2:10.10.13.1:10.10.13.2:18116"],
             "A=10.10.13.2:18116@mlx5_0:3,B=10.10.23.2:18117@mlx5_1:3"),
        ]
        polluted = {
            "PROFILE": "trio",
            "K31_LS_VSPLIT_DEV": "mlx5_9",
            "K31_LS_DEV2": "mlx5_8",
            "K31_LS_GID2": "9",
            "K31_DUO_DEV": "mlx5_7",
            "K31_DUO_GID": "7",
            "K31_LS_PEER": "1.2.3.4:18116",
        }
        for role, host_ip, edge_args, want_peers in engine_cases:
            st = stations[role]
            rc, out = run_duo(st, "_engine_mesh", "up", role, "3", host_ip, *edge_args, env=polluted)
            k31_env_path = os.path.join(st["code"], "k31-env.txt")
            env_txt = open(k31_env_path).read() if os.path.exists(k31_env_path) else ""
            env_map = dict(line.split("=", 1) for line in env_txt.splitlines() if "=" in line)
            up_log = open(os.path.join(st["code"], "state/logs/engine-up.log")).read()
            check(rc == 0
                  and env_map.get("K31_LS") == role
                  and env_map.get("K31_LS_RANKS") == "3"
                  and env_map.get("K31_LS_PEERS") == want_peers
                  and env_map.get("HOST") == host_ip
                  and env_map.get("PORT") == "18114"
                  and env_map.get("K31_DUO_CTL") == f"{host_ip}:18115"
                  and env_map.get("K31_RANK") == f"/rank/rank-pass1-own-trio-{role}.json"
                  and "K31_LS_VSPLIT_DEV" not in env_map
                  and "K31_LS_DEV2" not in env_map
                  and "K31_LS_GID2" not in env_map
                  and "K31_DUO_DEV" not in env_map
                  and "K31_DUO_GID" not in env_map
                  and "K31_LS_PEER" not in env_map
                  and "k31.sh up trio" in up_log,
                  f"_engine_mesh up {role}: K31_LS_RANKS=3, canonical K31_LS_PEERS, unset legacy vars, HOST/CTL/RANK",
                  f"rc={rc}\nout={out}\nenv={env_txt}\nlog={up_log}")

        # 2g. net: prints per-station commands + K31_LS_PEERS for A, B, C
        rc, out = run_duo(sa, "net")
        check(rc == 0
              and "this station (A)" in out and "station B" in out and "station C" in out
              and "K31_LS_PEERS=B=10.10.12.2:18116@mlx5_0:3,C=10.10.13.2:18116@mlx5_1:3" in out
              and "K31_LS_PEERS=A=10.10.12.2:18116@mlx5_0:3,C=10.10.23.2:18117@mlx5_1:3" in out
              and "K31_LS_PEERS=A=10.10.13.2:18116@mlx5_0:3,B=10.10.23.2:18117@mlx5_1:3" in out
              and "Data Direct" in out,
              "duo.sh net (3 stations): per-station output + canonical K31_LS_PEERS for A, B, C", out)

        # 2h. sync (gated on rsync)
        if shutil.which("rsync"):
            shutil.rmtree(sb["code"])
            shutil.rmtree(sc["code"])
            T.w(sa["code"], "/state/vllm/deep_gemm/cache/k.1/kernel.cubin", "dg-cache")
            rc, out = run_duo(sa, "sync")
            check(rc == 0
                  and os.path.exists(os.path.join(sb["code"], "duo.sh"))
                  and os.path.exists(os.path.join(sc["code"], "duo.sh"))
                  and os.path.exists(os.path.join(sb["code"], "config.env"))
                  and os.path.exists(os.path.join(sc["code"], "config.env"))
                  and os.path.exists(os.path.join(sb["code"], "state/vllm/deep_gemm/cache/k.1/kernel.cubin"))
                  and os.path.exists(os.path.join(sc["code"], "state/vllm/deep_gemm/cache/k.1/kernel.cubin"))
                  and "all stations have the same code, built" in out,
                  "duo.sh sync (3 stations): code, config.env, build, and GPU cache copied to B & C", out)
            # restore each remote station's own model paths in config.env for up/check
            for st in (sb, sc):
                d = st["data"]
                T.w(st["code"], "/config.env",
                    f"MODEL={d}/stripped\nHI2_DIR={d}/store\nDRAFT={d}/drafter\nMEANS_DIR={d}/means\n")
        else:
            print("SKIP duo.sh sync (no rsync here)", flush=True)

        # Pre-build all 3 stations so same_code_mesh is true (allows up/status/logs/down even without rsync)
        for st in (sa, sb, sc):
            rc_b, out_b = run_duo(st, "_build")
            check(rc_b == 0, f"_build on station {st['role']} succeeds", out_b)

        # 2i. up (happy path): verifies front.py --engines/--ctls/--roles A,B,C --homes A,B,C
        front_flag = os.path.join(top, "front-started")
        front_args_file = os.path.join(top, "front-args.txt")
        health_json = json.dumps({
            "state": "LOCK",
            "ready": True,
            "down": [],
            "in_flight": 0,
            "engines": {
                r: {"seq": 120, "tally": {"lockstep": [0, 0, 0, 0, 0], "after_leaving": [0, 0, 0, 0, 0]}}
                for r in ("A", "B", "C")
            },
            "log": [],
            "counters": {"requests": 5, "failed": 0, "same": 5, "differ": 0, "left_lockstep": 0},
        })
        dd_a = ("[k31] K31_LS=A: GPU memory: K31_LS_DD=1, every region through Data Direct (never both: one "
                "ordering domain): 4 region(s) through Data Direct, 0 plain dma-buf (x)")
        T.w(sa["bin"], "/docker",
            '#!/bin/bash\ncase "$1 $2" in\n'
            '  "image inspect") case "$*" in *"{{.Id}}"*) echo sha256:0123456789abcdef;; esac; exit 0;;\n'
            '  "inspect -f") exit 1;;\n'
            '  "info "*|"info") echo " CDI spec directories:"; echo " Discovered Devices:"; '
            f'echo "  cdi: nvidia.com/gpu={T.GB_UUID}";;\n'
            f'  "logs "*) echo "LOG-STATION-A"; echo "{dd_a}";;\n'
            f'  "run "*) printf "%s\\n" "$@" > {front_args_file}; touch {front_flag};;\n'
            f'  "rm "*) rm -f {front_flag};;\n'
            'esac\nexit 0\n', 0o755)
        for st in (sa, sb, sc):
            p = os.path.join(st["code"], "k31-up.flag")
            if os.path.exists(p):
                os.unlink(p)
        fa, fb, fc = (os.path.join(st["code"], "k31-up.flag") for st in (sa, sb, sc))
        T.w(sa["bin"], "/curl",
            '#!/bin/bash\nurl=${@: -1}\n'
            'case "$*" in\n'
            '  *http_code*)\n'
            '    case "$url" in\n'
            f'      *:8113/duo/health) [ -f {front_flag} ] && printf 200 || printf 000;;\n'
            f'      http://10.10.12.1:18114/health) [ -f {fa} ] && printf 200 || printf 000;;\n'
            f'      http://10.10.12.2:18114/health) [ -f {fb} ] && printf 200 || printf 000;;\n'
            f'      http://10.10.13.2:18114/health) [ -f {fc} ] && printf 200 || printf 000;;\n'
            '      *) printf 000;;\n'
            '    esac;;\n'
            '  *)\n'
            '    case "$url" in\n'
            f'      *:8113/duo/health) [ -f {front_flag} ] && printf \'%s\\n\' \'{health_json}\';;\n'
            '    esac;;\n'
            'esac\nexit 0\n', 0o755)
        rc, out = run_duo(sa, "up")
        fargs = open(front_args_file).read().splitlines() if os.path.exists(front_args_file) else []
        fargs_str = " ".join(fargs)
        check(rc == 0
              and "starting all 3 engines" in out
              and "all 3 engines are up" in out
              and "ready on http://127.0.0.1:8113" in out
              and "this station (A):  Data Direct on all 4 regions" in out
              and "station B:           Data Direct on all 4 regions" in out
              and "station C:           Data Direct on all 4 regions" in out
              and "--engines http://10.10.12.1:18114,http://10.10.12.2:18114,http://10.10.13.2:18114" in fargs_str
              and "--ctls http://10.10.12.1:18115,http://10.10.12.2:18115,http://10.10.13.2:18115" in fargs_str
              and "--roles A,B,C" in fargs_str
              and "--homes A,B,C" in fargs_str
              and " --a " not in fargs_str,
              "duo.sh up (3 stations): launches all 3 engines & front.py --engines/--ctls/--roles/--homes",
              f"rc={rc}\nout={out}\nfargs={fargs_str}")

        # 2j. status, logs B, logs C, down
        rc, out = run_duo(sa, "status")
        check(rc == 0 and "serving, all 3 stations as one" in out
              and "this station" in out and "station B" in out and "station C" in out
              and "Data Direct on all 4 regions" in out,
              "duo.sh status (3 stations): renders 3-station lockstep health + Data Direct paths", out)

        rc_lb, out_lb = run_duo(sa, "logs", "B", "20")
        rc_lc, out_lc = run_duo(sa, "logs", "C", "20")
        check(rc_lb == 0 and "LOG-STATION-B" in out_lb and rc_lc == 0 and "LOG-STATION-C" in out_lc,
              "duo.sh logs B & logs C: fetches remote station logs cleanly", out_lb + out_lc)

        for st in (sa, sb, sc):
            p = os.path.join(st["code"], "k31-down.txt")
            if os.path.exists(p):
                os.unlink(p)
        rc, out = run_duo(sa, "down")
        check(rc == 0 and "stopped" in out
              and all(os.path.exists(os.path.join(st["code"], "k31-down.txt")) for st in (sa, sb, sc))
              and not os.path.exists(front_flag),
              "duo.sh down (3 stations): stops front and all 3 engines", out)

        # 2k. up abort when remote station C fails (engine.state=failed -> down_mesh called)
        T.w(sc["code"], "/engine/k31.sh",
            '#!/bin/bash\n'
            'if [ "$1" = down ]; then echo "down" > "$(dirname "$0")/../k31-down.txt"; exit 0; fi\n'
            'echo "synthetic C failure in engine-up"\nexit 1\n', 0o755)
        for st in (sa, sb, sc):
            for fn in ("k31-up.flag", "k31-down.txt"):
                p = os.path.join(st["code"], fn)
                if os.path.exists(p):
                    os.unlink(p)
            # re-stamp build so same_code_mesh stays true despite k31.sh edit on C
        # keep code_hash identical by matching k31.sh failure via env or rewriting k31.sh identically on A/B/C
        k31_role_aware = (
            '#!/bin/bash\n'
            'if [ "$1" = down ]; then\n'
            '  echo "down" > "$(dirname "$0")/../k31-down.txt"\n'
            '  rm -f "$(dirname "$0")/../k31-up.flag"\n'
            '  exit 0\n'
            'fi\n'
            'if [ "${K31_LS:-}" = C ]; then\n'
            '  echo "synthetic C failure in engine-up"\n'
            '  exit 1\n'
            'fi\n'
            'touch "$(dirname "$0")/../k31-up.flag"\n'
            'exit 0\n'
        )
        for st in (sa, sb, sc):
            T.w(st["code"], "/engine/k31.sh", k31_role_aware, 0o755)
            rc_b, out_b = run_duo(st, "_build")
            check(rc_b == 0, f"_build before failure-abort test on {st['role']}", out_b)
        rc, out = run_duo(sa, "up")
        c_state = open(os.path.join(sc["code"], "state/logs/engine.state")).read().strip()
        check(rc != 0
              and c_state == "failed"
              and "synthetic C failure in engine-up" in out
              and "station C's engine did not start" in out
              and os.path.exists(os.path.join(sa["code"], "k31-down.txt"))
              and os.path.exists(os.path.join(sb["code"], "k31-down.txt"))
              and os.path.exists(os.path.join(sc["code"], "k31-down.txt")),
              "duo.sh up: remote engine.state=failed on C aborts cleanly via down across A/B/C", out)
    finally:
        shutil.rmtree(top, ignore_errors=True)


# -------------------------------------------------------------------------------------- 3. Diagnostic tools
def run_tool(script, args, stdin=None, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, script)] + list(args),
                       input=stdin, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, timeout=30)
    return r.returncode, r.stdout


def write_lsdump(path, rows_data, *, seq=(10 << 8) | 1, rows_in_call=4, real_rows=2, row0=0,
                 own_cks=(0x11, 0x22), peer_cks=(0x33, 0x44)):
    rows_dumped = len(rows_data)
    cols = len(rows_data[0])
    hdr = struct.pack("<11Q", 0x4C53444D50, seq, rows_in_call, real_rows, row0, rows_dumped,
                      peer_cks[0], peer_cks[1], own_cks[0], own_cks[1], cols)
    pad = b"\x00" * (128 - len(hdr))
    flat = [w for row in rows_data for w in row]
    body = struct.pack(f"<{len(flat)}H", *flat)
    with open(path, "wb") as f:
        f.write(hdr + pad + body)


def write_stamps3(path, base_waits_ns, own_picks, mm_rows, steps=25, calls=2, layers=3, nch=2):
    slots = layers * calls
    cols = nch + 2
    ccols = 8
    hdr = struct.Struct("<dqqqqqq")
    chunks = []
    for st_i in range(steps):
        step = 100 + st_i
        ring = [0] * (slots * cols)
        sight = [0] * (slots * cols)
        cn = [0] * (slots * ccols)
        t_cur = 1_000_000_000 + st_i * 100_000_000
        for j in range(layers):
            sl = j * calls
            seq = (step << 8) | (j + 1)
            r_ts = t_cur + 50_000 + (st_i % 5) * 1_000
            w_ns = base_waits_ns[j] + (st_i % 4) * 500
            v_ts = r_ts + w_ns
            e_ts = v_ts + 4_000
            for c in range(nch):
                ring[sl * cols + c] = r_ts
                sight[sl * cols + c] = v_ts
            sight[sl * cols + nch] = e_ts
            ring[sl * cols + nch + 1] = seq
            sight[sl * cols + nch + 1] = seq
            cn[sl * ccols + 0] = own_picks + (st_i % 3)
            cn[sl * ccols + 1] = 8 + (st_i % 2)
            cn[sl * ccols + 2] = 2 + (st_i % 2)
            cn[sl * ccols + 3] = 3
            cn[sl * ccols + 4] = 1
            cn[sl * ccols + 5] = 4
            cn[sl * ccols + 6] = mm_rows + (st_i % 2)
            cn[sl * ccols + 7] = seq
            t_cur = e_ts + 10_000
        chunks.append(hdr.pack(float(st_i + 1), step, slots, slots, cols, nch, ccols))
        chunks.append(struct.pack(f"<{len(ring)}q", *ring))
        chunks.append(struct.pack(f"<{len(sight)}q", *sight))
        chunks.append(struct.pack(f"<{len(cn)}q", *cn))
    with open(path, "wb") as f:
        f.write(b"".join(chunks))


def write_phase(path, moe_ns, wait_ns, steps=25, calls=2, layers=3):
    rows = layers * calls
    cols = 16
    hdr = struct.Struct("<dqq")
    chunks = []
    for st_i in range(steps):
        step = 100 + st_i
        buf = [0] * (rows * cols)
        t_cur = 1_000_000_000 + st_i * 100_000_000
        for j in range(layers):
            r = j * calls
            seq = (step << 8) | (j + 1)
            c0 = t_cur + 20_000
            c1 = c0 + moe_ns + (st_i % 5) * 1_000
            c2 = c1 + 5_000
            c3 = c2 + 2_000
            c4 = c3 + 1_000
            c5 = c4 + 2_000
            c6 = c5 + wait_ns + (st_i % 3) * 500
            c8 = c6 + 3_000
            row = [0] * cols
            row[0], row[1], row[2], row[3] = c0, c1, c2, c3
            row[4], row[5], row[6], row[8] = c4, c5, c6, c8
            row[15] = seq
            buf[r * cols:(r + 1) * cols] = row
            t_cur = c8
        chunks.append(hdr.pack(float(st_i + 1), rows, cols))
        chunks.append(struct.pack(f"<{len(buf)}q", *buf))
    with open(path, "wb") as f:
        f.write(b"".join(chunks))


def test_diagnostics():
    top = tempfile.mkdtemp(prefix="trio-diag-")
    try:
        # ---- lsdump.py (3-station real vs padding diff + 2-station compat)
        base = [[0x3F80] * 4 for _ in range(4)]
        pad_diff = [row[:] for row in base]
        pad_diff[3][0] = 0x4000
        real_diff = [row[:] for row in base]
        real_diff[1][2] = 0x4000
        da = os.path.join(top, "ls-dump-A-s10-t1.bin")
        db = os.path.join(top, "ls-dump-B-s10-t1.bin")
        dc = os.path.join(top, "ls-dump-C-s10-t1.bin")
        write_lsdump(da, base)
        write_lsdump(db, base)
        write_lsdump(dc, pad_diff)
        rc, out = run_tool("lsdump.py", [dc, da, db])
        check(rc == 0 and "(3 stations: A, B, C)" in out and "C vs A:" in out
              and "padding rows that differ: row 3" in out
              and "VERDICT: only padding rows differ (a false alarm)" in out,
              "lsdump.py (3 stations): padding-only diff on C exits 0 as false alarm", out)

        write_lsdump(dc, real_diff)
        rc, out = run_tool("lsdump.py", [da, db, dc])
        check(rc == 1 and "C vs A:" in out and "real rows that differ: row 1" in out
              and "VERDICT: a real row differs" in out,
              "lsdump.py (3 stations): real row diff on C exits 1", out)

        write_lsdump(db, pad_diff)
        rc2p, out2p = run_tool("lsdump.py", [da, db])
        write_lsdump(db, real_diff)
        rc2r, out2r = run_tool("lsdump.py", [da, db])
        check(rc2p == 0 and "only padding rows differ" in out2p and "3 stations" not in out2p
              and "(B saw " in out2p and rc2r == 1 and "VERDICT: a real row differs" in out2r,
              "lsdump.py (2 stations): backward compatibility preserved", out2p + out2r)

        # ---- lsstamps.py (3-station N-way latched table + 2-station compat)
        sa = os.path.join(top, "ls-stamps3-A.bin")
        sb = os.path.join(top, "ls-stamps3-B.bin")
        sc = os.path.join(top, "ls-stamps3-C.bin")
        write_stamps3(sa, [10_000, 12_000, 11_000], own_picks=30, mm_rows=10)
        write_stamps3(sb, [15_000, 18_000, 16_000], own_picks=28, mm_rows=9)
        write_stamps3(sc, [40_000, 45_000, 42_000], own_picks=26, mm_rows=8)
        rc, out = run_tool("lsstamps.py", [sa, sb, sc, "2"])
        check(rc == 0 and "snapshots: A " in out and ", B " in out and ", C " in out
              and "joined layers (all 3 stations, latched forwards): 50" in out
              and "V_A p50  V_B p50  V_C p50" in out
              and "wait_A p50  wait_B p50  wait_C p50" in out
              and "own picks A/B/C" in out and "MM rows A/B/C" in out
              and any(line.strip().endswith("  C") for line in out.splitlines()),
              "lsstamps.py (3 stations): N-way latched table and C identified as longest waiter", out)

        rc2, out2 = run_tool("lsstamps.py", [sa, sb, "2"])
        check(rc2 == 0 and "paired layers (both stations, latched forwards): 50" in out2
              and "V_A p50   V_B p50" in out2 and "joined layers" not in out2,
              "lsstamps.py (2 stations): backward compatibility preserved", out2)

        # ---- lsphase.py (3-station mean/sd/spread + 2-station compat)
        pa = os.path.join(top, "ls-phase-A.bin")
        pb = os.path.join(top, "ls-phase-B.bin")
        pc = os.path.join(top, "ls-phase-C.bin")
        write_phase(pa, moe_ns=60_000, wait_ns=10_000)
        write_phase(pb, moe_ns=75_000, wait_ns=18_000)
        write_phase(pc, moe_ns=95_000, wait_ns=5_000)
        rc, out = run_tool("lsphase.py", [pa, pb, pc, sa, sb, sc, "2"])
        check(rc == 0
              and "joined 50 (25 forwards)" in out
              and "work spread (max - min across 3 stations): mean 35.00 us" in out
              and "spread(max-min) mean / sd" in out
              and "the peers' partials seen" in out
              and "counts joined: 50 of 50 joined rows" in out
              and "spread mean" in out,
              "lsphase.py (3 stations): mean/sd/spread and 3-way counts join", out)

        rc2, out2 = run_tool("lsphase.py", [pa, pb, sa, sb, "2"])
        check(rc2 == 0 and "paired 50 (25 forwards)" in out2
              and "work difference A - B: mean -15.00 us" in out2
              and "corr(A, B)" in out2 and "share of var(work A - B)" in out2
              and "counts joined: 50 of 50 paired rows" in out2 and "work spread" not in out2,
              "lsphase.py (2 stations): backward compatibility preserved", out2)

        # ---- reslayers.py (3-station max/min imbalance + 2-station compat)
        ra = os.path.join(top, "res-layers-A.npz")
        rb = os.path.join(top, "res-layers-B.npz")
        rc_npz = os.path.join(top, "res-layers-C.npz")
        np.savez(ra, stats=np.array([[60, 10, 30, 100, 200, 10], [60, 10, 30, 100, 200, 10]], dtype=np.float64),
                 band=np.array([[20, 0, 0], [20, 0, 0]], dtype=np.float64), t=np.array([1700000001.0]))
        np.savez(rb, stats=np.array([[72, 12, 36, 120, 240, 10], [72, 12, 36, 120, 240, 10]], dtype=np.float64),
                 band=np.array([[24, 0, 0], [24, 0, 0]], dtype=np.float64), t=np.array([1700000002.0]))
        np.savez(rc_npz, stats=np.array([[90, 15, 45, 150, 360, 10], [90, 15, 45, 150, 360, 10]], dtype=np.float64),
                 band=np.array([[30, 0, 0], [30, 0, 0]], dtype=np.float64), t=np.array([1700000003.0]))
        rc, out = run_tool("reslayers.py", [ra, rb, rc_npz])
        check(rc == 0 and "max/min picks  max/min MM" in out
              and "A overall: 200 picks" in out and "B overall: 240 picks" in out and "C overall: 300 picks" in out
              and "overall imbalance (max/min across 3 stations): picks 1.50, MegaMoE experts per call 1.80" in out,
              "reslayers.py (3 stations): per-layer & overall max/min imbalance", out)

        rc2, out2 = run_tool("reslayers.py", [ra, rb])
        check(rc2 == 0 and "B/A picks  B/A MM" in out2 and "1.20    1.20" in out2
              and "overall imbalance" not in out2,
              "reslayers.py (2 stations): backward compatibility preserved", out2)

        # ---- status.py (3-station + 2-station compat)
        def mk_health(roles, state="LOCK", down=(), after_map=None):
            after_map = after_map or {}
            eng = {}
            for r in roles:
                eng[r] = {
                    "seq": 5000,
                    "tally": {
                        "lockstep": [0, 0, 0, 0, 0],
                        "after_leaving": after_map.get(r, [0, 0, 0, 0, 0]),
                    },
                }
            return json.dumps({
                "state": state, "ready": True, "down": list(down), "in_flight": 1, "engines": eng, "log": [],
                "counters": {"requests": 42, "failed": 0, "same": 41, "differ": 0, "left_lockstep": 1 if down else 0},
            })

        rc, out = run_tool("status.py", [], stdin=mk_health(("A", "B", "C")),
                           env={"ROLE": "A", "URL": "http://127.0.0.1:8113"})
        check(rc == 0 and "serving, all 3 stations as one" in out
              and "answers alike on all stations" in out
              and "inputs unlike peers'" in out and "station B" in out and "station C" in out,
              "status.py (3 stations): LOCK output", out)

        rc, out = run_tool("status.py", [],
                           stdin=mk_health(("A", "B", "C"), state="HOMES-AB", down=("C",),
                                           after_map={"A": [2, 0, 7, 0, 0], "B": [1, 0, 4, 0, 0]}),
                           env={"ROLE": "A", "URL": "http://127.0.0.1:8113"})
        check(rc == 0 and "serving, stations AB apart: C down" in out
              and "after a peer left: 9 (expected)" in out
              and "after a peer left: 5 (expected)" in out
              and "station C          down" in out,
              "status.py (3 stations): HOMES-AB reports 'after a peer left' and down station", out)

        rc, out = run_tool("status.py", [],
                           stdin=mk_health(("A", "B", "C"), state="SOLO-B", down=("A", "C")),
                           env={"ROLE": "A", "URL": "http://127.0.0.1:8113"})
        check(rc == 0 and "serving, station B alone: A, C down" in out,
              "status.py (3 stations): SOLO-B output", out)

        rc2, out2 = run_tool("status.py", [],
                             stdin=mk_health(("A", "B"), state="SOLO-A", down=("B",),
                                             after_map={"A": [2, 0, 8, 0, 0]}),
                             env={"ROLE": "A", "URL": "http://127.0.0.1:8113"})
        check(rc2 == 0 and "serving, this station alone: the other one is down" in out2
              and "answers alike on both stations" in out2
              and "after the other station left: 10 (expected)" in out2,
              "status.py (2 stations): backward compatibility preserved", out2)
    finally:
        shutil.rmtree(top, ignore_errors=True)


def main() -> int:
    test_trio_profile()
    test_duosh_mesh()
    test_diagnostics()
    print("TRIO OPS CPU: ALL PASS" if not FAIL else f"TRIO OPS CPU: FAIL {FAIL}", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
