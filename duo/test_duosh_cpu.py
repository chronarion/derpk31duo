"""duo.sh's check and an engine's start on two fake stations (CPU only; on the host or in the vLLM image):
  python3 -I duo/test_duosh_cpu.py          -> "DUOSH CPU: ALL PASS"
Each station is a copy of duo.sh and duo/ in a home of its own, with a fake host under it (test_hostcheck_cpu.py's
trees) and stand-ins for ssh (it runs the command in the other station's home, on that station's fake host), docker,
nvidia-smi, ping, ethtool, ibv_devinfo and timedatectl; engine/k31.sh is a stand-in that writes down its environment.
  - check: both stations' lines, the comparisons (ALONE against the stores, different drivers), the exit status
  - _engine up: the RDMA ports found from the cable's addresses reach k31.sh's environment; the quick checks land in
    state/logs/hostcheck.txt and at the top of the start's log; a device set in the environment wins
  - up's start of the other station's engine returns at once, its output given back, while that start goes on (the
    panel's first up, 12-11: "cd DIR && nohup CMD ... &" kept the ssh session open until the start ended, and up waited)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import test_hostcheck_cpu as T  # noqa: E402

FAIL = []


def check(ok, what, out=""):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAIL.append(what)
        if out:
            print("      " + out.replace("\n", "\n      ")[:3000])


def station(top, name, tuned=True, half=False, driver="615.71.09", here=True):
    """A station: its home (the code in ~/duo), its fake host, its model data."""
    home = os.path.join(top, name)
    code = os.path.join(home, "duo")
    os.makedirs(os.path.join(code, "duo"))
    for d in ("engine", "sidecar", "tools"):
        os.makedirs(os.path.join(code, d))
    shutil.copy(os.path.join(REPO, "duo.sh"), code)
    for f in ("rdmaaddr.py", "hostcheck.py", "datasync.py", "netplan.py"):
        shutil.copy(os.path.join(HERE, f), os.path.join(code, "duo"))
    T.w(code, "/build.sh", "#!/bin/bash\n", 0o755)
    T.w(code, "/duo/build.sh", "#!/bin/bash\n", 0o755)
    for f in ("README.md", "LICENSE", "NOTICE", "pair.example.env", "config.example.env"):
        T.w(code, "/" + f, f + "\n")
    for d in ("third_party", "docs"):
        os.makedirs(os.path.join(code, d), exist_ok=True)
    T.w(code, "/engine/k31.sh", '#!/bin/bash\nenv | grep -E "^(K31_|NAME=|BAND_SEG=|HOST=|PORT=|VISION|KV_HOST_GB=)" | sort > "$(dirname "$0")/../k31-env.txt"\n'
        'echo "k31.sh $*"\nexit 0\n', 0o755)
    root = os.path.join(home, "host")
    T.host(root, tuned=tuned)
    if not here:                                     # the other end of both cables
        for dev, nd, addr in (("mlx5_1", "enp1s0f1np1", T.B1), ("mlx5_0", "enp1s0f0np0", T.B2)):
            for i in (2, 3):
                T.w(root, f"/sys/class/infiniband/{dev}/ports/1/gids/{i}", T.v4gid(addr) + "\n")
    for dev, nd in (("mlx5_1", "enp1s0f1np1"), ("mlx5_0", "enp1s0f0np0")):   # (the ports' interfaces, with a carrier)
        os.makedirs(os.path.join(root, f"sys/class/infiniband/{dev}/device/net/{nd}"), exist_ok=True)
        T.w(root, f"/sys/class/net/{nd}/carrier", "1\n")
    data = os.path.join(home, "models")
    T.store(os.path.join(data, "store"), half=half)
    for k in ("stripped", "drafter", "means"):
        os.makedirs(os.path.join(data, k), exist_ok=True)
    T.w(code, "/config.env", f"MODEL={data}/stripped\nHI2_DIR={data}/store\nDRAFT={data}/drafter\nMEANS_DIR={data}/means\n")
    bindir = os.path.join(home, "bin")
    T.stubs(bindir, tuned=tuned)
    T.w(bindir, "/nvidia-smi", "#!/bin/bash\ncase \"$*\" in *query-compute-apps*) exit 0;; esac\n"
        f'echo "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, {T.RTX_UUID}, Enabled, {driver}, 00000004:01:00.0"\n'
        f'echo "NVIDIA GB300, {T.GB_UUID}, Enabled, {driver}, 00000009:06:00.0"\n', 0o755)
    T.w(bindir, "/docker", "#!/bin/bash\ncase \"$1 $2\" in\n"
        '  "image inspect") case "$*" in *"{{.Id}}"*) echo sha256:0123456789abcdef;; esac; exit 0;;\n'
        '  "inspect -f") exit 1;;\n'
        '  "info "*|"info") echo " CDI spec directories:"; echo " Discovered Devices:"; '
        f'echo "  cdi: nvidia.com/gpu={T.GB_UUID}";;\n'
        '  "logs "*) exit 0;;\nesac\nexit 0\n', 0o755)
    return home, code, root, bindir


def ssh_stub(bindir, other_home, other_root, other_bin):
    T.w(bindir, "/ssh", "#!/bin/bash\n# ssh [options] HOST COMMAND: the command in the other station's home, on its host\n"
        'while [ $# -gt 0 ]; do case "$1" in -o) shift 2;; -*) shift;; *) break;; esac; done\nshift\n'
        f'cd {other_home} && exec env -u CONTEXT -u KV_FORMAT -u KV_DRAFT -u K31_INPROJ_DIR HOME={other_home} DUO_SYSROOT={other_root} '
        f'DUO_PAGESIZE=65536 '   # (as ssh: this station's settings reach the other only on the command line)
        f'PATH={other_bin}:/usr/bin:/bin bash -c "$*"\n', 0o755)


def duo(code, root, bindir, *args, env=None):
    e = {"HOME": os.path.dirname(code), "PATH": bindir + ":/usr/bin:/bin", "DUO_SYSROOT": root, "DUO_PAGESIZE": "65536"}
    e.update(env or {})
    r = subprocess.run(["bash", os.path.join(code, "duo.sh")] + list(args), cwd=code, env=e, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=120)
    return r.returncode, r.stdout.decode()


def pair_env(code, alone="both", role="A"):
    T.w(code, "/pair.env", f"OTHER=station-b\nOTHER_DIR=duo\nLINK_HERE={T.A1}\nLINK_OTHER={T.B1}\nLINK2_HERE={T.A2}\n"
        f"LINK2_OTHER={T.B2}\nALONE={alone}\nROLE={role}\n")


def remote_start() -> None:
    """duo.sh up's line that starts the other station's engine, with a 10 s stand-in for the start, as ssh runs it
    ("cd DIR && LINE" in a shell whose output is a pipe): back in under 3 s with "started"; the old form waited."""
    src = open(os.path.join(REPO, "duo.sh")).read()
    m = re.search(r'there "(\{ nohup setsid env\$fwd \./duo\.sh _engine up [^"]*)"', src)
    check(m is not None, "up: the other station's start is a braced background job (duo.sh)")
    if m is None:
        return
    line = re.sub(r"\./duo\.sh _engine up [^>]*>", "sleep 10 >", m.group(1)).replace("env$fwd", "env")
    old = line.replace("{ ", "", 1).replace(" & } ;", " &", 1)
    for form, want_fast in ((line, True), (old, False)):
        t0 = time.time()
        r = subprocess.run(["bash", "-c", f"cd /tmp && {form}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        dt = time.time() - t0
        if want_fast:
            check(dt < 3 and r.stdout.decode().strip() == "started", f"up: the other station's start returns at once ({dt:.1f} s)",
                  r.stdout.decode())
        else:
            check(dt >= 9, f"up: (the old form kept the session for the start's whole length: {dt:.1f} s)")


def main():
    remote_start()
    top = tempfile.mkdtemp(prefix="duosh-")
    try:
        ha, ca, ra, ba = station(top, "a")
        hb, cb, rb, bb = station(top, "b", half=True, here=False)
        ssh_stub(ba, hb, rb, bb)
        pair_env(ca, alone="both")
        rc, out = duo(ca, ra, ba, "check")
        check(rc != 0 and "PROBLEM ALONE=both" in out and "set ALONE=here" in out,
              "check: ALONE=both with a half store on the other station -> PROBLEM naming ALONE=here", out)
        check("this station\n" in out and "the other station\n" in out and "  ok cable: 192.0.2.1 is on enp1s0f1np1" in out
              and "  ok second cable: 192.0.2.2 is on enp1s0f1np1" not in out, "check: both stations' lines, under their names", out)
        check("note the record store holds only part" in out, "check: the other station's half store is a note", out)
        pair_env(ca, alone="here")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "everything is in place" in out and "ok ALONE=here" in out, "check: ALONE=here fits -> passes", out)
        check("fact " not in out and "code " not in out.replace("the code", ""), "check: no fact or code lines shown", out)
        # a stock other station: warnings, still passes; different drivers: a warning
        shutil.rmtree(hb)
        hb, cb, rb, bb = station(top, "b", tuned=False, driver="615.80.01", here=False)
        ssh_stub(ba, hb, rb, bb)
        pair_env(ca, alone="both")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "  warn no Data Direct here" in out and "warn the stations run different NVIDIA drivers" in out
              and "note only one station has Data Direct" in out, "check: a stock other station -> warnings, passes", out)
        # images: the stations' VISION must agree unless pair.env gives both the same (on by default since 1.1)
        T.w(ca, "/config.env", open(os.path.join(ca, "config.env")).read() + "VISION=0\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc != 0 and "PROBLEM VISION differs between the stations' config.env (0 here, 1 there)" in out,
              "check: VISION off in one station's config.env only -> PROBLEM", out)
        with open(os.path.join(ca, "pair.env"), "a") as fp:
            fp.write("VISION=1\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "VISION differs" not in out, "check: VISION=1 in pair.env (both engines get it) -> no PROBLEM", out)
        rc, out = duo(ca, ra, ba, "_engine", "up", "A", T.A1, T.B1, "")
        env = open(os.path.join(ca, "k31-env.txt")).read() if os.path.exists(os.path.join(ca, "k31-env.txt")) else ""
        check(rc == 0 and "VISION=1\n" in env, "_engine up: VISION from pair.env reaches k31.sh", env)
        T.w(ca, "/config.env", open(os.path.join(ca, "config.env")).read().replace("VISION=0\n", ""))
        pair_env(ca, alone="both")
        # the drafter's keys and values (since 1.4 FP8 by default, BF16 with CONTEXT=1M): the stations' KV_DRAFT must
        # agree; pair.env's CONTEXT reaches the other station's checks
        cfg_a = open(os.path.join(ca, "config.env")).read()
        T.w(ca, "/config.env", cfg_a + "KV_DRAFT=fp8\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "KV_DRAFT differs" not in out,
              "check: KV_DRAFT=fp8 in one station's config.env (the default since 1.4) -> no PROBLEM", out)
        T.w(ca, "/config.env", cfg_a + "KV_DRAFT=bf16\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc != 0 and "PROBLEM KV_DRAFT differs between the stations' config.env (bf16 here, fp8 there)" in out,
              "check: KV_DRAFT=bf16 in one station's config.env only -> PROBLEM", out)
        with open(os.path.join(ca, "pair.env"), "a") as fp:
            fp.write("CONTEXT=1M\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "KV_DRAFT differs" not in out, "check: CONTEXT=1M in pair.env reaches both stations' checks, "
              "whose default is then bf16 -> KV_DRAFT=bf16 in one config.env agrees", out)
        T.w(ca, "/config.env", cfg_a)
        pair_env(ca, alone="both")
        # the KDA input projections' folder (K31_INPROJ_DIR, 1.7): both stations load the same one (their manifests
        # alike), or neither; pair.env's reaches the other station's check, as it reaches its engine
        def folder(path, body):
            os.makedirs(path, exist_ok=True)
            T.w(path, "/manifest.json", body)
            return path
        cfg_b = open(os.path.join(cb, "config.env")).read()
        ipa = folder(os.path.join(ha, "models", "inproj-c"), '{"format": "k31-inproj-v1", "rule": "c"}\n')
        ipb = folder(os.path.join(hb, "models", "inproj-c"), '{"format": "k31-inproj-v1", "rule": "c"}\n')
        T.w(ca, "/config.env", cfg_a + f"K31_INPROJ_DIR={ipa}\n")
        T.w(cb, "/config.env", cfg_b + f"K31_INPROJ_DIR={ipb}\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "different KDA input projections" not in out and out.count("ok the KDA input projections come from") == 2,
              "check: K31_INPROJ_DIR, the same manifest on both stations (each in its own path) -> ok on both", out)
        T.w(ipb, "/manifest.json", '{"format": "k31-inproj-v1", "rule": "b"}\n')
        rc, out = duo(ca, ra, ba, "check")
        check(rc != 0 and "PROBLEM the stations would load different KDA input projections" in out,
              "check: K31_INPROJ_DIR, another manifest on the other station -> PROBLEM", out)
        T.w(cb, "/config.env", cfg_b)
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "warn the KDA input projections' folder is on this station only" in out
              and "both engines run the plain cast until both stations have it" in out and "PROBLEM" not in out,
              "check: K31_INPROJ_DIR here, no folder there -> warn (up runs both on the plain cast), no PROBLEM", out)
        T.w(cb, "/config.env", cfg_b + f"K31_INPROJ_DIR={hb}/models/nothing-here\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc != 0 and f"PROBLEM K31_INPROJ_DIR={hb}/models/nothing-here: no readable manifest.json there" in out
              and "different KDA input projections" not in out,
              "check: K31_INPROJ_DIR without its manifest on the other station -> that station's PROBLEM", out)
        shared = folder(os.path.join(top, "shared", "inproj-c"), '{"format": "k31-inproj-v1", "rule": "c"}\n')
        T.w(ca, "/config.env", cfg_a)
        T.w(cb, "/config.env", cfg_b)
        with open(os.path.join(ca, "pair.env"), "a") as fp:
            fp.write(f"K31_INPROJ_DIR={shared}\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and out.count(f"ok the KDA input projections come from {shared}") == 2,
              "check: K31_INPROJ_DIR in pair.env -> both stations' checks look there", out)
        rc, out = duo(ca, ra, ba, "_engine", "up", "A", T.A1, T.B1, "")
        env = open(os.path.join(ca, "k31-env.txt")).read() if os.path.exists(os.path.join(ca, "k31-env.txt")) else ""
        check(rc == 0 and f"K31_INPROJ_DIR={shared}\n" in env, "_engine up: K31_INPROJ_DIR from pair.env reaches k31.sh", env)
        pair_env(ca, alone="both")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and out.count("note no inproj/ beside the stripped model") == 2
              and f"({ha}/models/inproj)" in out and f"({hb}/models/inproj)" in out
              and 'hf download chronarion/Kimi-K3.1-Pro-derpk31pro --include "inproj/*" --local-dir ' in out
              and "warn the KDA input projections" not in out,
              "check: no K31_INPROJ_DIR and no inproj/ beside the stripped model on either station -> a note on each "
              "with the download, passes", out)
        # since 1.7 the folder beside the stripped model is taken by default: the same on both -> on; on one station
        # only -> warn and up turns it off on both; another one there -> PROBLEM; K31_INPROJ_DIR=0 in pair.env -> off on both
        da = folder(os.path.join(ha, "models", "inproj"), '{"format": "k31-inproj-v1", "rule": "c"}\n')
        db = folder(os.path.join(hb, "models", "inproj"), '{"format": "k31-inproj-v1", "rule": "c"}\n')
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and f"ok the KDA input projections come from {da}" in out and f"ok the KDA input projections come from {db}" in out
              and "warn the KDA input projections" not in out,
              "check: inproj/ beside the stripped model on both, the same manifest -> taken on both by default", out)
        T.w(db, "/manifest.json", '{"format": "k31-inproj-v1", "rule": "b"}\n')
        rc, out = duo(ca, ra, ba, "check")
        check(rc != 0 and "PROBLEM the stations would load different KDA input projections" in out,
              "check: inproj/ beside the stripped model on both, other manifests -> PROBLEM", out)
        shutil.rmtree(db)
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and "warn the KDA input projections' folder is on this station only" in out
              and f"({hb}/models/inproj)" in out,
              "check: inproj/ beside the stripped model here only -> warn, passes", out)
        with open(os.path.join(ca, "pair.env"), "a") as fp:
            fp.write("K31_INPROJ_DIR=0\n")
        rc, out = duo(ca, ra, ba, "check")
        check(rc == 0 and out.count("ok the KDA input projections: the plain cast (K31_INPROJ_DIR off)") == 2
              and "warn the KDA input projections" not in out,
              "check: K31_INPROJ_DIR=0 in pair.env -> off on both stations (it reaches the other's check)", out)
        shutil.rmtree(da)
        pair_env(ca, alone="both")
        src = open(os.path.join(ca, "duo.sh")).read()
        check(re.search(r'warnings "\$STATE/check.log"\n(?:  #[^\n]*\n)*  if \[ -n "\$\{INPROJ_ONE:-\}" \]; then export K31_INPROJ_DIR=0; fi', src)
              is not None, "up: after check's warnings, the folder on one station only -> K31_INPROJ_DIR=0 exported "
              "(both engines, the other's start too)", "")
        # a K31_ setting in pair.env (a plain NAME=value there, not exported) reaches both engines; KV_HOST_GB does not (no
        # KV store in CPU memory with two stations yet: duo.env refuses one from the environment)
        with open(os.path.join(ca, "pair.env"), "a") as fp:
            fp.write("K31_LS_DECODE_BETWEEN=8\nKV_HOST_GB=44\n")
        rc, out = duo(ca, ra, ba, "_engine", "up", "A", T.A1, T.B1, T.A2)
        env = open(os.path.join(ca, "k31-env.txt")).read() if os.path.exists(os.path.join(ca, "k31-env.txt")) else ""
        check(rc == 0 and "K31_LS_DECODE_BETWEEN=8\n" in env, "_engine up: a K31_ setting in pair.env (a plain NAME=value, "
              "not exported) reaches k31.sh", env)
        check(rc == 0 and "KV_HOST_GB" not in env, "_engine up: KV_HOST_GB in pair.env stays in duo.sh (not exported)", env)
        src = open(os.path.join(ca, "duo.sh")).read()
        fw = re.search(r"env \| grep -E '(\^\(K31_\[A-Z0-9_\]\+\|[A-Z_|]+\)=)'", src)
        ex = re.search(r"compgen -v \| grep -E '([^']+)'\); do export", src)
        names = ("K31_LS_DECODE_BETWEEN", "K31_X9", "KV_HOST_GB", "HOST_RESERVE_GB", "PROFILE", "OTHER")
        exported = [n for n in names if ex is not None and re.fullmatch(ex.group(1), n)]
        check(fw is not None and exported == ["K31_LS_DECODE_BETWEEN", "K31_X9"]
              and all(re.match(fw.group(1), n + "=1") for n in exported),
              "up: pair.env's exports are its K31_ settings only, and they go to the other station's engine too",
              f"{fw.group(1) if fw else None} / {ex.group(1) if ex else None}: {exported}")
        T.w(ca, "/config.env", cfg_a)
        pair_env(ca, alone="both")
        # an engine's start: the ports found from the addresses
        rc, out = duo(ca, ra, ba, "_engine", "up", "A", T.A1, T.B1, T.A2)
        env = open(os.path.join(ca, "k31-env.txt")).read() if os.path.exists(os.path.join(ca, "k31-env.txt")) else ""
        check(rc == 0 and "K31_DUO_DEV=mlx5_1\n" in env and "K31_DUO_GID=3\n" in env and "K31_LS_DEV2=mlx5_0\n" in env
              and "K31_LS_GID2=3\n" in env and "K31_LS_VSPLIT_DEV=mlx5_1\n" in env and f"K31_LS_PEER={T.B1}:18116" in env,
              "_engine up: device, GID index and the second cable's found from the addresses", out + env)
        hc = open(os.path.join(ca, "state/logs/hostcheck.txt")).read()
        log = open(os.path.join(ca, "state/logs/engine-up.log")).read()
        check(hc.startswith(f"the cable: {T.A1} on enp1s0f1np1 (RDMA device mlx5_1, port 1, RoCE v2 GID index 3)")
              and "fact " not in hc and "[duo] the cable: " in log and "[duo] ok GB300" in log and "k31.sh up duo" in log,
              "_engine up: the ports and the quick checks in hostcheck.txt and at the top of the start's log", hc + log)
        rc, out = duo(ca, ra, ba, "_engine", "up", "B", T.A1, T.B1, "", env={"K31_DUO_DEV": "mlx5_9"})
        env = open(os.path.join(ca, "k31-env.txt")).read()
        check(rc == 0 and "K31_DUO_DEV=mlx5_9\n" in env and "K31_LS_DEV2" not in env and f"K31_LS_PEER={T.A1}:18116" in env,
              "_engine up: a device set in the environment wins; no second cable when none is given; B listens on its own address", env)
        rc, out = duo(ca, ra, ba, "_engine", "up", "A", "203.0.113.1", T.B1, "")
        check(rc != 0 and "no RDMA (RoCE v2) port here has the address 203.0.113.1" in out, "_engine up: an unknown address stops it", out)
        # the engine's own line on its GPU memory: one path for every region, or a loud warning
        def dd(line):
            r = subprocess.run(["bash", "-c", ". <(sed -n '/^dd_said() {/,/^}/p' " + os.path.join(ca, "duo.sh") + "); dd_said"],
                               input=line.encode(), stdout=subprocess.PIPE)
            return r.stdout.decode().strip()
        L = "[k31] K31_LS=A: RDMA device mlx5_1, RoCE v2 GID index 3; GPU memory: K31_LS_DD=1, %d region(s) through Data Direct, %d plain dma-buf (x)"
        check(dd(L % (4, 0)) == "Data Direct on all 4 regions" and dd(L % (0, 6)).startswith("plain on all 6 regions")
              and dd(L % (3, 2)).startswith("WARNING MIXED: 3 regions through Data Direct and 2 plain")
              and dd(L % (0, 1) + "\n" + L % (5, 0)) == "Data Direct on all 5 regions" and dd("other\n") == "not said yet"
              and dd(L % (0, 0)) == "no region registered yet"
              and dd("K31_LS=B: GPU memory: K31_LS_DD=1, every region through Data Direct (never both: one ordering domain): "
                     "4 region(s) through Data Direct, 0 plain dma-buf (Data Direct function x)") == "Data Direct on all 4 regions"
              and dd("K31_LS=B: GPU memory: K31_LS_DD=1, every region plain (never both: one ordering domain): 0 region(s) "
                     "through Data Direct, 7 plain dma-buf (no Data Direct function (y))").startswith("plain on all 7 regions"),
              "the engine's Data Direct line: all through Data Direct, all plain, mixed (loud), the last line counts")
        # net (printed only: --apply is never run here)
        T.w(bb, "/nmcli", '#!/bin/bash\necho "Wired connection 1"\n', 0o755)
        rc, out = duo(ca, ra, ba, "net")
        here, other = out.split("the other station\n")[0], out.split("the other station\n")[1].split("Data Direct")[0]
        check(rc == 0 and "cable 1: 192.0.2.1 is already on enp1s0f1np1" in here and "nothing to change" in here
              and "sudo nmcli connection modify 'Wired connection 1' 802-3-ethernet.mtu 9000 ethtool.pause-autoneg off "
                  "ethtool.pause-rx on ethtool.pause-tx on" in other and "sudo nmcli connection up 'Wired connection 1'" in other
              and "nothing was changed: ./duo.sh net --apply" in out,
              "net: a set-up station has nothing to change; a stock one gets MTU 9000 and pause frames on its profile", out)
        check("the other station: warn no Data Direct here" in out and "rdma_topo write-grub-acs" in out
              and "this station: ok Data Direct" in out, "net: Data Direct's steps where it is missing", out)
        for dev in ("mlx5_1", "mlx5_0"):                     # a station without addresses yet
            for i in (2, 3):
                T.w(ra, f"/sys/class/infiniband/{dev}/ports/1/gids/{i}", "0000:0000:0000:0000:0000:0000:0000:0000\n")
        T.w(ra, "/sys/class/net/enp1s0f0np0/carrier", "0\n")
        rc, out = duo(ca, ra, ba, "net")
        check(rc == 0 and "sudo nmcli connection add type ethernet con-name duo-cable1 ifname enp1s0f1np1 ipv4.method manual "
              "ipv4.addresses 192.0.2.1/30" in out and "802-3-ethernet.mtu 9000" in out
              and "PROBLEM cable 2: no ConnectX port here has a carrier" in out,
              "net: a new station: a profile on the port with a carrier; the second cable without a carrier: PROBLEM", out)
        for dev, addr in (("mlx5_1", T.A1), ("mlx5_0", T.A2)):  # (back as it was)
            for i in (2, 3):
                T.w(ra, f"/sys/class/infiniband/{dev}/ports/1/gids/{i}", T.v4gid(addr) + "\n")
        T.w(ra, "/sys/class/net/enp1s0f0np0/carrier", "1\n")
        # sync: the code to an empty folder there, config.env with it when that station has none, never over its own
        if shutil.which("rsync"):
            shutil.rmtree(cb)
            T.w(ca, "/config.env", "MODEL=/m\nHI2_DIR=/h\n")
            rc, out = duo(ca, ra, ba, "sync")
            check(rc == 0 and os.path.exists(os.path.join(cb, "duo.sh")) and "both stations have the same code" in out
                  and open(os.path.join(cb, "config.env")).read() == "MODEL=/m\nHI2_DIR=/h\n"
                  and "copied config.env to the other station" in out, "sync: the code and config.env to a new station", out)
            T.w(ca, "/state/vllm/deep_gemm/cache/k.1/kernel.cubin", "x")           # compiled here only
            T.w(cb, "/state/triton/abc/k.json", "y")                              # ... there only
            T.w(ca, "/state/torch_ext/e/a.so", "1")
            T.w(cb, "/state/torch_ext/f/b.so", "2")                               # ... both: left alone
            rc, out = duo(ca, ra, ba, "sync")
            check(rc == 0 and os.path.exists(os.path.join(cb, "state/vllm/deep_gemm/cache/k.1/kernel.cubin"))
                  and os.path.exists(os.path.join(ca, "state/triton/abc/k.json"))
                  and not os.path.exists(os.path.join(ca, "state/torch_ext/f")) and not os.path.exists(os.path.join(cb, "state/torch_ext/e")),
                  "sync: an empty cache of compiled GPU programs filled from the other station; caches both have, left alone", out)
            T.w(cb, "/config.env", "MODEL=/other\n")
            rc, out = duo(ca, ra, ba, "sync")
            check(rc == 0 and open(os.path.join(cb, "config.env")).read() == "MODEL=/other\n"
                  and "keeps its own config.env" in out, "sync: the other station's own config.env is kept", out)
            # up, end to end with stand-ins: the checks' warnings shown, the front started, the engines' paths said
            flag = os.path.join(top, "front-started")
            line = ("[k31] K31_LS=X: GPU memory: K31_LS_DD=1, every region through Data Direct (never both: one ordering "
                    "domain): 4 region(s) through Data Direct, 0 plain dma-buf (x)")
            for bindir in (ba, bb):
                T.w(bindir, "/docker", "#!/bin/bash\ncase \"$1 $2\" in\n"
                    '  "image inspect") case "$*" in *"{{.Id}}"*) echo sha256:0123456789abcdef;; esac; exit 0;;\n'
                    '  "inspect -f") exit 1;;\n'
                    '  "info "*|"info") echo " CDI spec directories:"; echo " Discovered Devices:"; '
                    f'echo "  cdi: nvidia.com/gpu={T.GB_UUID}";;\n'
                    f'  "logs "*) echo "{line}";;\n'
                    f'  "run "*) touch {flag};;\n'
                    'esac\nexit 0\n', 0o755)
            T.w(ba, "/curl", "#!/bin/bash\nurl=${@: -1}\ncase \"$*\" in\n"
                f'  *http_code*) case "$url" in *:8113/duo/health) [ -f {flag} ] && printf 200 || printf 000;; *) printf 200;; esac;;\n'
                f'  *) case "$url" in *:8113/duo/health) [ -f {flag} ] && echo \'{{"ready": true}}\';; esac;;\nesac\nexit 0\n', 0o755)
            T.w(ca, "/config.env", f"MODEL={ha}/models/stripped\nHI2_DIR={ha}/models/store\nDRAFT={ha}/models/drafter\nMEANS_DIR={ha}/models/means\n")
            T.w(cb, "/config.env", f"MODEL={hb}/models/stripped\nHI2_DIR={hb}/models/store\nDRAFT={hb}/models/drafter\nMEANS_DIR={hb}/models/means\n")
            pair_env(ca, alone="here")
            rc, out = duo(ca, ra, ba, "up")
            check(rc == 0 and "the other station\n  warn " in out and "\n  warn no Data Direct here" in out
                  and "this station\n" not in out.split("ready on")[0].split("the other station")[0]
                  and "ready on http://127.0.0.1:8113" in out
                  and "this station's engine:  Data Direct on all 4 regions" in out
                  and "the other station's:    Data Direct on all 4 regions" in out and os.path.exists(flag),
                  "up: the checks' warnings shown, the front started, both engines' Data Direct said", out)
        else:
            print("SKIP sync and up (no rsync here)")
    finally:
        shutil.rmtree(top, ignore_errors=True)
    print("DUOSH CPU: ALL PASS" if not FAIL else f"DUOSH CPU: FAIL {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
