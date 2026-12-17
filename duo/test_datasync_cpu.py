"""./duo.sh sync --data (duo/datasync.py) between two fake stations on this machine (CPU only; needs rsync, so it
runs on the host: the vLLM image has none):
  python3 -I duo/test_datasync_cpu.py          -> "DATASYNC CPU: ALL PASS"
The stations are test_duosh_cpu.py's (ssh runs the command in the other station's home); their model folders differ.
  - a whole copy to the other station's own paths, over both cable addresses; again: nothing to copy; a file cut short
    there: only that one again
  - a Hugging Face layout (stripped/ and store/ beside MANIFEST.sha256): the whole folder, then every sum checked; a
    file changed there with the same size and time: the check names it
  - a half store on the sending side: refused; --dry-run: the plan, nothing copied; --pull: from the other station
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_duosh_cpu as D  # noqa: E402
import test_hostcheck_cpu as T  # noqa: E402

FAIL = []


def check(ok, what, out=""):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAIL.append(what)
        if out:
            print("      " + out.replace("\n", "\n      ")[:3000])


def fill(data, layers=92, half=False):
    T.store(os.path.join(data, "store"), layers=layers, half=half, size=1 << 14)
    for d, files in (("stripped", ("config.json", "layer-00.safetensors", "sub/tokenizer.json")),
                     ("drafter", ("model.safetensors",)), ("means", ("k31-fmeans.safetensors",))):
        for f in files:
            T.w(data, f"/{d}/{f}", f"{d}/{f} " * 100)


def cfg(code, data):
    T.w(code, "/config.env", f"MODEL={data}/stripped\nHI2_DIR={data}/store\nDRAFT={data}/drafter\nMEANS_DIR={data}/means\n")


def same(a, b):
    out = subprocess.run(["diff", "-r", a, b], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode()
    return out == "", out


def ssh_g(bindir):
    """the stand-in ssh answers -G like ssh does (cable_ssh reads it)"""
    p = os.path.join(bindir, "ssh")
    s = open(p).read()
    s = s.replace("#!/bin/bash\n", '#!/bin/bash\n[ "$1" = -G ] && { printf "user tester\\nhostname station-b\\nport 22\\n'
                  'identityfile ~/.ssh/none\\n"; exit 0; }\n', 1)
    s = s.replace('-o) shift 2;;', '-[oplicFJbeLRDWwSOQEm]) shift 2;;')
    open(p, "w").write(s)


def _trio_compat_bins(bindir):
    """Add GNU find -printf / df -B1 fallbacks ONLY when missing from host /usr/bin:/bin (macOS BSD tools)."""
    p_find = subprocess.run(["find", ".", "-maxdepth", "0", "-printf", "%s\n"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p_find.returncode != 0:
        T.w(bindir, "/find",
            f'#!/bin/bash\ncase "$*" in *-printf*)\n'
            f'  exec {sys.executable} -c \'import os\n'
            f'for r, _, fs in os.walk("."):\n'
            f'  for fn in fs:\n'
            f'    p = os.path.join(r, fn); rel = os.path.relpath(p, "."); st = os.stat(p)\n'
            f'    print(f"{{st.st_size}}\\t{{st.st_mtime:.6f}}\\t{{rel}}")\'\n'
            f';; *) exec /usr/bin/find "$@";; esac\n', 0o755)
    p_df = subprocess.run(["df", "-B1", "--output=avail", "."],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p_df.returncode != 0:
        T.w(bindir, "/df",
            f'#!/bin/bash\ncase "$*" in *-B1*--output=avail*)\n'
            f'  exec {sys.executable} -c \'import os, sys; st = os.statvfs(sys.argv[-1]); '
            f'print("Avail"); print(st.f_bavail * st.f_frsize)\' "$@"\n'
            f';; *) exec /bin/df "$@";; esac\n', 0o755)
    if not shutil.which("sha256sum", path="/usr/bin:/bin"):
        if os.path.exists("/sbin/sha256sum"):
            T.w(bindir, "/sha256sum", '#!/bin/bash\nexec /sbin/sha256sum "$@"\n', 0o755)
        else:
            T.w(bindir, "/sha256sum", '#!/bin/bash\nexec shasum -a 256 "$@"\n', 0o755)


def _trio_half_store(data, layers=92, size=1 << 14):
    """Half store with pure sparse tail layers so SEEK_HOLE detects holes on both Linux and macOS APFS."""
    d = os.path.join(data, "store")
    os.makedirs(d, exist_ok=True)
    cut = layers // 2
    for i in range(1, layers + 1):
        for ext in ("hi2", "lo2"):
            with open(os.path.join(d, f"L{i:02d}.{ext}"), "wb") as f:
                if i > cut:
                    f.truncate(size)
                else:
                    f.write(b"\1" * size)
    for sub, files in (("stripped", ("config.json", "layer-00.safetensors", "sub/tokenizer.json")),
                       ("drafter", ("model.safetensors",)), ("means", ("k31-fmeans.safetensors",))):
        for fn in files:
            T.w(data, f"/{sub}/{fn}", f"{sub}/{fn} " * 100)


def test_trio_datasync():
    """3-station K_3 duo.sh sync --data: sequential, --parallel 2, --to B, --pull --from B, multi-target pull refusal."""
    top = tempfile.mkdtemp(prefix="datasync-trio-")
    try:
        ha, ca, ra, ba = D.station(top, "a")
        hb, cb, rb, bb = D.station(top, "b", here=False)
        hc, cc, rc_root, bc = D.station(top, "c", here=False)
        for bd in (ba, bb, bc):
            _trio_compat_bins(bd)
        # multi-host ssh stub on A supporting -G and routing B/C management & cable IPs
        T.w(ba, "/ssh",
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
            f'  station-b|10.10.12.2|10.10.23.1) th={hb}; tr={rb}; tb={bb};;\n'
            f'  station-c|10.10.13.2|10.10.23.2) th={hc}; tr={rc_root}; tb={bc};;\n'
            f'  station-a|10.10.12.1|10.10.13.1) th={ha}; tr={ra}; tb={ba};;\n'
            '  *) echo "ssh: unknown host $host" >&2; exit 255;;\n'
            "esac\n"
            'cd "$th" && exec env -u CONTEXT -u KV_FORMAT -u KV_DRAFT -u PROFILE -u CLUSTER_ENV -u STATIONS -u ROLE '
            'HOME="$th" DUO_SYSROOT="$tr" DUO_PAGESIZE=65536 PATH="$tb:/usr/bin:/bin" bash -c "$*"\n', 0o755)
        T.w(ca, "/trio.env",
            'STATIONS="A B C"\nROLE=A\nPROFILE=trio\n'
            "SSH_B=station-b\nDIR_B=duo\nSSH_C=station-c\nDIR_C=duo\n"
            "LINK_A_B=10.10.12.1\nLINK_B_A=10.10.12.2\n"
            "LINK_A_C=10.10.13.1\nLINK_C_A=10.10.13.2\n"
            "LINK_B_C=10.10.23.1\nLINK_C_B=10.10.23.2\n"
            "ALONE=all\nENGINE_PORT=18114\n")
        da, db, dc = (os.path.join(top, x) for x in ("a-models", "b-models", "c-models"))
        fill(da)
        cfg(ca, da)
        cfg(cb, db)
        cfg(cc, dc)
        env = {"SYNC_STREAMS": "2"}

        # 1. Sequential sync --data from A to B and C
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        ok_bc = all(same(os.path.join(da, d), os.path.join(dst, d))[0]
                    for dst in (db, dc) for d in ("store", "stripped", "drafter", "means"))
        check(rc == 0 and ok_bc and "[B] " in out and "[C] " in out
              and "over 10.10.12.2" in out and "over 10.10.13.2" in out,
              "trio sync --data (sequential): A copied all folders to B and C over cables", out)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        check(rc == 0 and "[B] nothing to copy" in out and "[C] nothing to copy" in out,
              "trio sync --data (sequential repeat): nothing to copy on B and C", out)

        # 2. Parallel sync --data --parallel 2
        shutil.rmtree(db)
        shutil.rmtree(dc)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", "--parallel", "2", env=env)
        ok_bc = all(same(os.path.join(da, d), os.path.join(dst, d))[0]
                    for dst in (db, dc) for d in ("store", "stripped", "drafter", "means"))
        check(rc == 0 and ok_bc and "[B] " in out and "[C] " in out
              and "over 10.10.12.2" in out and "over 10.10.13.2" in out,
              "trio sync --data --parallel 2: A copied all folders to B and C concurrently", out)

        # 3. Targeted sync --data --to B leaves C untouched
        for dst in (db, dc):
            with open(os.path.join(dst, "store/L05.hi2"), "r+b") as f:
                f.truncate(100)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", "--to", "B", env=env)
        check(rc == 0 and "[B] " in out and "[C] " not in out
              and same(os.path.join(da, "store"), os.path.join(db, "store"))[0]
              and os.path.getsize(os.path.join(dc, "store/L05.hi2")) == 100,
              "trio sync --data --to B: updates B only, leaves C untouched", out)

        # 4. --pull --from B overwrites A's half store (and push from half store is refused)
        hs = os.path.join(top, "a-half")
        _trio_half_store(hs)
        cfg(ca, hs)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        check(rc != 0 and "not whole" in out and "--pull --from ROLE" in out,
              "trio sync --data from half store: refused, names --pull --from ROLE", out)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", "--pull", "--from", "B", env=env)
        check(rc == 0 and "[B] " in out and "[C] " not in out
              and same(os.path.join(db, "store"), os.path.join(hs, "store"))[0],
              "trio sync --data --pull --from B: pulls B's whole store onto A", out)

        # 5. Refusal on --pull without single target (missing --from or multiple targets)
        rc1, out1 = D.duo(ca, ra, ba, "sync", "--data", "--pull", env=env)
        rc2, out2 = D.duo(ca, ra, ba, "sync", "--data", "--pull", "--from", "B,C", env=env)
        rc3, out3 = D.duo(ca, ra, ba, "sync", "--data", "--pull", "--to", "B", env=env)
        check(rc1 != 0 and "single source station" in out1
              and rc2 != 0 and "single source station" in out2
              and rc3 != 0 and "cannot be combined" in out3,
              "trio sync --data --pull: rejects missing --from, multiple --from targets, and --to",
              f"1:{out1}\n2:{out2}\n3:{out3}")
    finally:
        shutil.rmtree(top, ignore_errors=True)


def main():
    if not shutil.which("rsync"):
        print("DATASYNC CPU: SKIPPED (no rsync here: run it on the host)")
        return 0
    top = tempfile.mkdtemp(prefix="datasync-")
    try:
        ha, ca, ra, ba = D.station(top, "a")
        hb, cb, rb, bb = D.station(top, "b", here=False)
        D.ssh_stub(ba, hb, rb, bb)
        ssh_g(ba)
        D.pair_env(ca, alone="here")
        da, db = os.path.join(top, "a-models"), os.path.join(top, "b-models")
        fill(da)
        cfg(ca, da)
        cfg(cb, db)
        env = {"SYNC_STREAMS": "3"}
        rc, out = D.duo(ca, ra, ba, "sync", "--data", "--dry-run", env=env)
        check(rc == 0 and "dry run" in out and not os.path.exists(os.path.join(db, "store")) and "stream 6 via" in out,
              "--dry-run: the plan over both cables (3 streams each), nothing copied", out)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        ok = all(same(os.path.join(da, d), os.path.join(db, d))[0] for d in ("store", "stripped", "drafter", "means"))
        check(rc == 0 and ok and "copied" in out and f"over {T.B1}, {T.B2}" in out,
              "sync --data: every folder to the other station's own paths, over both cable addresses", out)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        check(rc == 0 and "nothing to copy" in out, "again: nothing to copy", out)
        with open(os.path.join(db, "store/L07.hi2"), "r+b") as f:
            f.truncate(100)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        check(rc == 0 and "to copy in 1 files" in out and same(os.path.join(da, "store"), os.path.join(db, "store"))[0],
              "a file cut short there: only that file again", out)
        # a Hugging Face layout with MANIFEST.sha256
        ra_, rb_ = os.path.join(top, "a-hf"), os.path.join(top, "b-hf")
        fill(ra_)
        lines = []
        for d, _, files in os.walk(ra_):
            for f in sorted(files):
                p = os.path.join(d, f)
                if os.path.dirname(p).startswith(os.path.join(ra_, "store")) or "/stripped" in p:
                    lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, ra_)}\n")
        T.w(ra_, "/MANIFEST.sha256", "".join(sorted(lines, key=lambda x: x[66:])))
        T.w(ca, "/config.env", f"MODEL={ra_}/stripped\nHI2_DIR={ra_}/store\nDRAFT={da}/drafter\nMEANS_DIR={da}/means\n")
        T.w(cb, "/config.env", f"MODEL={rb_}/stripped\nHI2_DIR={rb_}/store\nDRAFT={db}/drafter\nMEANS_DIR={db}/means\n")
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        check(rc == 0 and same(ra_, rb_)[0] and "every file matches MANIFEST.sha256" in out,
              "a download's folder: copied whole, every sum checked there", out)
        p = os.path.join(rb_, "store/L03.lo2")
        st = os.stat(p)
        with open(p, "r+b") as f:
            f.write(b"\2\2\2")
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        check(rc != 0 and "differ from MANIFEST.sha256" in out and "store/L03.lo2" in out,
              "a file there with other contents but the same size and time: the check names it", out)
        # a half store on the sending side; --pull from the other station
        hs = os.path.join(top, "a-half")
        fill(hs, half=True)
        cfg(ca, hs)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", env=env)
        check(rc != 0 and "not whole" in out and "--pull" in out, "a half store here: refused, --pull named", out)
        cfg(cb, da)                                   # (the other station's paths: a whole store)
        rc, out = D.duo(ca, ra, ba, "sync", "--data", "--pull", env=env)
        check(rc == 0 and same(os.path.join(da, "store"), os.path.join(hs, "store"))[0],
              "--pull: the other station's whole store over this one's half store", out)
    finally:
        shutil.rmtree(top, ignore_errors=True)
    test_trio_datasync()
    print("DATASYNC CPU: ALL PASS" if not FAIL else f"DATASYNC CPU: FAIL {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
