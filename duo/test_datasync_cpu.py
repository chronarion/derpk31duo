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
    print("DATASYNC CPU: ALL PASS" if not FAIL else f"DATASYNC CPU: FAIL {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
