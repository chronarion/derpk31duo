"""The model data to the other station over the direct cable (./duo.sh sync --data runs this; CPU and drive only).

  python3 -I duo/datasync.py --ssh "SSH COMMAND" --addr ADDRESS [--addr ADDRESS2] --other "SSH COMMAND AND HOST"
                             --pair SRC=DST [--pair ...] [--manifest SRC_ROOT=DST_ROOT] [--pull] [--streams N] [--dry-run]

Every file under each SRC folder goes to the same place under DST, unless the receiving station already has it with
the same size and time (so a copy that stopped part way goes on where it stopped: run it again). The files are dealt
out, largest first, to N rsync streams per cable address (default 8), each over its own ssh connection to one of the
cable's addresses, so the copy runs at the drives' speed rather than one connection's. Before copying it checks the
receiving drive's free space. rsync checks every file it sends; with --manifest, the receiving station then also
checks every file of MANIFEST.sha256 (the Hugging Face download's list of SHA-256 sums), 16 at a time.
--pull: the other station sends and this one receives. --dry-run: the plan only.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time


def say(msg: str) -> None:
    print(msg, flush=True)


def sh(cmd, inp=None, timeout=None) -> tuple:
    r = subprocess.run(cmd, shell=isinstance(cmd, str), input=inp, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=timeout)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


LIST = "find . -type f -printf '%s\\t%T@\\t%P\\n' 2> /dev/null"


def listing(d: str, remote: str = "") -> dict:
    """{relative path: (size, whole seconds of its time)} of the files under d (here, or over `remote`)."""
    cmd = f"cd {shlex.quote(d)} 2> /dev/null && {LIST}"
    rc, out, _ = sh(f"{remote} {shlex.quote(cmd)}" if remote else cmd)
    files = {}
    for line in out.splitlines():
        p = line.split("\t", 2)
        if len(p) == 3:
            files[p[2]] = (int(p[0]), int(float(p[1])))
    return files


def free_bytes(d: str, remote: str = "") -> int:
    """Free bytes of the file system that d is (or will be) on: its nearest existing parent's."""
    cmd = (f"p={shlex.quote(d)}; while [ ! -e \"$p\" ] && [ \"$p\" != / ]; do p=$(dirname \"$p\"); done; "
           "df -B1 --output=avail \"$p\" | tail -1")
    rc, out, _ = sh(f"{remote} {shlex.quote(cmd)}" if remote else cmd)
    try:
        return int(out.strip().split()[-1])
    except (ValueError, IndexError):
        return -1


def gb(n: int) -> str:
    return f"{n / 1e9:,.1f} GB"


def deal(items: list, n: int) -> list:
    """items [(size, key)] dealt out to n lists, largest first to the lightest."""
    bins = [[0, []] for _ in range(max(1, n))]
    for size, key in sorted(items, reverse=True):
        b = min(bins, key=lambda x: x[0])
        b[0] += size
        b[1].append(key)
    return [b[1] for b in bins if b[1]]


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ssh", required=True, help="the ssh command for the cable's addresses (without a host)")
    ap.add_argument("--addr", action="append", required=True, help="the other station's address on a cable")
    ap.add_argument("--other", required=True, help="ssh command and host of the other station (listings, checks)")
    ap.add_argument("--pair", action="append", required=True, help="SRC=DST folders")
    ap.add_argument("--manifest", default="", help="SRC_ROOT=DST_ROOT of a download with MANIFEST.sha256")
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--streams", type=int, default=8, help="rsync streams per cable address")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    pairs = [tuple(p.split("=", 1)) for p in a.pair]
    src_remote, dst_remote = (a.other, "") if a.pull else ("", a.other)
    who = ("the other station", "this station") if a.pull else ("this station", "the other station")

    # what is there, what is missing
    todo, total, have = [], 0, 0
    for i, (s, d) in enumerate(pairs):
        src = listing(s, src_remote)
        if not src:
            say(f"PROBLEM nothing to copy: {s} on {who[0]} holds no files")
            return 1
        dst = listing(d, dst_remote)
        for rel, (size, t) in src.items():
            total += size
            if dst.get(rel) == (size, t):
                have += size
            else:
                todo.append((size, (i, rel)))
    need = sum(size for size, _ in todo)
    say(f"{gb(total)} in {len(pairs)} folder(s); {gb(have)} already on {who[1]}; {gb(need)} to copy in {len(todo)} files")
    if not todo:
        say("nothing to copy")
    else:
        for i, (s, d) in enumerate(pairs):
            free = free_bytes(d, dst_remote)
            part = sum(size for size, (j, _) in todo if j == i)
            if 0 <= free < part:
                say(f"PROBLEM {d} on {who[1]} has {gb(free)} free, {gb(part)} are needed")
                return 1
        lanes = [(addr, k) for k in range(max(1, a.streams)) for addr in a.addr]
        lists = deal(todo, len(lanes))
        say(f"{len(lists)} rsync streams over {', '.join(a.addr)}" + (" (dry run: nothing copied)" if a.dry_run else ""))
        if a.dry_run:
            for k, keys in enumerate(lists):
                say(f"  stream {k + 1} via {lanes[k][0]}: {len(keys)} files, "
                    f"{gb(sum(size for size, key in todo if key in set(keys)))}")
        else:
            for _, d in pairs:                                  # (the receiving folders, made first)
                cmd = f"mkdir -p {shlex.quote(d)}"
                rc, _, err = sh(f"{dst_remote} {shlex.quote(cmd)}" if dst_remote else cmd)
                if rc:
                    say(f"PROBLEM cannot make {d} on {who[1]}: {err.strip()[:200]}")
                    return 1
            if copy(a, pairs, todo, lists, lanes, need) != 0:
                return 1
    if a.manifest and not a.dry_run:
        return check_sums(a, who)
    if not a.manifest:
        say("rsync checked every file it copied (no MANIFEST.sha256 beside these folders to check against)")
    return 0


def copy(a, pairs, todo, lists, lanes, need) -> int:
    sizes = {key: size for size, key in todo}
    done = {"bytes": 0, "files": 0}
    fails = []
    lock = threading.Lock()
    tmp = tempfile.mkdtemp(prefix="duo-sync-")

    def stream(k, keys):
        addr = lanes[k][0]
        by_pair = {}
        for i, rel in keys:
            by_pair.setdefault(i, []).append(rel)
        for i, rels in sorted(by_pair.items()):
            s, d = pairs[i]
            lst = os.path.join(tmp, f"s{k}-{i}")
            with open(lst, "w") as f:
                f.write("\n".join(rels) + "\n")
            src, dst = (f"{addr}:{s.rstrip('/')}/", d.rstrip("/") + "/") if a.pull else \
                (s.rstrip("/") + "/", f"{addr}:{d.rstrip('/')}/")
            cmd = ["rsync", "-a", "--whole-file", "--inplace", "--partial", f"--files-from={lst}",
                   "--out-format=%l %n", "-e", a.ssh, src, dst]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            for line in p.stdout:
                x = line.decode(errors="replace").rstrip("\n").split(" ", 1)
                if len(x) == 2 and x[0].isdigit() and (i, x[1]) in sizes:
                    with lock:
                        done["bytes"] += int(x[0])
                        done["files"] += 1
            err = p.stderr.read().decode(errors="replace")
            if p.wait() != 0:
                with lock:
                    fails.append(f"stream {k + 1} ({addr}, {s}): rsync exit {p.returncode}: {err.strip()[-300:]}")

    t0 = time.time()
    ths = [threading.Thread(target=stream, args=(k, keys), daemon=True) for k, keys in enumerate(lists)]
    for t in ths:
        t.start()
    last = t0
    while any(t.is_alive() for t in ths):
        time.sleep(0.5)
        if time.time() - last >= 30:
            last = time.time()
            with lock:
                b, n = done["bytes"], done["files"]
            say(f"  {gb(b)} of {gb(need)}, {n} of {len(todo)} files, {b / max(1e-9, last - t0) / 1e9:.1f} GB/s")
    for t in ths:
        t.join()
    try:
        for f in os.listdir(tmp):
            os.unlink(os.path.join(tmp, f))
        os.rmdir(tmp)
    except OSError:
        pass
    dt = time.time() - t0
    if fails:
        for f in fails:
            say(f"PROBLEM {f}")
        say("the copy stopped part way: run it again, it goes on from where it stopped")
        return 1
    say(f"copied {gb(need)} in {dt / 60:.1f} min ({need / max(dt, 1e-9) / 1e9:.1f} GB/s)")
    return 0


def check_sums(a, who) -> int:
    s, d = a.manifest.split("=", 1)
    remote = "" if a.pull else a.other
    cmd = (f"cd {shlex.quote(d)} && [ -f MANIFEST.sha256 ] && diff <(sort -k2 MANIFEST.sha256) <(cut -c67- MANIFEST.sha256 "
           "| xargs -d '\\n' -P 16 -n 4 sha256sum 2> /dev/null | sort -k2) | grep '^<' | cut -c69- | head -5")
    say(f"checking every file of MANIFEST.sha256 on {who[1]} (it reads all of them once)")
    t0 = time.time()
    rc, out, err = sh(f"{remote} {shlex.quote('bash -c ' + shlex.quote(cmd))}" if remote else ["bash", "-c", cmd])
    if rc not in (0, 1) or err.strip():
        say(f"PROBLEM the check of MANIFEST.sha256 did not run: {(err or out).strip()[:300]}")
        return 1
    bad = [x for x in out.splitlines() if x.strip()]
    if bad:
        say(f"PROBLEM files that differ from MANIFEST.sha256 on {who[1]} (the first {len(bad)}): {', '.join(bad)}. "
            "Run ./duo.sh sync --data again: it copies files whose size or time differ; a file of the same size and "
            "time but other contents: delete it there and run it again")
        return 1
    say(f"every file matches MANIFEST.sha256 ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
