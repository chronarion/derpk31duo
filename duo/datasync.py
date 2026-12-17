"""The model data to the other station over the direct cable (./duo.sh sync --data runs this; CPU and drive only).

  python3 -I duo/datasync.py --ssh "SSH COMMAND" --addr ADDRESS [--addr ADDRESS2] --other "SSH COMMAND AND HOST"
                             --pair SRC=DST [--pair ...] [--manifest SRC_ROOT=DST_ROOT] [--pull] [--streams N] [--dry-run]
  python3 -I duo/datasync.py --target JSON_SPEC [--target ...] [--parallel N] [--pull] [--streams N] [--dry-run]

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
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import types

_SAY_LOCK = threading.Lock()


def say(msg: str, prefix: str = "") -> None:
    with _SAY_LOCK:
        print(f"{prefix}{msg}", flush=True)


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


def _parse_pair(p) -> tuple:
    if isinstance(p, (list, tuple)) and len(p) == 2 and p[0] and p[1]:
        return str(p[0]), str(p[1])
    if isinstance(p, str) and "=" in p:
        s, d = p.split("=", 1)
        if s and d:
            return s, d
    raise ValueError(f"invalid pair {p!r}: expected 'SRC=DST' or [SRC, DST]")


def _parse_target(raw: str, idx: int) -> dict:
    try:
        obj = json.loads(raw)
    except ValueError as ex:
        raise ValueError(f"not valid JSON ({ex})") from ex
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    ssh = obj.get("ssh", "")
    other = obj.get("other", "")
    addrs = obj.get("addrs", [])
    pairs_in = obj.get("pairs", [])
    manifest = obj.get("manifest", "") or ""
    label = str(obj.get("label") or f"target-{idx + 1}")
    if not isinstance(ssh, str) or not ssh.strip():
        raise ValueError("missing non-empty 'ssh'")
    if not isinstance(other, str) or not other.strip():
        raise ValueError("missing non-empty 'other'")
    if not isinstance(addrs, list) or not addrs or not all(isinstance(x, str) and x.strip() for x in addrs):
        raise ValueError("missing non-empty list 'addrs'")
    if not isinstance(pairs_in, list) or not pairs_in:
        raise ValueError("missing non-empty list 'pairs'")
    pairs = [_parse_pair(p) for p in pairs_in]
    if not isinstance(manifest, str):
        raise ValueError("'manifest' must be a string")
    return {"label": label, "ssh": ssh, "addrs": [x.strip() for x in addrs], "other": other, "pairs": pairs,
            "manifest": manifest}


def sync_one(target_cfg: dict, *, pull: bool, streams: int, dry_run: bool, prefix: str = "") -> int:
    """Sync model data with a single peer described by target_cfg ({label, ssh, addrs, other, pairs, manifest})."""
    pairs = [_parse_pair(p) for p in target_cfg["pairs"]]
    addrs = list(target_cfg["addrs"])
    other = target_cfg["other"]
    manifest = target_cfg.get("manifest") or ""
    cfg = types.SimpleNamespace(ssh=target_cfg["ssh"], addr=addrs, other=other, manifest=manifest, pull=pull,
                                streams=streams, dry_run=dry_run)
    src_remote, dst_remote = (other, "") if pull else ("", other)
    who = ("the other station", "this station") if pull else ("this station", "the other station")

    # what is there, what is missing
    todo, total, have = [], 0, 0
    for i, (s, d) in enumerate(pairs):
        src = listing(s, src_remote)
        if not src:
            say(f"PROBLEM nothing to copy: {s} on {who[0]} holds no files", prefix)
            return 1
        dst = listing(d, dst_remote)
        for rel, (size, t) in src.items():
            total += size
            if dst.get(rel) == (size, t):
                have += size
            else:
                todo.append((size, (i, rel)))
    need = sum(size for size, _ in todo)
    say(f"{gb(total)} in {len(pairs)} folder(s); {gb(have)} already on {who[1]}; {gb(need)} to copy in {len(todo)} files",
        prefix)
    if not todo:
        say("nothing to copy", prefix)
    else:
        for i, (s, d) in enumerate(pairs):
            free = free_bytes(d, dst_remote)
            part = sum(size for size, (j, _) in todo if j == i)
            if 0 <= free < part:
                say(f"PROBLEM {d} on {who[1]} has {gb(free)} free, {gb(part)} are needed", prefix)
                return 1
        lanes = [(addr, k) for k in range(max(1, streams)) for addr in addrs]
        lists = deal(todo, len(lanes))
        say(f"{len(lists)} rsync streams over {', '.join(addrs)}" + (" (dry run: nothing copied)" if dry_run else ""),
            prefix)
        if dry_run:
            for k, keys in enumerate(lists):
                say(f"  stream {k + 1} via {lanes[k][0]}: {len(keys)} files, "
                    f"{gb(sum(size for size, key in todo if key in set(keys)))}", prefix)
        else:
            for _, d in pairs:                                  # (the receiving folders, made first)
                cmd = f"mkdir -p {shlex.quote(d)}"
                rc, _, err = sh(f"{dst_remote} {shlex.quote(cmd)}" if dst_remote else cmd)
                if rc:
                    say(f"PROBLEM cannot make {d} on {who[1]}: {err.strip()[:200]}", prefix)
                    return 1
            if copy(cfg, pairs, todo, lists, lanes, need, prefix=prefix) != 0:
                return 1
    if manifest and not dry_run:
        return check_sums(cfg, who, prefix=prefix)
    if not manifest:
        say("rsync checked every file it copied (no MANIFEST.sha256 beside these folders to check against)", prefix)
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ssh", default="", help="the ssh command for the cable's addresses (without a host)")
    ap.add_argument("--addr", action="append", default=[], help="the other station's address on a cable")
    ap.add_argument("--other", default="", help="ssh command and host of the other station (listings, checks)")
    ap.add_argument("--pair", action="append", default=[], help="SRC=DST folders")
    ap.add_argument("--manifest", default="", help="SRC_ROOT=DST_ROOT of a download with MANIFEST.sha256")
    ap.add_argument("--target", action="append", default=[],
                    help="JSON target {label, ssh, addrs, other, pairs, manifest} (repeat for N > 2)")
    ap.add_argument("--parallel", type=int, default=1, help="concurrent --target syncs (default 1)")
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--streams", type=int, default=8, help="rsync streams per cable address")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.target:
        if a.ssh or a.addr or a.other or a.pair or a.manifest:
            ap.error("--target cannot be combined with --ssh/--addr/--other/--pair/--manifest")
        if a.parallel < 1:
            say(f"PROBLEM --parallel {a.parallel}: expected >= 1")
            return 1
        targets = []
        for i, raw in enumerate(a.target):
            try:
                targets.append(_parse_target(raw, i))
            except ValueError as ex:
                say(f"PROBLEM invalid --target #{i + 1}: {ex}")
                return 1
        if a.pull and len(targets) > 1:
            say("PROBLEM --pull requires a single source station")
            return 1
        if a.parallel == 1 or len(targets) == 1:
            rcs = [sync_one(t, pull=a.pull, streams=a.streams, dry_run=a.dry_run, prefix=f"[{t['label']}] ")
                   for t in targets]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(a.parallel, len(targets))) as ex:
                futs = [ex.submit(sync_one, t, pull=a.pull, streams=a.streams, dry_run=a.dry_run,
                                  prefix=f"[{t['label']}] ") for t in targets]
                rcs = [f.result() for f in futs]
        return 0 if all(rc == 0 for rc in rcs) else 1
    missing = [flag for flag, val in (("--ssh", a.ssh), ("--addr", a.addr), ("--other", a.other), ("--pair", a.pair))
               if not val]
    if missing:
        ap.error("the following arguments are required: " + ", ".join(missing))
    target_cfg = {"label": "", "ssh": a.ssh, "addrs": a.addr, "other": a.other, "pairs": a.pair, "manifest": a.manifest}
    return sync_one(target_cfg, pull=a.pull, streams=a.streams, dry_run=a.dry_run, prefix="")


def copy(a, pairs, todo, lists, lanes, need, prefix: str = "") -> int:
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
            say(f"  {gb(b)} of {gb(need)}, {n} of {len(todo)} files, {b / max(1e-9, last - t0) / 1e9:.1f} GB/s", prefix)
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
            say(f"PROBLEM {f}", prefix)
        say("the copy stopped part way: run it again, it goes on from where it stopped", prefix)
        return 1
    say(f"copied {gb(need)} in {dt / 60:.1f} min ({need / max(dt, 1e-9) / 1e9:.1f} GB/s)", prefix)
    return 0


def check_sums(a, who, prefix: str = "") -> int:
    s, d = a.manifest.split("=", 1)
    remote = "" if a.pull else a.other
    cmd = (f"cd {shlex.quote(d)} && [ -f MANIFEST.sha256 ] && diff <(sort -k2 MANIFEST.sha256) <(cut -c67- MANIFEST.sha256 "
           "| xargs -d '\\n' -P 16 -n 4 sha256sum 2> /dev/null | sort -k2) | grep '^<' | cut -c69- | head -5")
    say(f"checking every file of MANIFEST.sha256 on {who[1]} (it reads all of them once)", prefix)
    t0 = time.time()
    rc, out, err = sh(f"{remote} {shlex.quote('bash -c ' + shlex.quote(cmd))}" if remote else ["bash", "-c", cmd])
    if rc not in (0, 1) or err.strip():
        say(f"PROBLEM the check of MANIFEST.sha256 did not run: {(err or out).strip()[:300]}", prefix)
        return 1
    bad = [x for x in out.splitlines() if x.strip()]
    if bad:
        say(f"PROBLEM files that differ from MANIFEST.sha256 on {who[1]} (the first {len(bad)}): {', '.join(bad)}. "
            "Run ./duo.sh sync --data again: it copies files whose size or time differ; a file of the same size and "
            "time but other contents: delete it there and run it again", prefix)
        return 1
    say(f"every file matches MANIFEST.sha256 ({(time.time() - t0) / 60:.1f} min)", prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
