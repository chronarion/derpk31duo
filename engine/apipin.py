"""K31_API_CPUS (k31.sh, after the engine is ready; off unless set): vLLM's API server in the engine's container (the
python process `vllm serve`, the parent of VLLM::EngineCore) pinned to the given cores with every one of its threads.
New threads inherit the setting. The engine's own process (VLLM::EngineCore, whose threads the engine places itself) is
not touched. It runs inside the container (docker exec), where the process is the same user's: no capability needed.
One line out: "api PID: N of M threads, BEFORE -> AFTER" (exit 0), or "api: FAILED ..." (exit 1).
   docker exec -i NAME python3 -I - 56-69 < apipin.py"""
import os
import sys


def parse(s):
    r = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        r.update(range(int(a), int(b or a) + 1))
    return r


def text(cs):
    cs, out, i = sorted(cs), [], 0
    while i < len(cs):
        j = i
        while j + 1 < len(cs) and cs[j + 1] == cs[j] + 1:
            j += 1
        out.append(f"{cs[i]}-{cs[j]}" if j > i else f"{cs[i]}")
        i = j + 1
    return ",".join(out)


def main():
    try:
        want = parse(sys.argv[1])
    except (IndexError, ValueError):
        print(f"api: FAILED: '{' '.join(sys.argv[1:])}' is not a core list such as 56-69")
        return 1
    par = set()
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            if open(f"/proc/{p}/comm").read().strip().startswith("VLLM::EngineCor"):
                st = open(f"/proc/{p}/status").read()
                par.add(int(st.split("PPid:")[1].split()[0]))
        except (OSError, IndexError, ValueError):
            pass
    if len(par) != 1:
        print(f"api: FAILED: {len(par)} parents of VLLM::EngineCore ({sorted(par)})")
        return 1
    a = par.pop()
    cmd = open(f"/proc/{a}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
    if "vllm" not in cmd or "serve" not in cmd:
        print(f"api: FAILED: {a} is not vLLM's API server ({cmd[:80]})")
        return 1
    allowed = os.sched_getaffinity(0)               # (this process's: the container's cores)
    if not want <= allowed:
        print(f"api: FAILED: cores {text(want)} are not all among the container's ({text(allowed)})")
        return 1
    before = text(os.sched_getaffinity(a))
    tids = sorted(int(t) for t in os.listdir(f"/proc/{a}/task"))
    n = 0
    for t in tids:
        try:
            os.sched_setaffinity(t, want)
            n += 1
        except OSError:
            pass                                    # (a thread that ended meanwhile)
    after = set()
    for t in tids:
        try:
            after.add(text(os.sched_getaffinity(t)))
        except OSError:
            pass
    print(f"api {a}: {n} of {len(tids)} threads, {before} -> {' / '.join(sorted(after))}")
    return 0 if n and after == {text(want)} else 1


if __name__ == "__main__":
    sys.exit(main())
