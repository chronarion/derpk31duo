"""Inside duo/sim/run.sh's container: the N >= 2 simulated engines (SIM_RANKS, default 2), the front, then the checks."""
import functools
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

N_RANKS = int(os.environ.get("SIM_RANKS", "2") or 2)
ROLES = [chr(65 + i) for i in range(N_RANKS)]
PORT = {s: (28114 if i == 0 else 28180 + i) for i, s in enumerate(ROLES)}
CTL = {s: 28861 + i for i, s in enumerate(ROLES)}
UDP = {s: 28830 + i for i, s in enumerate(ROLES)}
JITTER_DEFAULT = ("2", "5", "3", "4")
FRONT = 28150
OUT = "/out"
procs: dict = {}
print = functools.partial(print, flush=True)                 # noqa: A001


def get(url: str, secs: float = 3.0):
    with urllib.request.urlopen(url, timeout=secs) as r:
        return json.loads(r.read() or b"null") if "json" in (r.headers.get("Content-Type") or "") else r.status


def up(url: str) -> bool:
    try:
        get(url)
        return True
    except OSError:
        return False


def engine(s: str) -> None:
    peers = [p for p in ROLES if p != s]
    env = dict(os.environ, K31_SIM="1", VLLM_USE_V2_MODEL_RUNNER="1", PYTHONPATH="/r/duo/sim/site:/r/engine", HF_HUB_OFFLINE="1", K31_DUO_MODES="1",
               K31_LS_ADMIT="1", K31_LS_RANKS=str(N_RANKS), K31_DUO_CTL=f"127.0.0.1:{CTL[s]}",
               K31_DUO_WARM_MS="60000", SIM_ROLE=s, SIM_PORT=str(UDP[s]),
               SIM_PEER=f"127.0.0.1:{UDP[peers[0]]}",
               SIM_PEERS=",".join(f"127.0.0.1:{UDP[p]}" for p in peers),
               SIM_PEER_ROLES=",".join(peers))
    env.setdefault("SIM_JITTER_MS", JITTER_DEFAULT[ROLES.index(s) % len(JITTER_DEFAULT)])
    env.setdefault("SIM_LS_MS", "1000")
    env.setdefault("SIM_EAGER_MS", "5000")
    spec = {"model": "/draft", "num_speculative_tokens": 4, "method": "dspark", "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block"}
    by = [int(k) for k in os.environ.get("K31_DRAFTS_BY", "").split(",") if k.strip()]       # (k31.sh's, for the engines)
    if by:
        spec["num_speculative_tokens_per_batch_size"] = [[n + 1, n + 1, k] for n, k in enumerate(by)]
    # SIM_VISION=1: images on, as VISION=1 starts the engines (vLLM's image path in the API server and the scheduler;
    # the stand-in computes nothing of them)
    vis = ["--limit-mm-per-prompt", '{"image":8}'] if os.environ.get("SIM_VISION", "0") == "1" else ["--language-model-only"]
    cmd = ["vllm", "serve", "/model", "--served-model-name", "kimi-k3.1-pro", "--trust-remote-code",
           *vis, "--max-model-len", os.environ.get("SIM_MAXLEN", "65536"), "--max-num-seqs", "8", "--max-num-batched-tokens", "8192",
           "--reasoning-parser", "kimi_k3", "--tool-call-parser", "kimi_k3", "--enable-auto-tool-choice",
           "--distributed-executor-backend", "k31sim.exec.SimExecutor", "--host", "127.0.0.1", "--port", str(PORT[s]),
           "--enable-log-requests"]
    if os.environ.get("SIM_SPEC", "1") == "1":
        cmd += ["--speculative-config", json.dumps(spec)]
    procs[s] = subprocess.Popen(cmd, env=env, stdout=open(f"{OUT}/engine-{s}.log", "w"), stderr=subprocess.STDOUT,
                                start_new_session=True)


def kill(s: str) -> None:
    os.killpg(procs[s].pid, signal.SIGKILL)
    procs[s].wait()


def killer() -> None:
    while not os.path.exists(f"{OUT}/kill"):
        time.sleep(0.2)
    s = os.environ.get("SIM_KILL", "B")
    kill(s)
    print(f"SIM: engine {s} killed")


def front() -> None:
    homes = os.environ.get("SIM_HOMES", "".join(ROLES))
    if N_RANKS == 2:
        cmd = ["python3", "-I", "/r/duo/front.py", "--host", "127.0.0.1", "--port", str(FRONT), "--a",
               f"http://127.0.0.1:{PORT['A']}", "--b", f"http://127.0.0.1:{PORT['B']}", "--a-ctl", f"http://127.0.0.1:{CTL['A']}",
               "--b-ctl", f"http://127.0.0.1:{CTL['B']}", "--max", "8", "--homes", homes, "--warm"]
    else:
        cmd = ["python3", "-I", "/r/duo/front.py", "--host", "127.0.0.1", "--port", str(FRONT),
               "--engines", ",".join(f"http://127.0.0.1:{PORT[s]}" for s in ROLES),
               "--ctls", ",".join(f"http://127.0.0.1:{CTL[s]}" for s in ROLES),
               "--roles", ",".join(ROLES), "--max", "8", "--homes", homes, "--warm"]
    procs["front"] = subprocess.Popen(
        cmd + (["--test-hooks"] if os.environ.get("SIM_TEST_HOOKS") == "1" else []),
        stdout=open(f"{OUT}/front.log", "a"), stderr=subprocess.STDOUT)


def restart_front() -> None:
    """SIM_RESTART_FRONT=secs: the front is killed that long after the phases began, and started again; =file: when
    OUT/kill.front appears (lcedge.py's restart writes it)."""
    if os.environ["SIM_RESTART_FRONT"] == "file":
        while not os.path.exists(f"{OUT}/kill.front"):
            time.sleep(0.2)
    else:
        time.sleep(float(os.environ["SIM_RESTART_FRONT"]))
    procs["front"].kill()
    procs["front"].wait()
    print("SIM: the front killed and started again")
    front()


def main() -> int:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    for s in ROLES:
        engine(s)
    while not all(up(f"http://127.0.0.1:{p}/health") for p in PORT.values()):
        time.sleep(1)
        if any(p.poll() is not None for p in procs.values()) or time.time() - t0 > 240:
            print("SIM: FAILED: an engine did not start")
            return 1
    print(f"SIM: {'both' if N_RANKS == 2 else f'all {N_RANKS}'} engines up in {time.time() - t0:.0f} s")
    front()
    url = f"http://127.0.0.1:{FRONT}"
    t1 = time.time()
    while True:
        time.sleep(0.5)
        try:
            if get(url + "/duo/health")["ready"]:
                break
        except OSError:
            pass
        if time.time() - t1 > 120 or procs["front"].poll() is not None:
            print("SIM: FAILED: the front is not ready")
            return 1
    print(f"SIM: the front ready after {time.time() - t1:.0f} s")
    threading.Thread(target=killer, daemon=True).start()
    if os.environ.get("SIM_RESTART_FRONT"):
        threading.Thread(target=restart_front, daemon=True).start()
    phases = "arrivals,cells,long,prompts,stops,json,soak,kill" if what == "all" else what
    if os.environ.get("SIM_CMD"):                            # another client instead (URL: the front)
        rc = subprocess.run(["bash", "-c", os.environ["SIM_CMD"]], env=dict(os.environ, URL=url)).returncode
        print(json.dumps(get(url + "/duo/health")["counters"]))
        return rc
    rc = subprocess.run(["python3", "-I", "/r/duo/lcfront.py", url, f"{OUT}/lcfront.json", "--phases", phases, "--metrics",
                         f"http://127.0.0.1:{PORT['A']}", "--killfile", f"{OUT}/kill", "--tag", "SIM", "--sim", "--tokens",
                         os.environ.get("SIM_TOKENS", "512"), "--metrics-b", f"http://127.0.0.1:{PORT['B']}",
                         "--ctl-a", f"http://127.0.0.1:{CTL['A']}", "--ctl-b", f"http://127.0.0.1:{CTL['B']}"]).returncode
    print(json.dumps(get(url + "/duo/health")["counters"]))
    if procs["A"].poll() is None:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT['A']}/metrics", timeout=5) as r:
            print("SIM: engine A:", [x for x in r.read().decode().splitlines() if x.startswith("vllm:num_preemptions_total")])
    for p in procs.values():
        p.terminate()
    time.sleep(2)
    print("SIM: ALL PASS" if rc == 0 else "SIM: FAILED")
    return rc


if __name__ == "__main__":
    rc = main()
    for p in procs.values():
        try:
            p.kill()
        except OSError:
            pass
    os._exit(rc)
