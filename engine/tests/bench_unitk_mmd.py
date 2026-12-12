"""MM-D's table writer in unitk (docs/mmd-design.md 3.2; gate: +1.0 us per call at T 5) on the GB300: unitk.plan
with the served flags (K31_STRONG 3, STAGE_ALL, ACCEPTED's pending rows, NOPREP_UNITK's index half, PDL) with the
writer (`on`: mmd=) against the same build without it (`off`: MMD compiled out), each arm in a fresh process with its
own Triton cache dir, compiled and warmed before it is measured, the arms alternated (off, on, off, on). Code runs
cold as served: every unitk call follows its layer's router GEMV (w8a16.linear16, 896 x 7,168) and top-k, eight
layers per CUDA-graph replay (each with its own weights, 103 MB in all). Per T: the median replay / 8 = one layer's
router + top-k + unitk; on - off = the writer's cost. Also, in the `on` arm: every layer's table equals
k31_engine/mmdtab.build's from the index half unitk wrote (its defined fields), and two replays of the same picks give
the same bytes (the call counter aside).
env: TS (1,4,5,8,16), REPS (200), ROUNDS (2)
   python3 tests/bench_unitk_mmd.py      (in the image, a GB300)"""
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TS = [int(v) for v in os.environ.get("TS", "1,4,5,8,16").split(",")]
REPS = int(os.environ.get("REPS", "200"))
L = 8


def child(arm):
    sys.path.insert(0, os.path.join(HERE, ".."))
    import torch
    from k31_engine import mmdtab, unitk, w8a16
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5)
    E, NH = 896, 16
    rmaps, bmaps = [], []
    for _ in range(L):                                      # rows 0..15 staging, 253 resident experts at 16..268
        p = torch.randperm(E, device=dev, generator=g)
        rm = torch.full((E,), -1, dtype=torch.int32, device=dev)
        rm[p[:253]] = torch.arange(16, 269, dtype=torch.int32, device=dev)
        bm = torch.full((E,), -1, dtype=torch.int32, device=dev)
        bm[p[253:753]] = torch.arange(500, dtype=torch.int32, device=dev)
        rmaps.append(rm)
        bmaps.append(bm)
    wr = [(torch.randn(E, 7168, device=dev, generator=g) * 0.02).to(torch.bfloat16) for _ in range(L)]
    for T in TS:
        x = torch.randn(T, 7168, device=dev, generator=g).to(torch.bfloat16)
        out = [torch.empty(T, 16, dtype=torch.int32, device=dev) for _ in range(L)]
        stage = [torch.empty(16, dtype=torch.int32, device=dev) for _ in range(L)]
        score = [torch.rand(E, device=dev, generator=g) for _ in range(L)]
        stats = [torch.zeros(4, dtype=torch.int32, device=dev) for _ in range(L)]
        pend = [(torch.full((16, 16), -1, dtype=torch.int32, device=dev), torch.zeros(16, 16, device=dev),
                 torch.zeros(1, dtype=torch.int32, device=dev)) for _ in range(L)]
        mm = [(torch.zeros(16, 16, dtype=torch.int64, device=dev), torch.zeros(16, 16, device=dev), None) for _ in range(L)]
        tbl = [torch.zeros(mmdtab.TABLE_BYTES, dtype=torch.uint8, device=dev) for _ in range(L)]

        def step():
            for j in range(L):
                logits = w8a16.linear16(x, wr[j])
                vals, ids = torch.topk(logits, 16, dim=-1)
                w = torch.softmax(vals, dim=-1)
                unitk.plan(ids.int(), w, rmaps[j], bmaps[j], 3, 0, out=out[j], stage=stage[j], score=score[j], lam=0.98,
                           stats=stats[j], pend=pend[j], allrows=True, mm=mm[j],
                           mmd=(tbl[j], NH) if arm == "on" else None)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()                                      # compiles (this arm's cache dir) and first uses
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            step()
        for _ in range(50):
            gr.replay()                                     # warm
        torch.cuda.synchronize()
        ts = []
        for _ in range(REPS):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            gr.replay()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b) * 1000.0 / L)
        print(f"UNITK {arm} T {T}: {statistics.median(ts):.2f} us per layer (router, top-k, unitk; p10 "
              f"{sorted(ts)[len(ts) // 10]:.2f}, p90 {sorted(ts)[9 * len(ts) // 10]:.2f})", flush=True)
        if arm == "on":
            torch.cuda.synchronize()
            ok = 0
            for j in range(L):
                seq = int(tbl[j][12:16].view(torch.int32).item())
                ref = mmdtab.build(mm[j][0][:T], mm[j][1][:T], NH, seq=seq)
                n = int(ref[0:4].view(torch.int32).item())
                f = (slice(0, 52), slice(mmdtab.RM_OFF, mmdtab.RM_OFF + 4 * n),
                     slice(mmdtab.SLOTS_OFF, mmdtab.SLOTS_OFF + 8 * n), slice(mmdtab.W_OFF, mmdtab.W_OFF + 64 * n))
                ok += all(torch.equal(tbl[j][s_].cpu(), ref[s_]) for s_ in f)
            before = [t_.clone() for t_ in tbl]
            gr.replay()
            torch.cuda.synchronize()
            same = sum(torch.equal(torch.cat([before[j][:12], before[j][16:]]), torch.cat([tbl[j][:12], tbl[j][16:]]))
                       for j in range(L))
            print(f"UNITK on T {T}: tables = the reference {ok} of {L}; a replay of the same picks gives the same "
                  f"bytes {same} of {L}", flush=True)
        del gr


if len(sys.argv) > 2 and sys.argv[1] == "--child":
    child(sys.argv[2])
    sys.exit(0)

res, fails = {}, []
for rnd in range(int(os.environ.get("ROUNDS", "2"))):
    for arm in ("off", "on"):
        env = dict(os.environ, TRITON_CACHE_DIR=f"/tmp/tc-unitk-{arm}", K31_PDL="1")
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", arm], env=env,
                           capture_output=True, text=True, timeout=1200)
        print(r.stdout, end="", flush=True)
        if r.returncode != 0:
            print(f"UNITK {arm}: exit {r.returncode}: {r.stderr[-800:]}", flush=True)
            fails.append(arm)
        for ln in r.stdout.splitlines():
            if ln.startswith(f"UNITK {arm} T "):
                T = int(ln.split()[3].rstrip(":"))
                res.setdefault((arm, T), []).append(float(ln.split()[4]))
            if ln.startswith("UNITK on T ") and ("reference 8 of 8" not in ln or "bytes 8 of 8" not in ln):
                fails.append(ln)
for T in TS:
    if (("off", T) in res) and (("on", T) in res):
        off, on = statistics.median(res[("off", T)]), statistics.median(res[("on", T)])
        print(f"UNITK T {T}: off {off:.2f}, on {on:.2f} us per layer: the writer {on - off:+.2f} us"
              f"{' (gate: +1.0 at T 5)' if T == 5 else ''}", flush=True)
        if T == 5 and on - off > 1.0:
            fails.append("gate")
print(f"UNITK MMD TEST: {'PASS' if not fails else 'FAIL ' + str(fails)[:300]}")
sys.exit(1 if fails else 0)
