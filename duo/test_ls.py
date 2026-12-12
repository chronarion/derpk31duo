"""lockstep.py (K31_LS) end to end with both stations in one process on one GPU: B listens, A dials, their queue pairs
meet through the NIC (RoCE, the station's own address), each has its own owner table, proxy and step counter:
  owners    both tables have the same checksum and every expert has exactly one owner
  mask      on random picks every valid pick is kept by exactly one station; the weights are not touched
  exchange  per MoE layer both stations send and receive at once: A's and B's sums are bit-equal and equal
            bf16(C_A + C_B) (BF16 wire); a forward of 92 layers in a row from CUDA graphs on both stations
  steps     engine steps that differ between the stations (empty ones too) do not move the counter: the next forward
            still pairs (the counter advances in the forward; run with K31_LS_TIMEOUT_MS small, a failure times out)
  desync    a changed word of h on one station is counted by both receivers; a change in a padding row (past the
            step's real rows) is not
  timing    92 exchanges in a row (no compute between): us per layer
Each station launches from its own thread, as two engines do: one thread launching both blocked in A's launches (a
stream holds about 1024 pending operations: 256 exchanges) while A's receives waited for B, which it had not launched.
   python3 -I test_ls.py [ADDR] [T]       (mounts as svc.sh's: /duo, /duo-src; /engine on sys.path)   ("LS: ALL PASS")"""
import os
import sys
import threading
import time

os.environ["K31_LS_UPST"] = "1"                                    # the staged up-projection path too
os.environ["K31_LS_DUMP_DIR"] = "/tmp/lsdump-test"                 # the mismatch dumps (checked below)
os.makedirs("/tmp/lsdump-test", exist_ok=True)
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import lockstep, w8i  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PORT = int(os.environ.get("PORT", "18890"))
dev = torch.device("cuda")
layers = list(range(1, 93))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


box = {}


def make_b():
    try:
        box["B"] = lockstep.LockStep(layers, dev, role="B", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=13)
    except Exception as ex:                                  # noqa: BLE001
        box["err"] = ex


th = threading.Thread(target=make_b)
th.start()
time.sleep(1.0)
# a station's errors: receive timeouts, input / owner checksum mismatches, sends that gave up waiting for the proxy
# (status [4], sends that waited for it, is no error)
bad = lambda X: int(X.status[:4].sum())  # noqa: E731
A = lockstep.LockStep(layers, dev, role="A", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=12)
th.join()
if "err" in box:
    raise box["err"]
B = box["B"]
# CUDA loads a kernel at its first launch, and loading one can wait for all work on the GPU: B's first sleep (the
# run-ahead case below) waited for A's receives, which waited for B (UT6: every receive of A timed out). Load it now.
torch.cuda._sleep(1)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()
check(f"owner tables: checksums {A.owner_cks:016x} / {B.owner_cks:016x}; every expert has one owner",
      A.owner_cks == B.owner_cks and bool(((A.mine + B.mine) == 1).all()))
g = torch.Generator(device=dev).manual_seed(9)
ids = torch.randint(0, 896, (T, 16), generator=g, device=dev, dtype=torch.int32)
ids[0, 3] = -1
ia, ib = ids.clone(), ids.clone()
A.mask(40, ia)
B.mask(40, ib)
kept = (ia >= 0).int() + (ib >= 0).int()
check(f"mask: each valid pick kept by exactly one station (A {int((ia >= 0).sum())}, B {int((ib >= 0).sum())} of "
      f"{int((ids >= 0).sum())})", bool((kept == (ids >= 0).int()).all()))
sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
h = torch.randn((T, 7168), generator=g, device=dev).to(torch.bfloat16)
CA = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
CB = [(torch.randn((T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]


def both(work):
    """work("A") and work("B"), each from its own thread (as two engines launch); an error in either is raised here"""
    errs = []

    def run(who):
        try:
            work(who)
        except Exception as ex:  # noqa: BLE001
            errs.append(ex)
    ths = [threading.Thread(target=run, args=(w,)) for w in "AB"]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        raise errs[0]


def forward(hA=h, hB=h):
    """one forward's 92 exchanges on both stations (each on its own stream, from its own thread)"""
    outs = {"A": [], "B": []}
    sta = {"A": (A, sA, CA, hA), "B": (B, sB, CB, hB)}

    def work(who):
        ls, st, C, hh = sta[who]
        with torch.cuda.stream(st):
            ls.step(T)
            for L, c in zip(layers, C):
                outs[who].append(ls.exchange(L, c, hh))
    both(work)
    return outs


outs = forward()
torch.cuda.synchronize()
eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
ref = all(torch.equal(a, (ca.float() + cb.float()).to(torch.bfloat16)) for a, ca, cb in zip(outs["A"], CA, CB))
check(f"92 exchanges: A == B {eq}, == bf16(C_A + C_B) {ref}; status A {A.status.tolist()} B {B.status.tolist()}",
      eq and ref and bad(A) == 0 and bad(B) == 0)
# from CUDA graphs: the step counters tag the replays
gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
bufA = [torch.zeros_like(c) for c in CA]
bufB = [torch.zeros_like(c) for c in CB]
with torch.cuda.graph(gA, stream=sA):
    for L, c, o in zip(layers, CA, bufA):
        o.copy_(A.exchange(L, c, h))
with torch.cuda.graph(gB, stream=sB):
    for L, c, o in zip(layers, CB, bufB):
        o.copy_(B.exchange(L, c, h))
good = 0
for _ in range(5):
    with torch.cuda.stream(sA):
        A.step(T)
        gA.replay()
    with torch.cuda.stream(sB):
        B.step(T)
        gB.replay()
    torch.cuda.synchronize()
    good += all(torch.equal(a, b) for a, b in zip(bufA, bufB))
check(f"5 forwards from CUDA graphs: {good} of 5 with A == B; status A {A.status.tolist()} B {B.status.tolist()}",
      good == 5 and bad(A) == 0 and bad(B) == 0)
# vLLM calls execute_model for steps that schedule nothing, as many as its timing gives, so the two engines count
# different steps (L2 / L3 lost their pairing that way: the counter followed the steps); it follows the forwards now
for _ in range(3):
    A.step(0)
    A.step(T)
outs = forward()
torch.cuda.synchronize()
eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
check(f"engine steps that differ between the stations (A 6 more, 3 of them empty): the next forward pairs: A == B {eq}; "
      f"status A {A.status.tolist()} B {B.status.tolist()}", eq and bad(A) == 0 and bad(B) == 0)
# the old counting (per engine step, as before 12-10) with the same steps: two layers' receives must give up
A.count_steps = B.count_steps = True
for _ in range(3):
    A.step(0)
    A.step(T)
for who, ls, st, C in (("A", A, sA, CA), ("B", B, sB, CB)):
    with torch.cuda.stream(st):
        ls.step(T)
        for L, c in zip(layers[:2], C[:2]):
            ls.exchange(L, c, h)
torch.cuda.synchronize()
sa_, sb_ = A.status.tolist(), B.status.tolist()
check(f"the old counting (per engine step) with the same steps: receives that gave up A {sa_[0]}, B {sb_[0]} (must be "
      f"> 0); A's last expected step {(sa_[5] & 0xFFFFFFFF) >> 8}, found {(sa_[6] & 0xFFFFFFFF) >> 8}",
      sa_[0] > 0 and sb_[0] > 0)
A.count_steps = B.count_steps = False                     # back to counting forwards, past every sequence used so far
A.seq.fill_(1000)
B.seq.fill_(1000)
torch.cuda.synchronize()
A.status.zero_()
B.status.zero_()
h2 = h.clone()
h2[1, 7] += 1.0
forward(hA=h, hB=h2)
torch.cuda.synchronize()
check(f"desync: B's h changed -> mismatches counted A {int(A.status[1])}, B {int(B.status[1])} (4 chunks x 92 each)",
      int(A.status[1]) == 4 * 92 and int(B.status[1]) == 4 * 92)
A.status.zero_()
B.status.zero_()
# padding rows (past the step's real rows: a graph's padded batch) do not count: B's h differs in its last row only
h3 = h.clone()
h3[T - 1, 5] += 1.0
for who, ls, st, C, hh in (("A", A, sA, CA, h), ("B", B, sB, CB, h3)):
    with torch.cuda.stream(st):
        ls.step(T - 1)
        for L, c in zip(layers, C):
            ls.exchange(L, c, hh)
torch.cuda.synchronize()
check(f"padding rows: B's h differs in row {T - 1} only, the step has {T - 1} real rows -> mismatches A "
      f"{int(A.status[1])}, B {int(B.status[1])} (must be 0)", int(A.status[1]) == 0 and int(B.status[1]) == 0)
A.status.zero_()
B.status.zero_()
# the checksum started early on a side stream (cksum_early, as the engine's MoE layer does) and joined by the exchange
sta = {"A": (A, sA, CA), "B": (B, sB, CB)}
outs_e = {"A": [], "B": []}


def work_early(who):
    ls, st, C = sta[who]
    with torch.cuda.stream(st):
        ls.step(T)
        for L, c in zip(layers, C):
            ls.cksum_early(L, h)
            outs_e[who].append(ls.exchange(L, c, h))


A.status.zero_()
B.status.zero_()
both(work_early)
torch.cuda.synchronize()
eq = all(torch.equal(a, b) for a, b in zip(outs_e["A"], outs_e["B"]))
ref = all(torch.equal(a, (ca.float() + cb.float()).to(torch.bfloat16)) for a, ca, cb in zip(outs_e["A"], CA, CB))
check(f"checksums started early (cksum_early): A == B {eq}, == bf16(C_A + C_B) {ref}; status A {A.status.tolist()} "
      f"B {B.status.tolist()}", eq and ref and bad(A) == 0 and bad(B) == 0)
# the plan word (round 9's residency plan: owner-table checksum XOR the plan's hash, read by the kernels at run time):
# changed on both stations before the same forward, nothing is counted; changed on one alone, both count it
A.status.zero_()
B.status.zero_()
A.set_plan(0x1234)
B.set_plan(0x1234)
torch.cuda.synchronize()
outs = forward()
torch.cuda.synchronize()
eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
check(f"plan word changed on both stations: A == B {eq}, owner mismatches A {int(A.status[2])}, B {int(B.status[2])} "
      f"(must be 0)", eq and int(A.status[2]) == 0 and int(B.status[2]) == 0)
A.set_plan(0x5678)
torch.cuda.synchronize()
forward()
torch.cuda.synchronize()
check(f"plan word changed on A alone: owner mismatches A {int(A.status[2])}, B {int(B.status[2])} (must be > 0 on both)",
      int(A.status[2]) > 0 and int(B.status[2]) > 0)
A.set_plan(0)
B.set_plan(0)
torch.cuda.synchronize()
A.status.zero_()
B.status.zero_()
# several calls per layer (a decode split runs 9-40 rows as calls of a few rows), B starting about 10 ms after A (A
# runs ahead): each call has its own slots, so every call's sum arrives (with one slot per layer, A's next call landed
# in the slot B had not read yet and B took it for the earlier call: L4 / L5)
K = 3
CA3 = [(torch.randn((K * T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
CB3 = [(torch.randn((K * T, 3584), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in layers]
h3k = torch.randn((K * T, 7168), generator=g, device=dev).to(torch.bfloat16)


def forward_calls(hA, hB, real):
    outs = {"A": [], "B": []}
    sta = {"A": (A, sA, CA3, hA), "B": (B, sB, CB3, hB)}

    def work(who):
        ls, st, C, hh = sta[who]
        with torch.cuda.stream(st):
            if who == "B":
                torch.cuda._sleep(20_000_000)
            ls.step(real)
            for L, c in zip(layers, C):
                for k in range(K):
                    outs[who].append(ls.exchange(L, c[k * T:(k + 1) * T], hh[k * T:(k + 1) * T], row0=k * T, call=k))
    both(work)
    torch.cuda.synchronize()
    return outs


outs = forward_calls(h3k, h3k, K * T)
eq = all(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
ref = all(torch.equal(outs["A"][i * K + k], (CA3[i][k * T:(k + 1) * T].float() + CB3[i][k * T:(k + 1) * T].float())
                      .to(torch.bfloat16)) for i in range(len(layers)) for k in range(K))
check(f"{K} calls per layer, A running ahead: every call's sum A == B {eq}, == bf16(C_A + C_B) {ref}; status A "
      f"{A.status.tolist()} B {B.status.tolist()}", eq and ref and bad(A) == 0 and bad(B) == 0)
hp = h3k.clone()
hp[K * T - 1, 11] += 1.0                                 # the last call's last row: padding when the step has 2 fewer
forward_calls(h3k, hp, K * T - 2)
check(f"{K} calls per layer, a padding row of the last call differs: mismatches A {int(A.status[1])}, B "
      f"{int(B.status[1])} (must be 0)", int(A.status[1]) == 0 and int(B.status[1]) == 0)
import glob  # noqa: E402
import subprocess  # noqa: E402
time.sleep(6)                                            # (earlier dumps written by now: set them aside)
for f in glob.glob("/tmp/lsdump-test/*.bin"):
    os.replace(f, f + ".earlier")
hr = h3k.clone()
hr[(K - 1) * T, 11] += 1.0                               # the last call's first row: a real row
forward_calls(h3k, hr, K * T - 2)
nA, nB = int(A.status[1]), int(B.status[1])
time.sleep(6)                                            # (the monitors write the dumps every 5 s)
fa, fb = sorted(glob.glob("/tmp/lsdump-test/ls-dump-A-*.bin")), sorted(glob.glob("/tmp/lsdump-test/ls-dump-B-*.bin"))
cmp_out = ""
if fa and fb:
    r = subprocess.run([sys.executable, "-I", "/duo-src/lsdump.py", fa[0], fb[0]], capture_output=True, text=True)
    cmp_out = (r.stdout.strip().splitlines() or [""])[-1]
check(f"{K} calls per layer, a real row of the last call differs: mismatches A {nA}, B {nB} (must be > 0); dumps "
      f"{len(fa)} / {len(fb)}; lsdump: {cmp_out}", nA > 0 and nB > 0 and fa and fb and "a real row differs" in cmp_out)
A.status.zero_()
B.status.zero_()
# the staged up-projection on both stations: shared + up(rms_norm(bf16(C_A + C_B))) from each landing slot
Wup = w8i.I8W((torch.randn((7168, 3584), generator=g, device=dev) * 3584 ** -0.5).to(torch.bfloat16))
gn = (1 + 0.1 * torch.randn((3584,), generator=g, device=dev)).to(torch.bfloat16)
shared = (torch.randn((T, 7168), generator=g, device=dev) * 0.3).to(torch.bfloat16)
ya, yb = [], []
for who, ls, st, C, out in (("A", A, sA, CA, ya), ("B", B, sB, CB, yb)):
    with torch.cuda.stream(st):
        ls.step(T)
        for L, c in zip(layers[:8], C[:8]):
            out.append(ls.exchange_up(L, c, h, shared, gn, Wup, 1e-5))
torch.cuda.synchronize()
ok_up, ab, ar, md = True, 0, 0, 0.0
for L, a_, b_, ca, cb in zip(layers[:8], ya, yb, CA[:8], CB[:8]):
    s_ = (ca.float() + cb.float()).to(torch.bfloat16)
    x_ = torch.empty_like(s_)
    ops.rms_norm(x_, s_, gn, 1e-5)
    ref = shared.clone()
    assert Wup.addto(x_, ref)
    ab += torch.equal(a_, b_)
    ar += torch.equal(a_, ref)
    md = max(md, ((a_.float() - ref.float()).abs().max() / ref.float().abs().max()).item())
    ok_up &= torch.equal(a_, b_) and torch.equal(a_, ref)
check(f"staged up-projection, 8 layers: A == B in {ab} (must be all), A == the served chain in {ar} (up to the order "
      f"of the norm's sum: max rel. diff {md:.1e}); status A {A.status.tolist()} B {B.status.tolist()}",
      ab == 8 and md < 1e-2 and bad(A) == 0 and bad(B) == 0)
ts = []
for _ in range(50):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.stream(sA):
        A.step(T)
        gA.replay()
    with torch.cuda.stream(sB):
        B.step(T)
        gB.replay()
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1e6 / 92)
ts.sort()
print(f"      92 exchanges in a row from graphs, both ways: {ts[len(ts) // 2]:.2f} us per layer (p50), "
      f"{ts[int(len(ts) * 0.9)]:.2f} (p90)", flush=True)
check(A.line() + " | " + B.line(), bad(A) == 0 and bad(B) == 0)
print("LS: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
