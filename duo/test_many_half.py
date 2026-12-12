"""K31_LS_MANY_HALF through the NIC, both stations in one process (as test_joint_lean.py): each station computes its shared
expert of a decode batch of 9 - 24 rows (LockStep.shared_half_many: shhalf.HalfMany, the int8 down's last block sending
the rows, K31_SHARED_I8_RING) and adds the peer's (recv_shared_many):
  bits      92 layers at 9, 16, 17 and 24 rows: A == B, = bf16(S_0 + S_1) of both halves computed here, bit for bit
  graphs    92 layers captured on each station, 5 replays at 16 and 24 rows: A == B == eager
  status    no timeouts, plan mismatches or rings that gave up
   python3 -I test_many_half.py [ADDR]      (mounts as ut.sh's: /duo, /duo-src, /engine)    ("MANY HALF: ALL PASS")"""
import os
import sys
import threading
import time
import types

for _k in ("K31_LS_JOINT_LEAN", "K31_LS_LEAN", "K31_LS_UPST", "K31_LS_SHARED_HALF", "K31_LS_MANY_HALF", "K31_SHARED_I8",
           "K31_SHARED_I8_RING"):
    os.environ[_k] = "1"
sys.path.insert(0, "/engine")
sys.path.insert(0, "/duo-src")
import torch  # noqa: E402

from k31_engine import lockstep, shhalf, w8i  # noqa: E402

ADDR = sys.argv[1] if len(sys.argv) > 1 else __import__("rdmaaddr").here_addr()   # (this station's cable address)
PORT = int(os.environ.get("PORT", "18897"))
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
A = lockstep.LockStep(layers, dev, role="A", peer=f"{ADDR}:{PORT}", split=0.5, wire=0, nch=4, core=12)
th.join()
if "err" in box:
    raise box["err"]
B = box["B"]
bad = lambda X: int(X.status[:4].sum())  # noqa: E731
torch.cuda._sleep(1)
torch.cuda.synchronize()
A.start_serving()
B.start_serving()
g = torch.Generator(device=dev).manual_seed(17)
HD, I = 7168, 6144
BETA, LBETA = 4.0, 25.0


def shared_mlp():
    """One layer's shared MLP stand-in in int8 rows, as fp6.py's w8i format leaves it."""
    w = (torch.randn((2 * I, HD), generator=g, device=dev) * HD ** -0.5).to(torch.bfloat16)
    d = (torch.randn((HD, I), generator=g, device=dev) * I ** -0.5).to(torch.bfloat16)
    return types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(w), 2 * I)),
                                 down_proj=types.SimpleNamespace(_k31_i8=(w8i.I8W(d), HD)),
                                 act_fn=types.SimpleNamespace(beta=BETA, linear_beta=LBETA))


MLPS = [shared_mlp() for _ in range(3)]                       # (cycled over the layers)
HS = [(torch.randn((24, HD), generator=g, device=dev) * (1 + 0.3 * torch.randn((24, 1), generator=g, device=dev))).to(torch.bfloat16)
      for _ in range(4)]
sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
ST = {"A": (A, sA), "B": (B, sB)}
check("the lockstep takes 9 - 24 rows by halves", all(X.many_half(T) for X in (A, B) for T in (9, 16, 24)) and
      not A.many_half(8) and not A.many_half(25))


def both(work):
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


def layer(ls, L, T):
    """One layer's shared experts by halves: this station's, sent; then the sum with the peer's."""
    hh = HS[L % len(HS)][:T]
    if L == layers[0]:
        ls.begin_many(L, T)
    s = ls.shared_half_many(MLPS[L % len(MLPS)], L, hh)
    return ls.recv_shared_many(L, s)


def forward(T):
    outs = {"A": [], "B": []}

    def work(who):
        ls, st = ST[who]
        with torch.cuda.stream(st):
            ls.step(T)
            for L in layers:
                outs[who].append(layer(ls, L, T))
    both(work)
    torch.cuda.synchronize()
    return outs


halves = {}
ROWS = [int(v) for v in os.environ.get("ROWS", "9,16,17,24").split(",")]
for T in ROWS:
    outs = forward(T)
    eq = sum(torch.equal(a, b) for a, b in zip(outs["A"], outs["B"]))
    want = 0
    for L, y in zip(layers, outs["A"]):
        m = MLPS[L % len(MLPS)]
        if id(m) not in halves:
            halves[id(m)] = (shhalf.HalfMany(m, 0), shhalf.HalfMany(m, 1))
        hh = HS[L % len(HS)][:T]
        s = (halves[id(m)][0](hh).float() + halves[id(m)][1](hh).float()).to(torch.bfloat16)
        want += torch.equal(y, s)
    check(f"{T} rows, 92 layers: A == B in {eq}, = bf16(S_0 + S_1) in {want} of 92; status A {A.status[:4].tolist()} "
          f"B {B.status[:4].tolist()}", eq == 92 and want == 92 and bad(A) == 0 and bad(B) == 0)

for T in [t for t in ROWS if t > 8][-2:]:
    ref = forward(T)
    grs, bufs = {}, {}
    for who in "AB":
        ls, st = ST[who]
        grs[who] = torch.cuda.CUDAGraph()
        bufs[who] = [torch.zeros((T, HD), dtype=torch.bfloat16, device=dev) for _ in layers]
        with torch.cuda.graph(grs[who], stream=st):
            for L, o in zip(layers, bufs[who]):
                o.copy_(layer(ls, L, T))
    good = 0
    for _ in range(5):
        for who in "AB":
            ls, st = ST[who]
            with torch.cuda.stream(st):
                ls.step(T)
                grs[who].replay()
        torch.cuda.synchronize()
        good += all(torch.equal(a, b) for a, b in zip(bufs["A"], bufs["B"])) and \
            all(torch.equal(a, b) for a, b in zip(bufs["A"], ref["A"]))
    check(f"{T} rows, 5 forwards of 92 layers from CUDA graphs: {good} of 5 with A == B == eager; status A "
          f"{A.status.tolist()} B {B.status.tolist()}", good == 5 and bad(A) == 0 and bad(B) == 0)
check(A.line() + " | " + B.line(), bad(A) == 0 and bad(B) == 0)
print("MANY HALF: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
