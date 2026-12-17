"""N-way many-rows fused up-projection (duo/upmany.cu: upmany_launch_n, k_up_many_n<2> and <3>), single GB300:
  1. N = 3 (ranks A, B, C) bit-identical outputs y_A == y_B == y_C for T in (10, 16, 20, 24), including adversarial
     non-associative BF16 triples ((16384, -16384, 1), (1, 2^-8, 2^-8), signed zeros).
  2. N = 2 bit-identity: upmany.run_n matches existing upmany.run bit-for-bit.
  3. Per-peer control bytes in status[12 + 4 * p + (F & 3)] and cks/plan mismatch counters.
   python3 -I duo/test_upmany_nway.py      (mounts: /duo, /engine)                     ("UPMANY NWAY: ALL PASS")"""
import os
import sys

sys.path.insert(0, "/engine")
os.environ["K31_LS_MANY_UP"] = "1"
import torch  # noqa: E402

from k31_engine import lockstep as LS  # noqa: E402
from k31_engine import upmany, w8i  # noqa: E402

N, K, EPS = 7168, 3584, 1e-6
dev = torch.device("cuda")
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


def pack_slot(c: torch.Tensor, seq_val: int, cks_vals: tuple, plan_val: int) -> torch.Tensor:
    T_ = c.shape[0]
    buf = torch.zeros(T_ * K * 2 + 32, dtype=torch.uint8, device=dev)
    buf[:T_ * K * 2].view(torch.bfloat16).view(T_, K).copy_(c)
    tr = buf[T_ * K * 2:T_ * K * 2 + 32].view(torch.int64)
    tr[0] = LS._signed64(cks_vals[0])
    tr[1] = LS._signed64(cks_vals[1])
    tr[2] = LS._signed64(plan_val)
    tr[3] = LS._signed64(seq_val)
    return buf


g = torch.Generator(device=dev).manual_seed(73)
iw = w8i.I8W((torch.randn((N, K), generator=g, device=dev) * K ** -0.5).to(torch.bfloat16))
gw = (1 + 0.1 * torch.randn((K,), generator=g, device=dev)).to(torch.bfloat16)
seq_ctr = torch.zeros(1, dtype=torch.int64, device=dev)
cks = torch.tensor([333, 444], dtype=torch.int64, device=dev)
plan_base = 0xABCDEF01234567
plan_t = torch.tensor([LS._signed64(plan_base)], dtype=torch.int64, device=dev)
f_step = [100]

for T in (10, 16, 20, 24):
    partials = [(torch.randn((T, K), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(3)]
    for col, vals in enumerate([(16384.0, -16384.0, 1.0), (1.0, 2.0 ** -8, 2.0 ** -8), (-0.0, -0.0, -0.0)]):
        for u in range(3):
            partials[u][0, col] = torch.tensor(vals[u], dtype=torch.bfloat16, device=dev)
    sh0 = (torch.randn((T, N), generator=g, device=dev) * 0.2).to(torch.bfloat16)

    f_step[0] += 1
    F = f_step[0]
    seq_ctr.fill_(F)
    tag = 129                                                         # 128 + 1: first MoE layer big slot -> writes ctl
    sq = F * 256 + tag
    slots = [pack_slot(partials[u], sq, (333, 444), plan_base | ((0x40 + u) << 56)) for u in range(3)]
    ys = []
    sts = []
    for me in range(3):
        sh = sh0.clone()
        status = torch.zeros(20, dtype=torch.int32, device=dev)
        prs = [r for r in range(3) if r != me]
        upmany.run_n(partials[me], [slots[r].data_ptr() for r in prs], gw, sh, iw, EPS, cks, plan_t, seq_ctr,
                     tag, status.data_ptr(), 200_000_000, n_ranks=3, me=me)
        ys.append(sh)
        sts.append(status)
    torch.cuda.synchronize()
    eq = torch.equal(ys[0], ys[1]) and torch.equal(ys[0], ys[2])
    ctl_ok = all(
        ((int(sts[me][12 + 4 * p + (F & 3)]) & 0xFFFFFFFF) == (((F & 0xFFFFFF) << 8) | (0x40 + r)))
        for me in range(3) for p, r in enumerate([x for x in range(3) if x != me])
    )
    check(f"T={T:2d} N=3 upmany_launch_n: y_A==y_B==y_C ({eq}), per-peer ctl ({ctl_ok}), status clean",
          eq and ctl_ok and all(int(s[:3].sum()) == 0 for s in sts))

    # N=2 bit-identity against existing upmany.run
    sh_old, sh_new = sh0.clone(), sh0.clone()
    st_old = torch.zeros(16, dtype=torch.int32, device=dev)
    st_new = torch.zeros(16, dtype=torch.int32, device=dev)
    upmany.run(partials[0], slots[1].data_ptr(), gw, sh_old, iw, EPS, cks, plan_t, seq_ctr, tag,
               st_old.data_ptr(), 200_000_000)
    upmany.run_n(partials[0], [slots[1].data_ptr()], gw, sh_new, iw, EPS, cks, plan_t, seq_ctr, tag,
                 st_new.data_ptr(), 200_000_000, n_ranks=2, me=0)
    torch.cuda.synchronize()
    check(f"T={T:2d} N=2 upmany.run_n bit-identical to upmany.run", torch.equal(sh_old, sh_new))

# Desync detection on peer 1
f_step[0] += 1
F = f_step[0]
seq_ctr.fill_(F)
sq = F * 256 + 129
T = 10
partials = [(torch.randn((T, K), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(3)]
sh0 = (torch.randn((T, N), generator=g, device=dev) * 0.2).to(torch.bfloat16)
slot_ok = pack_slot(partials[1], sq, (333, 444), plan_base)
slot_bad = pack_slot(partials[2], sq, (999, 444), plan_base ^ 1)
status = torch.zeros(20, dtype=torch.int32, device=dev)
upmany.run_n(partials[0], [slot_ok.data_ptr(), slot_bad.data_ptr()], gw, sh0.clone(), iw, EPS, cks, plan_t,
             seq_ctr, 129, status.data_ptr(), 200_000_000, n_ranks=3, me=0)
torch.cuda.synchronize()
check("N=3 upmany_launch_n counts cks and plan mismatches on peer 1",
      int(status[1]) == 1 and int(status[2]) == 1 and int(status[0]) == 0, f"status={status[:4].tolist()}")

print("UPMANY NWAY: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
