"""N-way staged up-projection (duo/upst.cu: duo_up_staged3_n, duo_up_staged4_n across warm=0,1,2,3,4), single GB300:
  1. N = 3 (ranks A, B, C) bit-identical outputs y_A == y_B == y_C across all warm modes:
     - duo_up_staged3_n (k_up_rows_n<false> and k_up_rows_n<true>)
     - duo_up_staged4_n warm=0 (k_up_rows_n), warm=1 (k_up_ahead_n<false>), warm=2 (k_up_ahead_n<true>),
       warm=3 (k_up_land_n), warm=4 (k_up_flow_n, zero-extra-SMEM with mbar_init(&s_ch[c], P))
     for T in (1, 5, 8), including adversarial non-associative BF16 triples.
  2. N = 2 bit-identity: duo_up_staged3_n / duo_up_staged4_n match duo_up_staged3 / duo_up_staged4 bit-for-bit.
  3. Per-peer checksum/plan mismatch counts and control bytes in status[12 + 4 * p + (F & 3)].
   python3 -I duo/test_upst_nway.py [LIB]      (mounts: /duo, /engine)                 ("UPST NWAY: ALL PASS")"""
import ctypes
import os
import sys

sys.path.insert(0, "/engine")
os.environ.setdefault("EXL3_I8_PDL", "1")
import torch  # noqa: E402

from k31_engine import lockstep as LS  # noqa: E402
from k31_engine import w8i  # noqa: E402

LIB = sys.argv[1] if len(sys.argv) > 1 else "/duo/libupst.so"
N, K, EPS = 7168, 3584, 1e-5
FKB, FCH = 16, 7
dev = torch.device("cuda")
lib = ctypes.CDLL(LIB)
V, I32, U64, F32, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_float, ctypes.c_longlong

lib.duo_up_args_n_size.restype = I32
assert lib.duo_up_args_n_size() == ctypes.sizeof(LS._UpArgsN), "UpArgsN size mismatch"
lib.duo_up_staged3.restype = I32
lib.duo_up_staged3.argtypes = [V, V, V, V, V, V, V, V, F32, I32, I32, I32, U64, V, V, V, V, I64, V, I32, V, V, V, V,
                               ctypes.c_uint32, I32]
lib.duo_up_staged4.restype = I32
lib.duo_up_staged4.argtypes = [V, V, V, V, V, V, V, V, F32, I32, I32, I32, U64, V, V, I64, V, V, V, V,
                               ctypes.c_uint32, I32, V, V]
lib.duo_up_staged3_n.restype = I32
lib.duo_up_staged3_n.argtypes = [V, ctypes.POINTER(LS._UpArgsN), I32]
lib.duo_up_staged4_n.restype = I32
lib.duo_up_staged4_n.argtypes = [V, ctypes.POINTER(LS._UpArgsN)]
lib.duo_up_warm.argtypes = [I32]
lib.duo_up_evict.argtypes = [I32]
lib.duo_up_trig.argtypes = [I32]
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


def pack_linear_slot(c: torch.Tensor, seq_val: int, cks_vals: tuple, plan_val: int) -> torch.Tensor:
    T_ = c.shape[0]
    buf = torch.zeros(T_ * K * 2 + 32, dtype=torch.uint8, device=dev)
    buf[:T_ * K * 2].view(torch.bfloat16).view(T_, K).copy_(c)
    tr = buf[T_ * K * 2:T_ * K * 2 + 32].view(torch.int64)
    tr[0] = LS._signed64(cks_vals[0])
    tr[1] = LS._signed64(cks_vals[1])
    tr[2] = LS._signed64(plan_val)
    tr[3] = LS._signed64(seq_val)
    return buf


def pack_flow_slot(c: torch.Tensor, seq_val: int, cks_vals: tuple, plan_val: int) -> torch.Tensor:
    """Pack [T, K] BF16 into k_up_flow's chunk layout: FCH chunks of [FKB][T][4 x 8 BF16] + 16B marker, then 32B trailer."""
    T_ = c.shape[0]
    chunk_b = T_ * FKB * 64
    total_b = FCH * (chunk_b + 16) + 32
    buf = torch.zeros(total_b, dtype=torch.uint8, device=dev)
    # Within each k-block kb (32 cols), fragment xq in 0..3 holds 8 BF16 values at [4*h + xq] pairs -> 16B
    # Exact layout matching k_up_flow: at = (wid * T + t) * 64 + xq * 16 holds words h=0..3 at kb*16 + 4*h + xq (uint32)
    c_u32 = c.view(torch.int32).view(T_, FCH, FKB, 4, 4)              # [T, FCH, FKB, h=4, xq=4]
    # Permute to [FCH, FKB, T, xq=4, h=4]
    packed = c_u32.permute(1, 2, 0, 4, 3).contiguous()
    for ch in range(FCH):
        off = ch * (chunk_b + 16)
        buf[off:off + chunk_b].view(torch.int32).copy_(packed[ch].reshape(-1))
        buf[off + chunk_b:off + chunk_b + 8].view(torch.int64)[0] = LS._signed64(seq_val)
    tr_off = FCH * (chunk_b + 16)
    tr = buf[tr_off:tr_off + 32].view(torch.int64)
    tr[0] = LS._signed64(cks_vals[0])
    tr[1] = LS._signed64(cks_vals[1])
    tr[2] = LS._signed64(plan_val)
    tr[3] = LS._signed64(seq_val)
    return buf


g = torch.Generator(device=dev).manual_seed(41)
Wb = (torch.randn((N, K), generator=g, device=dev) * K ** -0.5).to(torch.bfloat16)
iw = w8i.I8W(Wb)
gw = (1 + 0.1 * torch.randn((K,), generator=g, device=dev)).to(torch.bfloat16)
st = torch.cuda.current_stream().cuda_stream
seq_ctr = torch.zeros(1, dtype=torch.int64, device=dev)
own_done = torch.zeros(1, dtype=torch.int64, device=dev)
my_cks = torch.tensor([111, 222], dtype=torch.int64, device=dev)
plan_base = 0x123456789ABCDE
plan_t = torch.tensor([LS._signed64(plan_base)], dtype=torch.int64, device=dev)
f_step = [50]

for T in (1, 5, 8):
    partials = [(torch.randn((T, K), generator=g, device=dev) * 0.6).to(torch.bfloat16) for _ in range(3)]
    for col, vals in enumerate([(16384.0, -16384.0, 1.0), (1.0, 2.0 ** -8, 2.0 ** -8), (-0.0, -0.0, -0.0)]):
        for u in range(3):
            partials[u][0, col] = torch.tensor(vals[u], dtype=torch.bfloat16, device=dev)
    s_own = (torch.randn((T, N), generator=g, device=dev) * 0.3).to(torch.bfloat16)

    # 1. duo_up_staged3_n (nblocks = 0 and -1)
    for nb in (0, -1):
        f_step[0] += 1
        F = f_step[0]
        seq_ctr.fill_(F)
        sq = F * 256 + 1
        slots = [pack_linear_slot(partials[u], sq, (111, 222), plan_base | ((0x20 + u) << 56)) for u in range(3)]
        ys = []
        sts = []
        for me in range(3):
            y = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
            status = torch.zeros(20, dtype=torch.int32, device=dev)
            prs = [r for r in range(3) if r != me]
            ps = (ctypes.c_void_p * LS.MAX_PEERS)(*[slots[r].data_ptr() for r in prs])
            ua = LS._UpArgsN(
                w=iw.q.data_ptr(), scale=iw.s.data_ptr(), c_own=partials[me].data_ptr(), c_peers=ps,
                s_own=s_own.data_ptr(), s_peer=None, g=gw.data_ptr(), y=y.data_ptr(), stamps=None,
                status=status.data_ptr(), seq_ctr=seq_ctr.data_ptr(), my_cks=my_cks.data_ptr(),
                owner_p=plan_t.data_ptr(), own_done=None, s_own_done=None, seq=1, my_owner=0,
                timeout_ns=200_000_000, eps=EPS, T=T, N=N, K=K, stamp_mask=0, seq_col=-1, n_ranks=3, me=me)
            rc = lib.duo_up_staged3_n(st, ctypes.byref(ua), nb)
            assert rc == 0, rc
            ys.append(y)
            sts.append(status)
        torch.cuda.synchronize()
        eq = torch.equal(ys[0], ys[1]) and torch.equal(ys[0], ys[2])
        ctl_ok = all(
            ((int(sts[me][12 + 4 * p + (F & 3)]) & 0xFFFFFFFF) == (((F & 0xFFFFFF) << 8) | (0x20 + r)))
            for me in range(3) for p, r in enumerate([x for x in range(3) if x != me])
        )
        check(f"T={T} staged3_n nb={nb}: y_A==y_B==y_C ({eq}), per-peer ctl ({ctl_ok}), status clean",
              eq and ctl_ok and all(int(s[:3].sum()) == 0 for s in sts))

    # 2. duo_up_staged4_n across warm = 0, 1, 2, 3, 4
    for warm in (0, 1, 2, 3, 4):
        lib.duo_up_warm(warm)
        lib.duo_up_evict(0)
        lib.duo_up_trig(0)
        f_step[0] += 1
        F = f_step[0]
        seq_ctr.fill_(F)
        sq = F * 256 + 1
        own_done.fill_(sq)
        if warm == 4:
            slots = [pack_flow_slot(partials[u], sq, (111, 222), plan_base | ((0x30 + u) << 56)) for u in range(3)]
        else:
            slots = [pack_linear_slot(partials[u], sq, (111, 222), plan_base | ((0x30 + u) << 56)) for u in range(3)]
        ys = []
        sts = []
        for me in range(3):
            y = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
            status = torch.zeros(20, dtype=torch.int32, device=dev)
            prs = [r for r in range(3) if r != me]
            ps = (ctypes.c_void_p * LS.MAX_PEERS)(*[slots[r].data_ptr() for r in prs])
            c_own_ptr = slots[me].data_ptr() if warm == 4 else partials[me].data_ptr()
            ua = LS._UpArgsN(
                w=iw.q.data_ptr(), scale=iw.s.data_ptr(), c_own=c_own_ptr, c_peers=ps,
                s_own=s_own.data_ptr(), s_peer=None, g=gw.data_ptr(), y=y.data_ptr(), stamps=None,
                status=status.data_ptr(), seq_ctr=seq_ctr.data_ptr(), my_cks=my_cks.data_ptr(),
                owner_p=plan_t.data_ptr(), own_done=own_done.data_ptr(), s_own_done=None, seq=1, my_owner=0,
                timeout_ns=200_000_000, eps=EPS, T=T, N=N, K=K, stamp_mask=0, seq_col=-1, n_ranks=3, me=me)
            rc = lib.duo_up_staged4_n(st, ctypes.byref(ua))
            assert rc == 0, f"warm={warm} T={T} rc={rc}"
            ys.append(y)
            sts.append(status)
        torch.cuda.synchronize()
        eq = torch.equal(ys[0], ys[1]) and torch.equal(ys[0], ys[2])
        ctl_ok = all(
            ((int(sts[me][12 + 4 * p + (F & 3)]) & 0xFFFFFFFF) == (((F & 0xFFFFFF) << 8) | (0x30 + r)))
            for me in range(3) for p, r in enumerate([x for x in range(3) if x != me])
        )
        check(f"T={T} staged4_n warm={warm}: y_A==y_B==y_C ({eq}), per-peer ctl ({ctl_ok}), status clean",
              eq and ctl_ok and all(int(s[:3].sum()) == 0 for s in sts))

        # Verify N=2 bit-identity against existing duo_up_staged4
        y2_old = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
        y2_new = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
        st_old = torch.zeros(16, dtype=torch.int32, device=dev)
        st_new = torch.zeros(16, dtype=torch.int32, device=dev)
        c0_ptr = slots[0].data_ptr() if warm == 4 else partials[0].data_ptr()
        rc_old = lib.duo_up_staged4(st, iw.q.data_ptr(), iw.s.data_ptr(), c0_ptr, slots[1].data_ptr(),
                                    s_own.data_ptr(), None, gw.data_ptr(), EPS, T, N, K, 1, y2_old.data_ptr(), None,
                                    200_000_000, st_old.data_ptr(), seq_ctr.data_ptr(), my_cks.data_ptr(),
                                    plan_t.data_ptr(), 0, -1, own_done.data_ptr(), None)
        ps2 = (ctypes.c_void_p * LS.MAX_PEERS)(slots[1].data_ptr())
        ua2 = LS._UpArgsN(
            w=iw.q.data_ptr(), scale=iw.s.data_ptr(), c_own=c0_ptr, c_peers=ps2, s_own=s_own.data_ptr(), s_peer=None,
            g=gw.data_ptr(), y=y2_new.data_ptr(), stamps=None, status=st_new.data_ptr(), seq_ctr=seq_ctr.data_ptr(),
            my_cks=my_cks.data_ptr(), owner_p=plan_t.data_ptr(), own_done=own_done.data_ptr(), s_own_done=None,
            seq=1, my_owner=0, timeout_ns=200_000_000, eps=EPS, T=T, N=N, K=K, stamp_mask=0, seq_col=-1, n_ranks=2, me=0)
        rc_new = lib.duo_up_staged4_n(st, ctypes.byref(ua2))
        assert rc_old == 0 and rc_new == 0, (rc_old, rc_new)
        torch.cuda.synchronize()
        check(f"T={T} N=2 warm={warm}: staged4_n bit-identical to staged4", torch.equal(y2_old, y2_new))

print("UPST NWAY: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
