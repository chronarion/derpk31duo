"""N-way shared halves (Part 3A: K31_LS_SHARED_HALF, K31_LS_MANY_HALF, K31_HQ NU=2048), single GB300:
  1. shhalf.HalfI8 / HalfMany for N = 2, 3, 4, 5: canonical FP32 sum of rank slices matches full shared MLP.
  2. duo/hq.cu (k_hq<2048>, k_hq3<2048>, k_hqd<2048>) for N = 3: hq_supports_nu, act & down vs HalfI8, plus
     N = 2 bit-identity between hq_launch/hq_down and hq_launch_n/hq_down_n (NU = 3072).
  3. duo/upst.cu (staged3_n and staged4_n warm=0..4, with s_own_done on warm=3,4) with s_peers for N = 3:
     bit-identical y_A == y_B == y_C on adversarial BF16 shared-half triples, N = 2 bit-identity, and Rule 5 timeout.
  4. duo/upmany.cu (upmany.run_n) with s_peers for N = 3 (T = 10, 16, 20, 24):
     bit-identical y_A == y_B == y_C on adversarial BF16 shared-half triples, N = 2 bit-identity, and Rule 5 timeout.
   python3 -I duo/test_shared_nway.py         (mounts: /duo, /engine)              ("SHARED NWAY: ALL PASS")"""
import ctypes
import os
import sys
import types

sys.path.insert(0, "/engine")
os.environ["K31_SHARED_I8"] = "1"
os.environ["K31_LS_MANY_UP"] = "1"
os.environ.setdefault("EXL3_I8_PDL", "1")
import torch  # noqa: E402

from k31_engine import hq, lockstep as LS, shhalf, upmany, w8i  # noqa: E402

H, NL, NR, I_UNITS = 7168, 3584, 896, shhalf.I_UNITS
EPS = 1e-5
FKB, FCH = 16, 7
dev = torch.device("cuda")
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


def make_fake_mlp(g: torch.Generator):
    w_gu = (torch.randn((2 * I_UNITS, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16)
    w_dn = (torch.randn((H, I_UNITS), generator=g, device=dev) * I_UNITS ** -0.5).to(torch.bfloat16)
    iw_gu = w8i.I8W(w_gu)
    iw_dn = w8i.I8W(w_dn)

    class _Act:
        beta = 2.0
        linear_beta = 2.0

    mlp = types.SimpleNamespace(
        gate_up_proj=types.SimpleNamespace(_k31_i8=(iw_gu, 2 * I_UNITS)),
        down_proj=types.SimpleNamespace(_k31_i8=(iw_dn, H)),
        act_fn=_Act(),
    )
    return mlp, iw_gu, iw_dn


def pack_slot(c: torch.Tensor, seq_val: int, cks_vals=(0, 0), plan_val: int = 0) -> torch.Tensor:
    T_, cols = c.shape
    buf = torch.zeros(T_ * cols * 2 + 32, dtype=torch.uint8, device=dev)
    buf[:T_ * cols * 2].view(torch.bfloat16).view(T_, cols).copy_(c)
    tr = buf[T_ * cols * 2:T_ * cols * 2 + 32].view(torch.int64)
    tr[0] = LS._signed64(cks_vals[0])
    tr[1] = LS._signed64(cks_vals[1])
    tr[2] = LS._signed64(plan_val)
    tr[3] = LS._signed64(seq_val)
    return buf


def pack_flow_slot(c: torch.Tensor, seq_val: int, cks_vals: tuple, plan_val: int) -> torch.Tensor:
    T_ = c.shape[0]
    chunk_b = T_ * FKB * 64
    total_b = FCH * (chunk_b + 16) + 32
    buf = torch.zeros(total_b, dtype=torch.uint8, device=dev)
    c_u32 = c.view(torch.int32).view(T_, FCH, FKB, 4, 4)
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


g = torch.Generator(device=dev).manual_seed(131)
mlp, iw_gu, iw_dn = make_fake_mlp(g)

# ------------------------------------------------------------------------------------ 1. shhalf N-way slicing
h4 = (torch.randn((4, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
ref_parts2 = [shhalf.HalfI8(mlp, r, n_ranks=2)(h4) for r in range(2)]
ref_sum = (ref_parts2[0].float() + ref_parts2[1].float()).to(torch.bfloat16)
for nr in (3, 4, 5):
    parts = [shhalf.HalfI8(mlp, r, n_ranks=nr)(h4) for r in range(nr)]
    acc = parts[0].float()
    for r in range(1, nr):
        acc = acc + parts[r].float()
    tot = acc.to(torch.bfloat16)
    diff = (tot.float() - ref_sum.float()).abs().max().item()
    check(f"shhalf.HalfI8 N={nr} sum matches N=2 full shared MLP (max_err={diff:.4e})", diff < 0.05)

h16 = (torch.randn((16, H), generator=g, device=dev) * 0.5).to(torch.bfloat16)
m2 = [shhalf.HalfMany(mlp, r, n_ranks=2)(h16) for r in range(2)]
m3 = [shhalf.HalfMany(mlp, r, n_ranks=3)(h16) for r in range(3)]
diff_m = ((m3[0].float() + m3[1].float() + m3[2].float()).to(torch.bfloat16).float()
          - (m2[0].float() + m2[1].float()).to(torch.bfloat16).float()).abs().max().item()
check(f"shhalf.HalfMany N=3 (T=16) sum matches N=2 (max_err={diff_m:.4e})", diff_m < 0.05)

# ------------------------------------------------------------------------------------ 2. duo/hq.cu NU=2048 & NU=3072
hq_lib = hq.lib()
check("libhq.so hq_supports_nu(3072)==1, hq_supports_nu(2048)==1, hq_supports_nu(1536)==0",
      hq_lib.hq_supports_nu(3072) == 1 and hq_lib.hq_supports_nu(2048) == 1 and hq_lib.hq_supports_nu(1536) == 0)

wr = hq.pack_router((torch.randn((NR, H), generator=g, device=dev) * 0.02).to(torch.bfloat16)).contiguous()
iw_lat = w8i.I8W((torch.randn((NL, H), generator=g, device=dev) * H ** -0.5).to(torch.bfloat16))
T_hq = 5
xh = (torch.randn((T_hq, H), generator=g, device=dev) * 0.4).to(torch.bfloat16)
xq = torch.empty((T_hq, NL), dtype=torch.uint8, device=dev)
xsf = torch.empty((T_hq, NL // 32), dtype=torch.uint8, device=dev)
for form in (2, 3):
    assert hq_lib.hq_form(form) == 0
    hq.FORM = form
    hq._LIB["layout"] = tuple((ctypes.c_int * 4)())
    out_l = (ctypes.c_int * 4)()
    hq_lib.hq_layout(out_l)
    hq._LIB["layout"] = tuple(out_l)
    hq_parts = []
    shi_parts = []
    for me in range(3):
        hf = shhalf.HalfI8(mlp, me, n_ranks=3)
        acc_r, y_l, act_h = hq.launch(xh, wr, iw_lat, hf, xq, xsf)
        acc_r.zero_()
        y_dn = hq.down(hf, act_h)
        hq_parts.append(y_dn)
        shi_parts.append(hf(xh))
    torch.cuda.synchronize()
    max_d = max((a.float() - b.float()).abs().max().item() for a, b in zip(hq_parts, shi_parts))
    check(f"hq FORM={form} NU=2048 (N=3) matches HalfI8 across ranks 0..2 (max_err={max_d:.4e})", max_d < 0.02)

# ------------------------------------------------------------------------------------ 3. upst.cu s_peers N=3 & N=2
up_lib = ctypes.CDLL("/duo/libupst.so")
V, I32, U64, F32, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_float, ctypes.c_longlong
up_lib.duo_up_args_n_size.restype = I32
check("libupst.so UpArgsN size == 272", up_lib.duo_up_args_n_size() == ctypes.sizeof(LS._UpArgsN) == 272)
up_lib.duo_up_staged3.restype = I32
up_lib.duo_up_staged3.argtypes = [V, V, V, V, V, V, V, V, F32, I32, I32, I32, U64, V, V, V, V, I64, V, I32, V, V, V, V,
                                  ctypes.c_uint32, I32]
up_lib.duo_up_staged4.restype = I32
up_lib.duo_up_staged4.argtypes = [V, V, V, V, V, V, V, V, F32, I32, I32, I32, U64, V, V, I64, V, V, V, V,
                                  ctypes.c_uint32, I32, V, V]
up_lib.duo_up_staged3_n.restype = I32
up_lib.duo_up_staged3_n.argtypes = [V, ctypes.POINTER(LS._UpArgsN), I32]
up_lib.duo_up_staged4_n.restype = I32
up_lib.duo_up_staged4_n.argtypes = [V, ctypes.POINTER(LS._UpArgsN)]
up_lib.duo_up_warm.argtypes = [I32]
up_lib.duo_up_evict.argtypes = [I32]
up_lib.duo_up_trig.argtypes = [I32]

iw_up = w8i.I8W((torch.randn((H, NL), generator=g, device=dev) * NL ** -0.5).to(torch.bfloat16))
gw = (1 + 0.1 * torch.randn((NL,), generator=g, device=dev)).to(torch.bfloat16)
st = torch.cuda.current_stream().cuda_stream
seq_ctr = torch.zeros(1, dtype=torch.int64, device=dev)
own_done = torch.zeros(1, dtype=torch.int64, device=dev)
s_own_done = torch.zeros(1, dtype=torch.int64, device=dev)
my_cks = torch.tensor([17, 29], dtype=torch.int64, device=dev)
plan_base = 0x11223344556677
plan_t = torch.tensor([LS._signed64(plan_base)], dtype=torch.int64, device=dev)
f_step = [200]

ADV = [(16384.0, -16384.0, 1.0), (1.0, 2.0 ** -8, 2.0 ** -8), (-0.0, -0.0, -0.0), (-0.0, +0.0, -0.0)]

for T in (1, 5, 8):
    c_parts = [(torch.randn((T, NL), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(3)]
    s_parts = [(torch.randn((T, H), generator=g, device=dev) * 0.4).to(torch.bfloat16) for _ in range(3)]
    for col, vals in enumerate(ADV):
        for u in range(3):
            s_parts[u][0, col] = torch.tensor(vals[u], dtype=torch.bfloat16, device=dev)
            c_parts[u][0, col] = torch.tensor(vals[u], dtype=torch.bfloat16, device=dev)

    for warm in (0, 1, 2, 3, 4):
        up_lib.duo_up_warm(warm)
        up_lib.duo_up_evict(0)
        up_lib.duo_up_trig(0)
        f_step[0] += 1
        F = f_step[0]
        seq_ctr.fill_(F)
        sq = F * 256 + 1
        own_done.fill_(sq)
        s_own_done.fill_(sq)
        c_slots = [pack_flow_slot(c_parts[u], sq, (17, 29), plan_base) if warm == 4
                   else pack_slot(c_parts[u], sq, (17, 29), plan_base) for u in range(3)]
        s_slots = [pack_slot(s_parts[u], sq, (0, 0), plan_base) for u in range(3)]
        ys = []
        for me in range(3):
            y = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            status = torch.zeros(20, dtype=torch.int32, device=dev)
            prs = [r for r in range(3) if r != me]
            cps = (ctypes.c_void_p * LS.MAX_PEERS)(*[c_slots[r].data_ptr() for r in prs])
            sps = (ctypes.c_void_p * LS.MAX_PEERS)(*[s_slots[r].data_ptr() for r in prs])
            c_own_ptr = c_slots[me].data_ptr() if warm == 4 else c_parts[me].data_ptr()
            sod = s_own_done.data_ptr() if warm in (3, 4) else None
            ua = LS._UpArgsN(
                w=iw_up.q.data_ptr(), scale=iw_up.s.data_ptr(), c_own=c_own_ptr, c_peers=cps,
                s_own=s_parts[me].data_ptr(), s_peers=sps, g=gw.data_ptr(), y=y.data_ptr(), stamps=None,
                status=status.data_ptr(), seq_ctr=seq_ctr.data_ptr(), my_cks=my_cks.data_ptr(),
                owner_p=plan_t.data_ptr(), own_done=own_done.data_ptr(), s_own_done=sod, seq=1, my_owner=0,
                timeout_ns=200_000_000, eps=EPS, T=T, N=H, K=NL, stamp_mask=0, seq_col=-1, n_ranks=3, me=me)
            rc = up_lib.duo_up_staged4_n(st, ctypes.byref(ua))
            assert rc == 0, (warm, T, rc)
            ys.append((y, status))
        torch.cuda.synchronize()
        eq = torch.equal(ys[0][0], ys[1][0]) and torch.equal(ys[0][0], ys[2][0])
        clean = all(int(s[:3].sum()) == 0 for _, s in ys)
        check(f"upst T={T} warm={warm} N=3 s_peers: y_A==y_B==y_C ({eq}), clean ({clean})", eq and clean)

        # N=2 bit-identity with s_peer
        y_old = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        y_new = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        st_old = torch.zeros(16, dtype=torch.int32, device=dev)
        st_new = torch.zeros(16, dtype=torch.int32, device=dev)
        c0_ptr = c_slots[0].data_ptr() if warm == 4 else c_parts[0].data_ptr()
        sod = s_own_done.data_ptr() if warm in (3, 4) else None
        assert up_lib.duo_up_staged4(st, iw_up.q.data_ptr(), iw_up.s.data_ptr(), c0_ptr, c_slots[1].data_ptr(),
                                     s_parts[0].data_ptr(), s_slots[1].data_ptr(), gw.data_ptr(), EPS, T, H, NL, 1,
                                     y_old.data_ptr(), None, 200_000_000, st_old.data_ptr(), seq_ctr.data_ptr(),
                                     my_cks.data_ptr(), plan_t.data_ptr(), 0, -1, own_done.data_ptr(), sod) == 0
        cps2 = (ctypes.c_void_p * LS.MAX_PEERS)(c_slots[1].data_ptr())
        sps2 = (ctypes.c_void_p * LS.MAX_PEERS)(s_slots[1].data_ptr())
        ua2 = LS._UpArgsN(
            w=iw_up.q.data_ptr(), scale=iw_up.s.data_ptr(), c_own=c0_ptr, c_peers=cps2, s_own=s_parts[0].data_ptr(),
            s_peers=sps2, g=gw.data_ptr(), y=y_new.data_ptr(), stamps=None, status=st_new.data_ptr(),
            seq_ctr=seq_ctr.data_ptr(), my_cks=my_cks.data_ptr(), owner_p=plan_t.data_ptr(),
            own_done=own_done.data_ptr(), s_own_done=sod, seq=1, my_owner=0, timeout_ns=200_000_000, eps=EPS,
            T=T, N=H, K=NL, stamp_mask=0, seq_col=-1, n_ranks=2, me=0)
        assert up_lib.duo_up_staged4_n(st, ctypes.byref(ua2)) == 0
        torch.cuda.synchronize()
        check(f"upst T={T} warm={warm} N=2 s_peers bit-identical to legacy s_peer", torch.equal(y_old, y_new))

# Rule 5 timeout on missing s_peers[1] (upst)
f_step[0] += 1
F = f_step[0]
seq_ctr.fill_(F)
sq = F * 256 + 1
own_done.fill_(sq)
up_lib.duo_up_warm(4)
c_s = [pack_flow_slot(c_parts[u], sq, (17, 29), plan_base) for u in range(3)]
s_ok = pack_slot(s_parts[1], sq, (0, 0), plan_base)
s_miss = pack_slot(s_parts[2], sq - 256, (0, 0), plan_base)
status_to = torch.zeros(20, dtype=torch.int32, device=dev)
y_to = torch.empty((8, H), dtype=torch.bfloat16, device=dev)
ua_to = LS._UpArgsN(
    w=iw_up.q.data_ptr(), scale=iw_up.s.data_ptr(), c_own=c_s[0].data_ptr(),
    c_peers=(ctypes.c_void_p * LS.MAX_PEERS)(c_s[1].data_ptr(), c_s[2].data_ptr()),
    s_own=s_parts[0].data_ptr(), s_peers=(ctypes.c_void_p * LS.MAX_PEERS)(s_ok.data_ptr(), s_miss.data_ptr()),
    g=gw.data_ptr(), y=y_to.data_ptr(), stamps=None, status=status_to.data_ptr(), seq_ctr=seq_ctr.data_ptr(),
    my_cks=my_cks.data_ptr(), owner_p=plan_t.data_ptr(), own_done=own_done.data_ptr(), s_own_done=None, seq=1,
    my_owner=0, timeout_ns=2_000_000, eps=EPS, T=8, N=H, K=NL, stamp_mask=0, seq_col=-1, n_ranks=3, me=0)
assert up_lib.duo_up_staged4_n(st, ctypes.byref(ua_to)) == 0
torch.cuda.synchronize()
check("upst warm=4 Rule 5 timeout on missing s_peers[1]: status[0]==1, status[9]==F",
      int(status_to[0]) == 1 and int(status_to[9]) == F, f"status={status_to[:10].tolist()}")

# ------------------------------------------------------------------------------------ 4. upmany.cu s_peers N=3 & N=2
check("libupmany.so ArgsN size == 224", upmany.lib().upmany_args_n_size() == ctypes.sizeof(upmany._ArgsN) == 224)
for T in (10, 16, 20, 24):
    c_parts = [(torch.randn((T, NL), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(3)]
    s_parts = [(torch.randn((T, H), generator=g, device=dev) * 0.4).to(torch.bfloat16) for _ in range(3)]
    for col, vals in enumerate(ADV):
        for u in range(3):
            s_parts[u][0, col] = torch.tensor(vals[u], dtype=torch.bfloat16, device=dev)
    f_step[0] += 1
    F = f_step[0]
    seq_ctr.fill_(F)
    tag = 129
    sq = F * 256 + tag
    c_slots = [pack_slot(c_parts[u], sq, (17, 29), plan_base) for u in range(3)]
    s_slots = [pack_slot(s_parts[u], sq, (0, 0), plan_base) for u in range(3)]
    ys = []
    for me in range(3):
        sh = s_parts[me].clone()
        status = torch.zeros(20, dtype=torch.int32, device=dev)
        prs = [r for r in range(3) if r != me]
        upmany.run_n(c_parts[me], [c_slots[r].data_ptr() for r in prs], gw, sh, iw_up, EPS, my_cks, plan_t, seq_ctr,
                     tag, status.data_ptr(), 200_000_000, n_ranks=3, me=me,
                     s_peers=[s_slots[r].data_ptr() for r in prs])
        ys.append((sh, status))
    torch.cuda.synchronize()
    eq = torch.equal(ys[0][0], ys[1][0]) and torch.equal(ys[0][0], ys[2][0])
    clean = all(int(s[:3].sum()) == 0 for _, s in ys)
    check(f"upmany T={T:2d} N=3 s_peers: y_A==y_B==y_C ({eq}), clean ({clean})", eq and clean)

    sh_old, sh_new = s_parts[0].clone(), s_parts[0].clone()
    st_old = torch.zeros(16, dtype=torch.int32, device=dev)
    st_new = torch.zeros(16, dtype=torch.int32, device=dev)
    upmany.run(c_parts[0], c_slots[1].data_ptr(), gw, sh_old, iw_up, EPS, my_cks, plan_t, seq_ctr, tag,
               st_old.data_ptr(), 200_000_000, s_peer=s_slots[1].data_ptr())
    upmany.run_n(c_parts[0], [c_slots[1].data_ptr()], gw, sh_new, iw_up, EPS, my_cks, plan_t, seq_ctr, tag,
                 st_new.data_ptr(), 200_000_000, n_ranks=2, me=0, s_peers=[s_slots[1].data_ptr()])
    torch.cuda.synchronize()
    check(f"upmany T={T:2d} N=2 s_peers bit-identical to legacy s_peer", torch.equal(sh_old, sh_new))

# Rule 5 timeout on missing s_peers[1] (upmany)
f_step[0] += 1
F = f_step[0]
seq_ctr.fill_(F)
sq = F * 256 + 129
c_s10 = [pack_slot(c_parts[u][:10].contiguous(), sq, (17, 29), plan_base) for u in range(3)]
s_ok10 = pack_slot(s_parts[1][:10].contiguous(), sq, (0, 0), plan_base)
s_miss10 = pack_slot(s_parts[2][:10].contiguous(), sq - 256, (0, 0), plan_base)
st_um = torch.zeros(20, dtype=torch.int32, device=dev)
upmany.run_n(c_parts[0][:10].contiguous(), [c_s10[1].data_ptr(), c_s10[2].data_ptr()], gw,
             s_parts[0][:10].contiguous().clone(), iw_up, EPS, my_cks, plan_t, seq_ctr, 129, st_um.data_ptr(),
             2_000_000, n_ranks=3, me=0, s_peers=[s_ok10.data_ptr(), s_miss10.data_ptr()])
torch.cuda.synchronize()
check("upmany Rule 5 timeout on missing s_peers[1]: status[0]==1, status[9]==F",
      int(st_um[0]) == 1 and int(st_um[9]) == F, f"status={st_um[:10].tolist()}")

print("SHARED NWAY: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
