"""Part 3A-3E N-way CPU verification tests (no GPU required):
  1. Partition invariants for N = 2..8:
     - shhalf.unit_range (6,144 units = 48 blocks of 128; exact N=2/N=3 ranges; % 128 == 0; >= 768)
     - kdaheads.head_range (96 heads = 12 groups of 8; exact N=2/N=3/N=5 ranges; % 8 == 0; >= 8)
     - vsplit.vocab_range & max_vocab_shard (163,840 tokens = 20 blocks of 8,192; N=3 -> [57344, 57344, 49152])
     - mlp0.mlp_unit_range (33,792 & 14,336 units; % 64 == 0; >= 1,024; N=3 -> [11264]*3 and [4800, 4800, 4736])
     - prows.split_parts (T in {1024, 2048, 3072, 4096, 8192, 12288}, N = 2..8; min >= 1024 else None)
  2. Canonical 0 -> 1 -> ... -> N - 1 FP32 __fadd_rn (+ __fmul_rn) + single BF16 round reference tests:
     - shared halves (upst/upmany/recv_shared), i8rows_n partial-sum reductions
     - vsx BF16 mlp0 (k_vsx_add_n) & FP32 draft_mlp (k_vsx_sum32_n)
     - verify1 Msg 0 logsumexp + draft-logit ownership, Msg 1 strict lowest-global-rank tie-breaking & mass sum
     - Path-S draft-token ownership check (lo_p <= c < hi_p, zero clobber!)
  3. dsachain.agreed() multi-peer agreement, mismatch -> False, bad prefix -> RuntimeError (N=2 & N=3)
  4. LockStep.hq_half() support check (NU in {3072, 2048} supported; N=4..8 returns None cleanly)
  5. ctypes ABI struct layout checks (_UpArgsN=272, upmany._ArgsN=224, i8rows._ArgsN=344,
     duolink.GatherArgsN=200, mxproj._HeadsArgs=72, verify1._MsgN=96, verify1._ArgsN=752, draftcand._ArgsN=448)
  6. commitcap.own_heads, kdaheads.commit_range, armx8.decode_rows, mxproj.linear scalar guard,
     and LockStep.kda_recv_n layout checks for N=3 and uneven N=5
  7. VSP2 and RXR2 rank-permutation handshake validators (3/4-way meshes + all negative cases)
  8. rowsx fland[N] offset non-overlap across all (rank, parity, block) for N = 2..8 and size <= 64 KiB
   python3 -I engine/tests/test_part3_nway_cpu.py      ("PART 3 NWAY CPU: ALL PASS")"""
import ctypes
import os
import struct
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
REPO = os.path.join(ENG, "..")

if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        _t = types.ModuleType("torch")
        _t.Tensor = type("Tensor", (), {})
        _t.dtype = object
        _t.int8, _t.int32, _t.int64, _t.float32, _t.bfloat16 = 0, 1, 2, 3, 4
        _t.uint8, _t.float16, _t.float8_e4m3fn = 5, 6, 7
        _t.nn = types.ModuleType("torch.nn")
        _t.nn.functional = types.ModuleType("torch.nn.functional")
        _t.cuda = types.SimpleNamespace(
            CUDAGraph=type("G", (), {"replay": lambda self: None}),
            is_current_stream_capturing=lambda: False,
            current_stream=lambda: types.SimpleNamespace(cuda_stream=0),
        )
        sys.modules["torch"] = _t
        sys.modules["torch.nn"] = _t.nn
        sys.modules["torch.nn.functional"] = _t.nn.functional

if "triton" not in sys.modules:
    try:
        import triton  # noqa: F401
    except ImportError:
        _tr = types.ModuleType("triton")
        _tr.jit = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
        _tl = types.ModuleType("triton.language")
        _tl.constexpr = object
        _tr.language = _tl
        sys.modules["triton"] = _tr
        sys.modules["triton.language"] = _tl

sys.path.insert(0, ENG)
sys.path.insert(0, os.path.join(REPO, "duo"))

import duolink as DL  # noqa: E402
from k31_engine import armx8, commitcap, draftcand, dsachain, hq, i8rows, kdaheads  # noqa: E402
from k31_engine import lockstep as LS  # noqa: E402
from k31_engine import mlp0, mxfp4dg, mxproj, prows, rowsx, shhalf  # noqa: E402
from k31_engine import upmany as UM  # noqa: E402
from k31_engine import verify1, vsplit  # noqa: E402

fails = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)
    if not cond:
        fails.append(name)


def raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


# ------------------------------------------------------------------------------------ 1. Partition invariants (N = 2..8)
sh_ok = True
sh_detail = ""
for nr in range(2, 9):
    rs = [shhalf.unit_range(r, nr) for r in range(nr)]
    cur = 0
    for u0, u_len in rs:
        if u0 != cur or u_len % 128 != 0 or u_len < 768:
            sh_ok = False
            sh_detail = f"N={nr}: {rs}"
        cur += u_len
    if cur != shhalf.I_UNITS:
        sh_ok = False
        sh_detail = f"N={nr}: total {cur} != {shhalf.I_UNITS}"

check("shhalf.unit_range covers [0, 6144) contiguously for N=2..8 with %128==0 and >=768", sh_ok, sh_detail)
check("shhalf.unit_range exact N=2 and N=3 partitions",
      [shhalf.unit_range(r, 2) for r in range(2)] == [(0, 3072), (3072, 3072)]
      and [shhalf.unit_range(r, 3) for r in range(3)] == [(0, 2048), (2048, 2048), (4096, 2048)])
check("shhalf.unit_range rejects out-of-range rank or n_ranks",
      all(raises(ValueError, shhalf.unit_range, r, nr) for r, nr in (
          (-1, 2), (2, 2), (3, 3), (0, 1), (0, 9))))

kh_ok = True
kh_detail = ""
for nr in range(2, 9):
    rs = [kdaheads.head_range(r, nr) for r in range(nr)]
    cur = 0
    for h0, nh in rs:
        if h0 != cur or nh % 8 != 0 or nh < 8:
            kh_ok = False
            kh_detail = f"N={nr}: {rs}"
        cur += nh
    if cur != kdaheads.TOTAL_HEADS:
        kh_ok = False
        kh_detail = f"N={nr}: total {cur} != {kdaheads.TOTAL_HEADS}"

check("kdaheads.head_range covers [0, 96) contiguously for N=2..8 with %8==0 and >=8", kh_ok, kh_detail)
check("kdaheads.head_range exact N=2, N=3, N=5 partitions",
      [kdaheads.head_range(r, 2) for r in range(2)] == [(0, 48), (48, 48)]
      and [kdaheads.head_range(r, 3) for r in range(3)] == [(0, 32), (32, 32), (64, 32)]
      and [kdaheads.head_range(r, 5) for r in range(5)] == [(0, 24), (24, 24), (48, 16), (64, 16), (80, 16)])
check("kdaheads.head_range rejects out-of-range rank or n_ranks",
      all(raises(ValueError, kdaheads.head_range, r, nr) for r, nr in (
          (-1, 2), (2, 2), (3, 3), (0, 1), (0, 9))))


# ------------------------------------------------------------------------------------ 2. Canonical FP32 reduction & i8rows_n
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 float32 -> BF16 uint16 round-to-nearest-even (matching __float2bfloat16_rn)."""
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    nan_out = ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_out, out)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def reduce_shared_canonical(me: int, own_u16: np.ndarray, peers_u16: list, scale: np.ndarray = None) -> np.ndarray:
    """Canonical 0 -> 1 -> ... -> N - 1 FP32 __fadd_rn (+ optional __fmul_rn scale) + single BF16 round."""
    nr = len(peers_u16) + 1

    def get_f32(r: int) -> np.ndarray:
        if r == me:
            return bf16_u16_to_f32(own_u16)
        p = r if r < me else r - 1
        return bf16_u16_to_f32(peers_u16[p])

    acc = get_f32(0).copy()
    for r in range(1, nr):
        acc = np.float32(acc) + np.float32(get_f32(r))
    if scale is not None:
        acc = np.float32(acc) * np.asarray(scale, dtype=np.float32)
    return f32_to_bf16_u16(acc)


def reduce_i8rows_n_ref(me: int, parts_by_rank: list, scale: np.ndarray) -> np.ndarray:
    """Simulate k_i8_rows_n: each station computes its own rank slice first, peers in any arrival order, stores
    per-rank FP32 partial into part[rk], then sums strictly in global rank order 0 -> 1 -> ... -> N - 1."""
    nr = len(parts_by_rank)
    visit_order = [me] + [r for r in range(nr) if r != me]
    stored = [None] * nr
    for rk in visit_order:
        stored[rk] = np.asarray(parts_by_rank[rk], dtype=np.float32).copy()
    acc = stored[0].copy()
    for rk in range(1, nr):
        acc = np.float32(acc) + np.float32(stored[rk])
    return f32_to_bf16_u16(np.float32(acc) * np.asarray(scale, dtype=np.float32))


adv_triples = np.array([
    [16384.0, -16384.0, 1.0],
    [1.0, 2.0 ** -8, 2.0 ** -8],
    [-0.0, -0.0, -0.0],
    [-0.0, +0.0, -0.0],
    [+0.0, -0.0, -0.0],
], dtype=np.float32)
adv_u16 = [f32_to_bf16_u16(adv_triples[:, r]) for r in range(3)]
sh_outs = [reduce_shared_canonical(me, adv_u16[me], [adv_u16[r] for r in range(3) if r != me]) for me in range(3)]
check("Shared-half canonical FP32 reduction: adversarial BF16 triples match across all 3 ranks",
      np.array_equal(sh_outs[0], sh_outs[1]) and np.array_equal(sh_outs[0], sh_outs[2])
      and bf16_u16_to_f32(sh_outs[0])[0] == 1.0
      and bf16_u16_to_f32(sh_outs[0])[1] == np.float32(1.0 + 2.0 ** -7)
      and int(sh_outs[0][2]) == 0x8000 and int(sh_outs[0][3]) == 0x0000)

sc_adv = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
i8_adv = [reduce_i8rows_n_ref(me, [adv_triples[:, r] for r in range(3)], sc_adv) for me in range(3)]
check("i8rows_n canonical FP32 partial-sum reduction: adversarial triples match across all 3 ranks",
      np.array_equal(i8_adv[0], i8_adv[1]) and np.array_equal(i8_adv[0], i8_adv[2])
      and bf16_u16_to_f32(i8_adv[0])[0] == 1.0
      and bf16_u16_to_f32(i8_adv[0])[1] == np.float32(1.0 + 2.0 ** -7)
      and int(i8_adv[0][2]) == 0x8000)

rng = np.random.default_rng(2026)
for nr in (3, 4, 5):
    count = 2048
    parts_u16 = [f32_to_bf16_u16((rng.standard_normal(count) * (2.0 ** rng.integers(-6, 8, size=count))).astype(np.float32))
                 for _ in range(nr)]
    sh_r = [reduce_shared_canonical(me, parts_u16[me], [parts_u16[r] for r in range(nr) if r != me]) for me in range(nr)]
    parts_f32 = [(rng.standard_normal(count) * (2.0 ** rng.integers(-6, 8, size=count))).astype(np.float32)
                 for _ in range(nr)]
    scales = (rng.uniform(0.01, 2.0, size=count)).astype(np.float32)
    i8_r = [reduce_i8rows_n_ref(me, parts_f32, scales) for me in range(nr)]
    check(f"Rank-permutation invariance for N={nr}: shared-half & i8rows_n bit-identical across all {nr} ranks",
          all(np.array_equal(sh_r[0], sh_r[u]) for u in range(1, nr))
          and all(np.array_equal(i8_r[0], i8_r[u]) for u in range(1, nr)))

# N = 2 bit-identity vs legacy (v[0] + v[1]) * sc
p0 = (rng.standard_normal(2048) * 16.0).astype(np.float32)
p1 = (rng.standard_normal(2048) * 16.0).astype(np.float32)
sc2 = rng.uniform(0.05, 1.5, size=2048).astype(np.float32)
legacy2 = f32_to_bf16_u16((p0 + p1) * sc2)
n2_0 = reduce_i8rows_n_ref(0, [p0, p1], sc2)
n2_1 = reduce_i8rows_n_ref(1, [p0, p1], sc2)
check("N=2 bit-identity: i8rows_n matches legacy to_bf((v[0] + v[1]) * sc) bit-for-bit on both ranks",
      np.array_equal(n2_0, legacy2) and np.array_equal(n2_1, legacy2))


# ------------------------------------------------------------------------------------ 3. dsachain.agreed() multi-peer
hook_mod_name = "k31_engine.hook"
saved_hook = sys.modules.get(hook_mod_name)
fake_hook = types.ModuleType(hook_mod_name)
sys.modules[hook_mod_name] = fake_hook
try:
    w_list = [types.SimpleNamespace(mla_attn=types.SimpleNamespace(layer_name=f"model.layers.{i}.self_attn"))
              for i in (3, 7, 11)]

    # N = 3 all agree
    fake_hook._LS = [types.SimpleNamespace(n_ranks=3, n_peers=2, _swap_all=lambda ms: [bytes(m) for m in ms])]
    ok_agree = dsachain.agreed(w_list, lambda _m: None)

    # N = 3 peer 1 disagrees (valid prefix, different crc)
    def _swap_mismatch(ms):
        return [bytes(ms[0]), b"dsac\x00\x00\x00\x00" if ms[1][4:] != b"\x00\x00\x00\x00" else b"dsac\x01\x00\x00\x00"]

    fake_hook._LS = [types.SimpleNamespace(n_ranks=3, n_peers=2, _swap_all=_swap_mismatch)]
    ok_mismatch = dsachain.agreed(w_list, lambda _m: None) is False

    # N = 3 bad prefix raises RuntimeError
    fake_hook._LS = [types.SimpleNamespace(n_ranks=3, n_peers=2, _swap_all=lambda ms: [bytes(ms[0]), b"BAD!1234"])]
    ok_bad_prefix = raises(RuntimeError, dsachain.agreed, w_list, lambda _m: None)

    # N = 2 backward compatibility via _swap
    fake_hook._LS = [types.SimpleNamespace(n_ranks=2, n_peers=1, _swap=lambda m: bytes(m))]
    ok_n2 = dsachain.agreed(w_list, lambda _m: None)

    # No lockstep -> True
    fake_hook._LS = [None]
    ok_none = dsachain.agreed(w_list, lambda _m: None)

    check("dsachain.agreed() handles N=3 agree/mismatch/bad-prefix, N=2 _swap, and ls=None",
          ok_agree and ok_mismatch and ok_bad_prefix and ok_n2 and ok_none)
finally:
    if saved_hook is None:
        sys.modules.pop(hook_mod_name, None)
    else:
        sys.modules[hook_mod_name] = saved_hook


# ------------------------------------------------------------------------------------ 4. LockStep.hq_half() NU support
orig_sh_make = shhalf.make
try:
    shhalf.make = lambda mlp, e, n_ranks=2: types.SimpleNamespace(
        e=e, n_ranks=n_ranks, sends=True, u0=shhalf.unit_range(e, n_ranks)[0], U=shhalf.unit_range(e, n_ranks)[1])
    dummy_mlp = object()
    hq_n2 = LS.LockStep.hq_half(types.SimpleNamespace(halves={}, me=0, n_ranks=2), dummy_mlp)
    hq_n3 = LS.LockStep.hq_half(types.SimpleNamespace(halves={}, me=1, n_ranks=3), dummy_mlp)
    hq_n4_to_8 = [LS.LockStep.hq_half(types.SimpleNamespace(halves={}, me=0, n_ranks=nr), dummy_mlp) for nr in range(4, 9)]
    check("LockStep.hq_half supports N=2 (NU=3072) & N=3 (NU=2048), returns None cleanly for N=4..8",
          hq.SUPPORTED_NU == (3072, 2048)
          and hq_n2 is not None and hq_n2.U == 3072
          and hq_n3 is not None and hq_n3.U == 2048
          and all(x is None for x in hq_n4_to_8))
finally:
    shhalf.make = orig_sh_make


# ------------------------------------------------------------------------------------ 5. ctypes ABI struct sizes
check("Part 3A-3C ctypes ABI sizes (_UpArgsN=272, upmany._ArgsN=224, i8rows._ArgsN=344, GatherArgsN=200, _HeadsArgs=72)",
      ctypes.sizeof(LS._UpArgsN) == 272
      and ctypes.sizeof(UM._ArgsN) == 224
      and ctypes.sizeof(i8rows._ArgsN) == 344 and i8rows.args_n_size() == 344
      and ctypes.sizeof(DL.GatherArgsN) == 200
      and ctypes.sizeof(mxproj._HeadsArgs) == 72,
      f"got ({ctypes.sizeof(LS._UpArgsN)}, {ctypes.sizeof(UM._ArgsN)}, {ctypes.sizeof(i8rows._ArgsN)}, "
      f"{ctypes.sizeof(DL.GatherArgsN)}, {ctypes.sizeof(mxproj._HeadsArgs)})")


# ------------------------------------------------------------------------------------ 6. commitcap, armx8, mxproj, kda_recv_n
saved_kh_ls = kdaheads._S["ls"]
saved_kh_on = kdaheads.ON
saved_mx_on = mxproj.ON
saved_live = kdaheads.lockstep_live
saved_env_kda = os.environ.get("K31_LS_KDA_HEADS")
try:
    os.environ["K31_LS_KDA_HEADS"] = "1"
    kdaheads._S["ls"] = types.SimpleNamespace(me=1, n_ranks=3, serving=True, live=lambda: True)
    c3 = commitcap.own_heads(96)
    r3 = kdaheads.commit_range(96)
    kdaheads._S["ls"] = types.SimpleNamespace(me=3, n_ranks=5, serving=True, live=lambda: True)
    c5 = commitcap.own_heads(96)
    kdaheads._S["ls"] = types.SimpleNamespace(me=1, n_ranks=3, serving=False, live=lambda: False)
    c_idle = commitcap.own_heads(96)
    r_idle = kdaheads.commit_range(96)
    os.environ["K31_LS_KDA_HEADS"] = "0"
    kdaheads._S["ls"] = types.SimpleNamespace(me=1, n_ranks=3, serving=True, live=lambda: True)
    c_off = commitcap.own_heads(96)
    check("commitcap.own_heads & kdaheads.commit_range partition by (me, n_ranks) when serving, (0, 96) when idle/off",
          c3 == (32, 32) and r3 == (32, 32) and c5 == (64, 16) and c_idle == (0, 96) and r_idle == (0, 96)
          and c_off == (0, 96),
          f"got c3={c3} r3={r3} c5={c5} c_idle={c_idle} r_idle={r_idle} c_off={c_off}")

    kdaheads.ON = True
    # N=3 with mxproj OFF -> must return T (no heads_rows call!)
    mxproj.ON = False
    kdaheads.lockstep_live = lambda: types.SimpleNamespace(me=2, n_ranks=3)
    dr_n3 = armx8.decode_rows(4)
    # N=2 with mxproj ON -> 1.7's heads_rows(4, 0) (mxproj.linear's legacy station path quantizes that many rows)
    mxproj.ON = True
    kdaheads.lockstep_live = lambda: types.SimpleNamespace(me=0, n_ranks=2)
    dr_n2_mx = armx8.decode_rows(4)
    # N=2 with mxproj OFF -> calls mxfp4dg.heads_rows(4, 1)
    mxproj.ON = False
    kdaheads.lockstep_live = lambda: types.SimpleNamespace(me=1, n_ranks=2)
    dr_n2_dg = armx8.decode_rows(4)
    check("armx8.decode_rows returns T for N>2 and 1.7's heads_rows at N=2 (with or without mxproj)",
          dr_n3 == 4 and dr_n2_mx == (mxfp4dg.heads_rows(4, 0) or 4) and dr_n2_dg == (mxfp4dg.heads_rows(4, 1) or 4))

    # mxproj.linear rejects scalar station >= 2
    dummy_x = types.SimpleNamespace(shape=(4, 7168))
    check("mxproj.linear rejects scalar station=2 (requires (h0, nh) tuple for N>2)",
          raises(ValueError, mxproj.linear, dummy_x, None, None, 49152, 2))
finally:
    kdaheads._S["ls"] = saved_kh_ls
    kdaheads.ON = saved_kh_on
    mxproj.ON = saved_mx_on
    kdaheads.lockstep_live = saved_live
    if saved_env_kda is None:
        os.environ.pop("K31_LS_KDA_HEADS", None)
    else:
        os.environ["K31_LS_KDA_HEADS"] = saved_env_kda

# LockStep.kda_recv_n layout check for uneven N=5 (me=2, whole=False and whole=True)
kda_ranges_5 = [kdaheads.head_range(r, 5) for r in range(5)]
fake_ls5 = types.SimpleNamespace(
    n_ranks=5, me=2, kda=0x1000000, kda_region=0x100000, kda_slot=0x10000,
    kda_ranges=kda_ranges_5,
    seq=types.SimpleNamespace(data_ptr=lambda: 0x2000),
    plan_word=types.SimpleNamespace(data_ptr=lambda: 0x3000),
    status_d=0x4000, stamps_k=None,
)
_saved_bound = LS._bound
LS._bound = lambda: LS.EAGER_TIMEOUT_NS
try:
    xs5, tr5, rb0_5, nrb_5, ldx_5, meta5 = LS.LockStep.kda_recv_n(fake_ls5, idx=5, T=8, whole=False)
    xs5w, tr5w, rb0_5w, nrb_5w, ldx_5w, meta5w = LS.LockStep.kda_recv_n(fake_ls5, idx=5, T=8, whole=True)
finally:
    LS._bound = _saved_bound
off5 = (5 % LS.KDA_SLOTS) * fake_ls5.kda_slot
check("LockStep.kda_recv_n produces exact global-rank buffers, trailers, rb0, nrb, ldx for uneven N=5",
      rb0_5 == [0, 3, 6, 8, 10] and nrb_5 == [3, 3, 2, 2, 2]
      and ldx_5 == [1024] * 5 and meta5["f16"] == 1 and meta5["xg"] == 8 * 1024 + 32 and meta5["tg"] == 2 * (8 * 1024 + 32)
      and xs5[2] == fake_ls5.kda + off5 and tr5[2] == 0
      and xs5[0] == fake_ls5.kda + 1 * fake_ls5.kda_region + off5
      and xs5[1] == fake_ls5.kda + 2 * fake_ls5.kda_region + off5
      and xs5[3] == fake_ls5.kda + 3 * fake_ls5.kda_region + off5
      and xs5[4] == fake_ls5.kda + 4 * fake_ls5.kda_region + off5
      and all(tr5[r] == xs5[r] + 8 * 1024 * 2 for r in (0, 1, 3, 4))
      and rb0_5w == rb0_5 and nrb_5w == nrb_5
      and ldx_5w == [3072, 3072, 2048, 2048, 2048] and meta5w["f16"] == 0 and meta5w["xg"] == 1024 and meta5w["tg"] == 0
      and tr5w[2] == 0 and tr5w[0] == xs5w[0] + 8 * 3072 * 2 and tr5w[4] == xs5w[4] + 8 * 2048 * 2)


# ------------------------------------------------------------------------------------ 7. Part 3D & 3E partitions
vr_ok = True
vr_detail = ""
for nr in range(2, 9):
    rs = [vsplit.vocab_range(r, nr) for r in range(nr)]
    cur = 0
    for lo, hi in rs:
        w = hi - lo
        if lo != cur or w <= 0 or w % 8192 != 0:
            vr_ok = False
            vr_detail = f"N={nr}: {rs}"
        cur = hi
    if cur != 163840 or vsplit.max_vocab_shard(nr) != max(hi - lo for lo, hi in rs):
        vr_ok = False
        vr_detail = f"N={nr}: total={cur} max={vsplit.max_vocab_shard(nr)}"

check("vsplit.vocab_range covers [0, 163840) contiguously for N=2..8 with %8192==0 and exact max_vocab_shard",
      vr_ok, vr_detail)
check("vsplit.vocab_range exact N=2 and N=3 partitions",
      [vsplit.vocab_range(r, 2) for r in range(2)] == [(0, 81920), (81920, 163840)]
      and [vsplit.vocab_range(r, 3) for r in range(3)] == [(0, 57344), (57344, 114688), (114688, 163840)]
      and [hi - lo for lo, hi in (vsplit.vocab_range(r, 3) for r in range(3))] == [57344, 57344, 49152]
      and all(raises(ValueError, vsplit.vocab_range, r, nr) for r, nr in ((-1, 2), (2, 2), (3, 3), (0, 1), (0, 9))))

mlp_ok = True
mlp_detail = ""
for total_u in (33792, 14336):
    for nr in range(2, 9):
        rs = [mlp0.mlp_unit_range(total_u, r, nr) for r in range(nr)]
        cur = 0
        for u0, u_len in rs:
            if u0 != cur or u_len % 64 != 0 or u_len < 1024:
                mlp_ok = False
                mlp_detail = f"total={total_u} N={nr}: {rs}"
            cur += u_len
        if cur != total_u:
            mlp_ok = False
            mlp_detail = f"total={total_u} N={nr}: sum={cur}"

check("mlp0.mlp_unit_range (33792 & 14336) covers contiguously for N=2..8 with %64==0 and >=1024", mlp_ok, mlp_detail)
check("mlp0.mlp_unit_range exact N=3 partitions ([11264]*3 and [4800, 4800, 4736])",
      [mlp0.mlp_unit_range(33792, r, 3)[1] for r in range(3)] == [11264, 11264, 11264]
      and [mlp0.mlp_unit_range(14336, r, 3)[1] for r in range(3)] == [4800, 4800, 4736]
      and all(raises(ValueError, mlp0.mlp_unit_range, 33792, r, nr) for r, nr in ((-1, 2), (3, 3), (0, 1), (0, 9))))

sp_ok = True
sp_detail = ""
for T in (1024, 2048, 3072, 4096, 8192, 12288):
    for nr in range(2, 9):
        parts = prows.split_parts(T, nr)
        if T < nr * prows.MIN_PART:
            if parts is not None:
                sp_ok = False
                sp_detail = f"T={T} N={nr}: expected None, got {parts}"
        else:
            if parts is None or len(parts) != nr or parts[0][0] != 0 or parts[-1][1] != T:
                sp_ok = False
                sp_detail = f"T={T} N={nr}: bad parts {parts}"
            else:
                for i, (a, b) in enumerate(parts):
                    if (b - a) < prows.MIN_PART or (i > 0 and (a != parts[i - 1][1] or a % 64 != 0)):
                        sp_ok = False
                        sp_detail = f"T={T} N={nr}: bad span {parts}"
            if nr == 2:
                want_m = prows._round_group(T / 2, T, prows.GROUP)
                if parts != [(0, want_m), (want_m, T)]:
                    sp_ok = False
                    sp_detail = f"N=2 T={T}: {parts} != [(0,{want_m}),({want_m},{T})]"

check("prows.split_parts covers T in {1024..12288}, N=2..8 with %64 cuts, >=1024 min part, None fallback",
      sp_ok and prows.split_parts(2048, 3) is None
      and prows.split_parts(3072, 3) == [(0, 1024), (1024, 2048), (2048, 3072)]
      and prows.split_parts(8192, 3) == [(0, 2752), (2752, 5504), (5504, 8192)]
      and prows.split_parts(12288, 3) == [(0, 4096), (4096, 8192), (8192, 12288)], sp_detail)


# ------------------------------------------------------------------------------------ 8. VSP2 & RXR2 handshake validators
def _vsp2_mesh(nr: int, rows: int = 64, V: int = 163840, region: int = 1 << 24):
    max_w = vsplit.max_vocab_shard(nr, V)
    cfg = (vsplit.MAGIC_N, rows, max_w, V, nr, region)
    sent = {(me, r): vsplit._pack_vsp_handshake_n(rows, max_w, V, me, nr, r, region)
            for me in range(nr) for r in range(nr) if r != me}
    return cfg, max_w, sent


cfg_v3, mw3, hs_v3 = _vsp2_mesh(3)
cfg_v4, mw4, hs_v4 = _vsp2_mesh(4)
for me in range(3):
    prs = [r for r in range(3) if r != me]
    vsplit._validate_vsp_handshakes_n(me, 3, cfg_v3, prs, [hs_v3[(r, me)] for r in prs])
for me in range(4):
    prs = [r for r in range(4) if r != me]
    vsplit._validate_vsp_handshakes_n(me, 4, cfg_v4, prs, [hs_v4[(r, me)] for r in prs])
vsplit._validate_vsp_handshakes_n(0, 3, cfg_v3, [1, 2],
                                  [vsplit._pack_vsp_handshake_n(64, mw3, 163840, 0, 3, r, 1 << 24) for r in (1, 2)],
                                  loop=True)
bad_vsp_cases = [
    [hs_v3[(2, 0)], hs_v3[(1, 0)]],                                                               # rotated peers
    [vsplit._pack_vsp_handshake_n(64, mw3, 163840, 1, 3, 2, 1 << 24), hs_v3[(2, 0)]],             # wrong expected_peer
    [hs_v3[(1, 0)], hs_v3[(1, 0)]],                                                               # duplicate peer
    [struct.pack(vsplit._HS_N_FMT, vsplit.MAGIC, 64, mw3, 163840, 1, 3, 0, 1 << 24), hs_v3[(2, 0)]],  # wrong magic
    [vsplit._pack_vsp_handshake_n(32, mw3, 163840, 1, 3, 0, 1 << 24), hs_v3[(2, 0)]],             # wrong rows
    [vsplit._pack_vsp_handshake_n(64, mw3, 163840, 1, 3, 0, (1 << 24) + 65536), hs_v3[(2, 0)]],   # wrong region
]
check("VSP2 handshake validates 3/4-way meshes + loopback and rejects rotated/swapped/dup/config mismatches",
      all(raises(RuntimeError, vsplit._validate_vsp_handshakes_n, 0, 3, cfg_v3, [1, 2], raw) for raw in bad_vsp_cases))


def _rxr2_mesh(nr: int, tbig: int = 8192, ks: int = 0, kc: int = 0, yreg: int = 1 << 28):
    cfg = (rowsx.MAGIC_N, nr, tbig, ks, kc, yreg)
    sent = {(me, r): rowsx._pack_rx_handshake_n(me, nr, r, tbig, ks, kc, yreg)
            for me in range(nr) for r in range(nr) if r != me}
    return cfg, sent


cfg_r3, hs_r3 = _rxr2_mesh(3)
cfg_r4, hs_r4 = _rxr2_mesh(4)
for me in range(3):
    prs = [r for r in range(3) if r != me]
    rowsx._validate_rx_handshakes_n(me, 3, cfg_r3, prs, [hs_r3[(r, me)] for r in prs])
for me in range(4):
    prs = [r for r in range(4) if r != me]
    rowsx._validate_rx_handshakes_n(me, 4, cfg_r4, prs, [hs_r4[(r, me)] for r in prs])
rowsx._validate_rx_handshakes_n(0, 3, cfg_r3, [1, 2],
                                [rowsx._pack_rx_handshake_n(0, 3, r, 8192, 0, 0, 1 << 28) for r in (1, 2)],
                                loop=True)
bad_rxr_cases = [
    [hs_r3[(2, 0)], hs_r3[(1, 0)]],                                                               # rotated peers
    [rowsx._pack_rx_handshake_n(1, 3, 2, 8192, 0, 0, 1 << 28), hs_r3[(2, 0)]],                    # wrong expected_peer
    [hs_r3[(1, 0)], hs_r3[(1, 0)]],                                                               # duplicate peer
    [struct.pack(rowsx._HS_N_FMT, rowsx.MAGIC, 1, 3, 0, 8192, 0, 0, 1 << 28, 0), hs_r3[(2, 0)]],  # wrong magic
    [rowsx._pack_rx_handshake_n(1, 3, 0, 4096, 0, 0, 1 << 28), hs_r3[(2, 0)]],                    # wrong tbig
    [rowsx._pack_rx_handshake_n(1, 3, 0, 8192, 64, 0, 1 << 28), hs_r3[(2, 0)]],                   # wrong kda_state
]
check("RXR2 handshake validates 3/4-way meshes + loopback and rejects rotated/swapped/dup/config mismatches",
      all(raises(RuntimeError, rowsx._validate_rx_handshakes_n, 0, 3, cfg_r3, [1, 2], raw) for raw in bad_rxr_cases))
# 1.7's settings checksum of the rows split (prows.rules_word(), the N = 2 handshake's) in the N-way one too
rw = 0x1234ABCD
hs_rw = {(me, r): rowsx._pack_rx_handshake_n(me, 3, r, 8192, 0, 0, 1 << 28, rw)
         for me in range(3) for r in range(3) if r != me}
for me in range(3):
    prs = [r for r in range(3) if r != me]
    rowsx._validate_rx_handshakes_n(me, 3, cfg_r3, prs, [hs_rw[(r, me)] for r in prs], rules=rw)
check("RXR2 handshake refuses a peer whose K31_PROMPT_ROWS_* settings checksum differs",
      raises(RuntimeError, rowsx._validate_rx_handshakes_n, 0, 3, cfg_r3, [1, 2], [hs_rw[(1, 0)], hs_r3[(2, 0)]],
             rules=rw))


# ------------------------------------------------------------------------------------ 9. Canonical vsx / verify1 / Path-S refs
def reduce_sum32_canonical(me: int, own_f32: np.ndarray, peers_f32: list) -> np.ndarray:
    """Reference of k_vsx_sum32_n: strict 0 -> ... -> N - 1 FP32 __fadd_rn + single BF16 round."""
    nr = len(peers_f32) + 1

    def get(r: int) -> np.ndarray:
        if r == me:
            return own_f32
        return peers_f32[r if r < me else r - 1]

    acc = np.asarray(get(0), dtype=np.float32).copy()
    for r in range(1, nr):
        acc = np.float32(acc) + np.float32(get(r))
    return f32_to_bf16_u16(acc)


sum32_adv = [reduce_sum32_canonical(me, adv_triples[:, me], [adv_triples[:, r] for r in range(3) if r != me])
             for me in range(3)]
check("vsx k_vsx_sum32_n canonical FP32 reduction: adversarial triples bit-identical across ranks 0..2",
      np.array_equal(sum32_adv[0], sum32_adv[1]) and np.array_equal(sum32_adv[0], sum32_adv[2])
      and bf16_u16_to_f32(sum32_adv[0])[0] == 1.0
      and bf16_u16_to_f32(sum32_adv[0])[1] == np.float32(1.0 + 2.0 ** -7)
      and int(sum32_adv[0][2]) == 0x8000 and int(sum32_adv[0][3]) == 0x0000)


def verify1_msg0_ref(me: int, m_by_rank: list, s_by_rank: list, draft_tok: int, draft_logits_by_rank: list,
                     ranges: list) -> tuple:
    """Reference of k_verify_n Meeting 1: global max M, canonical 0..N-1 FP32 sumexp, unique owning-rank draft logit."""
    nr = len(ranges)
    M = np.float32(-1e30)
    for r in range(nr):
        M = np.float32(max(float(M), float(m_by_rank[r])))
    Z = np.float32(np.float32(s_by_rank[0]) * np.float32(np.exp(np.float32(m_by_rank[0]) - M)))
    for r in range(1, nr):
        term = np.float32(np.float32(s_by_rank[r]) * np.float32(np.exp(np.float32(m_by_rank[r]) - M)))
        Z = np.float32(Z + term)
    owner_r = next(r for r, (lo, hi) in enumerate(ranges) if lo <= draft_tok < hi)
    return np.float32(M + np.float32(np.log(Z))), np.float32(draft_logits_by_rank[owner_r])


def verify1_msg1_ref(me: int, g_by_rank: list, tok_by_rank: list, mass_by_rank: list) -> tuple:
    """Reference of k_verify_n Meeting 2: strict lowest-global-rank / lowest-global-token-ID tie-breaking & mass sum."""
    nr = len(g_by_rank)
    best_g = np.float32(-np.inf)
    best_tok = 163840
    mass = np.float32(0.0)
    for r in range(nr):
        gr = np.float32(g_by_rank[r])
        tr = int(tok_by_rank[r])
        if gr > best_g or (gr == best_g and tr < best_tok):
            best_g = gr
            best_tok = tr
        mass = np.float32(mass_by_rank[r]) if r == 0 else np.float32(mass + np.float32(mass_by_rank[r]))
    return best_tok, mass


ranges3 = [vsplit.vocab_range(r, 3) for r in range(3)]
# Msg 0: adversarial non-associative sumexp scales + draft token in each of the 3 shards
m0_ok = True
for dtok in (17, 57344 + 42, 114688 + 99):
    ms = [np.float32(10.0), np.float32(10.0), np.float32(10.0)]
    ss = [np.float32(16384.0), np.float32(-16384.0 + 16384.0 + 1.0), np.float32(2.0 ** -8)]
    dls = [np.float32(1.25), np.float32(-3.5), np.float32(7.75)]
    res = [verify1_msg0_ref(me, ms, ss, dtok, dls, ranges3) for me in range(3)]
    owner_r = next(r for r, (lo, hi) in enumerate(ranges3) if lo <= dtok < hi)
    m0_ok &= (res[0] == res[1] == res[2] and res[0][1] == dls[owner_r])
check("verify1 Msg 0 canonical 0..N-1 logsumexp + unique owning-rank draft logit agree across ranks 0..2", m0_ok)

# Msg 1: EXPLICIT equal-Gumbel tie across ranks 0, 1, 2 -> MUST pick rank 0 on ALL stations!
# Also equal-Gumbel tie between rank 1 and rank 2 (rank 0 lower) -> MUST pick rank 1 on ALL stations!
tie_all = [verify1_msg1_ref(me, [5.5, 5.5, 5.5], [1234, 57344 + 5, 114688 + 1], [16384.0, -16384.0, 1.0])
           for me in range(3)]
tie_12 = [verify1_msg1_ref(me, [2.0, 5.5, 5.5], [10, 57344 + 5, 114688 + 1], [1.0, 2.0 ** -8, 2.0 ** -8])
          for me in range(3)]
check("verify1 Msg 1 equal-Gumbel ties strictly pick lowest global rank (0 over 1,2; 1 over 2) + canonical mass",
      tie_all[0] == tie_all[1] == tie_all[2] == (1234, np.float32(1.0))
      and tie_12[0] == tie_12[1] == tie_12[2] == (57344 + 5, np.float32(1.0 + 2.0 ** -7)))

# Path-S draft-token ownership check (lo_p <= c < hi_p, zero clobber!)
draft_ids = [0, 123, 57344 + 77, 114688 + 999, 57343, 114687]  # row r uses draft_ids[r+1]
true_logits = {123: 1111, 57344 + 77: 2222, 114688 + 999: 3333, 57343: 4444, 114687: 5555}
sent_by_rank = {}
for r, (lo, hi) in enumerate(ranges3):
    sent_by_rank[r] = [true_logits[c] if lo <= c < hi else 0 for c in draft_ids[1:]]
clobber_ok = True
naive_clobbered = False
for me in range(3):
    lo_me, hi_me = ranges3[me]
    # Simulate receiver logits row[i][c], initialized with own shard values only
    got_good = [{c: (true_logits[c] if lo_me <= c < hi_me else -1)} for c in draft_ids[1:]]
    got_naive = [{c: (true_logits[c] if lo_me <= c < hi_me else -1)} for c in draft_ids[1:]]
    # Unpack peers in BOTH forward and reverse peer order
    for peer_order in ([r for r in range(3) if r != me], list(reversed([r for r in range(3) if r != me]))):
        g = [{c: (true_logits[c] if lo_me <= c < hi_me else -1)} for c in draft_ids[1:]]
        n = [{c: (true_logits[c] if lo_me <= c < hi_me else -1)} for c in draft_ids[1:]]
        for p_r in peer_order:
            plo, phi = ranges3[p_r]
            for row_i, c in enumerate(draft_ids[1:]):
                if plo <= c < phi:                          # N-way fix: exact ownership
                    g[row_i][c] = sent_by_rank[p_r][row_i]
                if not (lo_me <= c < hi_me):                # N=2 anti-pattern: clobbers!
                    n[row_i][c] = sent_by_rank[p_r][row_i]
        for row_i, c in enumerate(draft_ids[1:]):
            if g[row_i][c] != true_logits[c]:
                clobber_ok = False
            if n[row_i][c] != true_logits[c]:
                naive_clobbered = True
check("Path-S draft-token ownership (lo_p <= c < hi_p): zero clobber across all ranks & orders (naive N=2 clobbers)",
      clobber_ok and naive_clobbered)


# ------------------------------------------------------------------------------------ 10. Part 3D ABI sizes & fland[N]
check("Part 3D ctypes ABI sizes (verify1._MsgN=96, verify1._ArgsN=752, draftcand._ArgsN=448)",
      ctypes.sizeof(verify1._MsgN) == 96
      and ctypes.sizeof(verify1._ArgsN) == 752
      and ctypes.sizeof(draftcand._ArgsN) == 448,
      f"got ({ctypes.sizeof(verify1._MsgN)}, {ctypes.sizeof(verify1._ArgsN)}, {ctypes.sizeof(draftcand._ArgsN)})")

fland_ok = True
fland_detail = ""
for nr in range(2, 9):
    tot_b = rowsx.fland_bytes(nr)
    if tot_b > 65536:
        fland_ok = False
        fland_detail = f"N={nr}: fland_bytes={tot_b} > 65536"
    seen_offs = set()
    for r in range(nr):
        for pr in (0, 1):
            for b in range(rowsx.Y_MAXB):
                off = rowsx.fland_offset(0, r, pr, b, nr)
                if off % 64 != 0 or off < 0 or off + 64 > tot_b or off in seen_offs:
                    fland_ok = False
                    fland_detail = f"N={nr} (r={r},pr={pr},b={b}): bad/dup off={off}"
                seen_offs.add(off)
    if len(seen_offs) != nr * 2 * rowsx.Y_MAXB:
        fland_ok = False
        fland_detail = f"N={nr}: count {len(seen_offs)} != {nr * 2 * rowsx.Y_MAXB}"

check("rowsx fland[N] offsets strictly non-overlapping across all (rank, parity, block) for N=2..8 and <= 64 KiB",
      fland_ok, fland_detail)

print("PART 3 NWAY CPU: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}: {', '.join(fails)})"), flush=True)
sys.exit(1 if fails else 0)
