"""Part 3A-3C N-way CPU verification tests (no GPU required):
  1. Partition invariants for N = 2..8:
     - shhalf.unit_range (6,144 units = 48 blocks of 128; exact N=2/N=3 ranges; % 128 == 0; >= 768)
     - kdaheads.head_range (96 heads = 12 groups of 8; exact N=2/N=3/N=5 ranges; % 8 == 0; >= 8)
  2. Canonical 0 -> 1 -> ... -> N - 1 FP32 __fadd_rn (+ __fmul_rn) + single BF16 round reference tests
     for shared halves (upst/upmany/recv_shared) and i8rows_n partial-sum reductions across adversarial
     BF16 triples, uneven N=5 partitions, rank-permutation invariance, and N=2 bit-identity
  3. dsachain.agreed() multi-peer agreement, mismatch -> False, bad prefix -> RuntimeError (N=2 & N=3)
  4. LockStep.hq_half() support check (NU in {3072, 2048} supported; N=4..8 returns None cleanly)
  5. ctypes ABI struct layout checks (_UpArgsN=272, upmany._ArgsN=224, i8rows._ArgsN=344,
     duolink.GatherArgsN=200, mxproj._HeadsArgs=72)
  6. commitcap.own_heads, kdaheads.commit_range, armx8.decode_rows, mxproj.linear scalar guard,
     and LockStep.kda_recv_n layout checks for N=3 and uneven N=5
   python3 -I engine/tests/test_part3_nway_cpu.py      ("PART 3 NWAY CPU: ALL PASS")"""
import ctypes
import os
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
        _t.cuda = types.SimpleNamespace(
            CUDAGraph=type("G", (), {"replay": lambda self: None}),
            is_current_stream_capturing=lambda: False,
            current_stream=lambda: types.SimpleNamespace(cuda_stream=0),
        )
        sys.modules["torch"] = _t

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
from k31_engine import armx8, commitcap, dsachain, hq, i8rows, kdaheads  # noqa: E402
from k31_engine import lockstep as LS  # noqa: E402
from k31_engine import mxfp4dg, mxproj, shhalf  # noqa: E402
from k31_engine import upmany as UM  # noqa: E402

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
    # N=2 with mxproj ON -> must return T (matches mxproj.linear quant(x, T))
    mxproj.ON = True
    kdaheads.lockstep_live = lambda: types.SimpleNamespace(me=0, n_ranks=2)
    dr_n2_mx = armx8.decode_rows(4)
    # N=2 with mxproj OFF -> calls mxfp4dg.heads_rows(4, 1)
    mxproj.ON = False
    kdaheads.lockstep_live = lambda: types.SimpleNamespace(me=1, n_ranks=2)
    dr_n2_dg = armx8.decode_rows(4)
    check("armx8.decode_rows returns T for N>2 or mxproj.ON, and heads_rows ONLY for N=2 without mxproj",
          dr_n3 == 4 and dr_n2_mx == 4 and dr_n2_dg == (mxfp4dg.heads_rows(4, 1) or 4))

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
xs5, tr5, rb0_5, nrb_5, ldx_5, meta5 = LS.LockStep.kda_recv_n(fake_ls5, idx=5, T=8, whole=False)
xs5w, tr5w, rb0_5w, nrb_5w, ldx_5w, meta5w = LS.LockStep.kda_recv_n(fake_ls5, idx=5, T=8, whole=True)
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

print("PART 3 NWAY CPU: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}: {', '.join(fails)})"), flush=True)
sys.exit(1 if fails else 0)
