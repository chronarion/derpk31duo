"""N-way lockstep transport config, handshake, guards, peer_bytes, trio maps, and canonical FP32 reduction (CPU only):
  1. parse_rank, parse_split, build_owners, parse_peers (N = 2 legacy + N = 3..8 multi-peer + loop[:N] + rejections)
  2. LSK4 rank-permutation handshake validation (valid 3/4-way meshes + rotated/swapped/duplicate/config rejections)
  3. Fail-closed Part 3 guards when n_ranks > 2 (every Part 3 flag rejected at N > 2, allowed at N = 2)
  4. Multi-peer status slots & LockStep.peer_bytes(f) / peer_byte(f) + round-trip into lsadmit.Admission(n_ranks=3)
  5. hbm-map-trio.json, band-map-trio.json, tools/duo/hbmmap.py --own-ranks 3, and residency.bind_plan overflow check
  6. Canonical 0 -> 1 -> ... -> N - 1 FP32 __fadd_rn reduction reference on adversarial non-associative BF16 triples,
     signed zeros, int8 quantized partials, and N = 2 bit-identity
  7. ctypes ABI structure sizes for Chan2, XRecvNArgs, _UpArgsN, _ArgsN
   python3 -I engine/tests/test_lockstep_nway_cpu.py      ("LOCKSTEP NWAY CPU: ALL PASS")"""
import ctypes
import json
import os
import struct
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..")
REPO = os.path.join(ENG, "..")

# Allow running on CPU-only hosts without PyTorch installed (matching test_owner_nway_cpu.py)
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        _t = types.ModuleType("torch")
        _t.Tensor = type("Tensor", (), {})
        _t.dtype = object
        _t.int8, _t.int32, _t.int64, _t.float32, _t.bfloat16 = 0, 1, 2, 3, 4
        _t.cuda = types.SimpleNamespace(
            CUDAGraph=type("G", (), {"replay": lambda self: None}),
            is_current_stream_capturing=lambda: False,
        )
        sys.modules["torch"] = _t

sys.path.insert(0, ENG)
sys.path.insert(0, os.path.join(REPO, "duo"))

import duolink as DL  # noqa: E402
from k31_engine import lockstep as LS  # noqa: E402
from k31_engine import lsadmit as LA  # noqa: E402
from k31_engine import owner as O  # noqa: E402
from k31_engine import upmany as UM  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)
    if not cond:
        fails.append(name)


def raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


layers = list(range(1, 93))

# ------------------------------------------------------------------------------------ 1. parse_rank / parse_split / build_owners
check("parse_rank accepts A..H and 0..N-1 for N=2,3,8",
      [LS.parse_rank(x, 2) for x in ("A", "B", "0", "1", 0, 1)] == [0, 1, 0, 1, 0, 1]
      and [LS.parse_rank(x, 3) for x in ("A", "B", "C", "0", "1", "2", 2)] == [0, 1, 2, 0, 1, 2, 2]
      and LS.parse_rank("H", 8) == 7 and LS.parse_rank("7", 8) == 7)
check("parse_rank rejects out-of-range, invalid letters, bool, bad n_ranks",
      all(raises(ValueError, LS.parse_rank, bad, nr) for bad, nr in (
          ("C", 2), ("2", 2), (-1, 3), (3, 3), ("D", 3), ("I", 8), ("", 3), ("a", 2), (True, 2), ("A", 1), ("A", 9))))

check("parse_split handles N=2 scalar, N=3 uniform & tuple, N=4 tuple",
      LS.parse_split("", 2) == 0.5 and LS.parse_split(None, 2) == 0.5 and LS.parse_split("0.62", 2) == 0.62
      and LS.parse_split("uniform", 2) == 0.5 and LS.parse_split("uniform:2", 2) == 0.5
      and LS.parse_split("", 3) is None and LS.parse_split(None, 3) is None
      and LS.parse_split("uniform", 3) is None and LS.parse_split("uniform:3", 3) is None
      and LS.parse_split("0.3,0.7", 3) == (0.3, 0.7)
      and LS.parse_split([0.25, 0.5, 0.75], 4) == (0.25, 0.5, 0.75))
check("parse_split rejects scalar for N>2, wrong arity, unordered, out-of-bounds, mismatched uniform:K",
      all(raises(ValueError, LS.parse_split, bad, nr) for bad, nr in (
          (0.5, 3), ("0.5", 3), ("0.3,0.7,0.9", 3), ("0.7,0.3", 3), ("-0.1,0.5", 3), ("0.2,1.1", 3),
          ("uniform:4", 3), ("nan", 2), ("inf", 2))))

ow2 = LS.build_owners(layers, n_ranks=2)
ow3 = LS.build_owners(layers, n_ranks=3)
ow3c = LS.build_owners(layers, split="0.3,0.7", n_ranks=3)
check("build_owners matches N=2 (cffa6e746290ebc9) and N=3 uniform (a94b0bced444fe28) checksums",
      ow2.n_ranks == 2 and f"{ow2.checksum():016x}" == "cffa6e746290ebc9"
      and ow3.n_ranks == 3 and f"{ow3.checksum():016x}" == "a94b0bced444fe28"
      and ow3c.n_ranks == 3 and ow3c.checksum() != ow3.checksum())

# ------------------------------------------------------------------------------------ 2. parse_peers
lp2, p2 = LS.parse_peers("", me=0, n_ranks=2, legacy_peer="10.0.0.2:18900", default_dev="mlx5_0", default_gid=3)
check("parse_peers N=2 legacy K31_LS_PEER backward-compatible",
      not lp2 and p2 == [{"rank": 1, "host": "10.0.0.2", "port": 18900, "dev": "mlx5_0", "gid": 3}])

lp3_loop, p3_loop = LS.parse_peers("loop:3", me=1, n_ranks=3, default_dev="mlx5_0", default_gid=3)
check("parse_peers loop:3 builds canonical ascending peer_ranks [0, 2] for rank B",
      lp3_loop and [p["rank"] for p in p3_loop] == [0, 2])

lp3, p3 = LS.parse_peers("C=10.0.0.3:18902@mlx5_1:5,A=10.0.0.1:18900@mlx5_0", me=1, n_ranks=3,
                         default_dev="mlx5_9", default_gid=7)
check("parse_peers N=3 sorts into canonical ascending rank order and parses @dev[:gid]",
      not lp3 and p3 == [
          {"rank": 0, "host": "10.0.0.1", "port": 18900, "dev": "mlx5_0", "gid": -1},
          {"rank": 2, "host": "10.0.0.3", "port": 18902, "dev": "mlx5_1", "gid": 5},
      ])

lp3n, p3n = LS.parse_peers("2=10.0.0.3:18901,1=10.0.0.2:18900", me=0, n_ranks=3, default_dev="mlx5_0", default_gid=3)
check("parse_peers accepts numeric peer ranks and inherits default dev/gid",
      not lp3n and [p["rank"] for p in p3n] == [1, 2] and p3n[0]["dev"] == "mlx5_0" and p3n[0]["gid"] == 3)

check("parse_peers rejects legacy peer at N>2, wrong peer count, self, duplicate, bad loop:K, bad endpoint",
      all(raises(ValueError, LS.parse_peers, spec, me, nr, leg) for spec, me, nr, leg in (
          ("", 0, 3, "10.0.0.2:18900"),                   # legacy peer not allowed for N=3
          ("B=10.0.0.2:18900", 0, 3, ""),                 # only 1 peer for N=3
          ("B=10.0.0.2:18900,C=10.0.0.3:18901,D=10.0.0.4:18902", 0, 3, ""),   # rank D invalid for N=3
          ("A=10.0.0.1:18900,C=10.0.0.3:18901", 0, 3, ""),  # self listed
          ("B=10.0.0.2:18900,B=10.0.0.3:18901", 0, 3, ""),  # duplicate rank
          ("loop:4", 0, 3, ""),                           # loop rank mismatch
          ("B=10.0.0.2", 0, 2, ""),                       # missing port
          ("B=10.0.0.2:99999", 0, 2, ""),                 # invalid port
          ("B=10.0.0.2:18900@", 0, 2, ""),                # empty @dev
          ("", 0, 2, ""),                                 # both empty
      )))

# ------------------------------------------------------------------------------------ 3. LSK4 rank-permutation handshake
def _mesh_handshakes(n_ranks: int, cks: int, flags: int = 3):
    cfg = (LS.MAGIC_N, 92, 4, 0, 14368, 8, n_ranks, cks, flags)
    sent = {}
    for me in range(n_ranks):
        for r in range(n_ranks):
            if r != me:
                sent[(me, r)] = LS._pack_handshake_n(92, 4, 0, 14368, 8, me, n_ranks, r, 1 + (me & 1), cks, flags)
    return cfg, sent


cfg3, hs3 = _mesh_handshakes(3, ow3.checksum())
ok3 = True
for me in range(3):
    prs = [r for r in range(3) if r != me]
    raws = [hs3[(r, me)] for r in prs]
    lds = LS._validate_handshakes_n(me, 3, cfg3, prs, raws, loop=False)
    ok3 &= (len(lds) == 2)
check("LSK4 valid 3-station full mesh passes on all 3 stations", ok3)

ow4 = LS.build_owners(layers, n_ranks=4)
cfg4, hs4 = _mesh_handshakes(4, ow4.checksum())
ok4 = all(len(LS._validate_handshakes_n(me, 4, cfg4, [r for r in range(4) if r != me],
                                        [hs4[(r, me)] for r in range(4) if r != me])) == 3 for me in range(4))
check("LSK4 valid 4-station full mesh passes on all 4 stations", ok4)

# Loopback handshake
raws_loop = [LS._pack_handshake_n(92, 4, 0, 14368, 8, 0, 3, r, 1, ow3.checksum(), 3) for r in (1, 2)]
check("LSK4 loopback handshake passes",
      LS._validate_handshakes_n(0, 3, cfg3, [1, 2], raws_loop, loop=True) == [1, 1])

# Rejections: rotated peers, swapped expected_peer, duplicate peer, wrong magic/n_ranks/owner_cks/flags
check("LSK4 rejects rotated peer links (B and C swapped)",
      raises(RuntimeError, LS._validate_handshakes_n, 0, 3, cfg3, [1, 2], [hs3[(2, 0)], hs3[(1, 0)]]))
bad_exp = LS._pack_handshake_n(92, 4, 0, 14368, 8, 1, 3, 2, 1, ow3.checksum(), 3)  # B expects C instead of A
check("LSK4 rejects peer expecting wrong rank for us",
      raises(RuntimeError, LS._validate_handshakes_n, 0, 3, cfg3, [1, 2], [bad_exp, hs3[(2, 0)]]))
check("LSK4 rejects duplicate peer rank (B sent on both links)",
      raises(RuntimeError, LS._validate_handshakes_n, 0, 3, cfg3, [1, 2], [hs3[(1, 0)], hs3[(1, 0)]]))
bad_magic = struct.pack(LS._HS_N_FMT, LS.MAGIC, 92, 4, 0, 14368, 8, 1, 3, 0, 1, ow3.checksum(), 3, 0)
bad_nr = LS._pack_handshake_n(92, 4, 0, 14368, 8, 1, 4, 0, 1, ow3.checksum(), 3)
bad_cks = LS._pack_handshake_n(92, 4, 0, 14368, 8, 1, 3, 0, 1, ow3.checksum() ^ 1, 3)
bad_flags = LS._pack_handshake_n(92, 4, 0, 14368, 8, 1, 3, 0, 1, ow3.checksum(), 7)
check("LSK4 rejects wrong magic, n_ranks, owner_cks, and flags",
      all(raises(RuntimeError, LS._validate_handshakes_n, 0, 3, cfg3, [1, 2], [b, hs3[(2, 0)]])
          for b in (bad_magic, bad_nr, bad_cks, bad_flags)))

# 1.7's K31_INPROJ_DIR folder (its manifest's first 64 bits) in the N-way handshake: every station the same folder, or
# none on all; the N > 2 magic is not 1.7's N = 2 "LSK4"
check("N-way handshake magic differs from the N = 2 one (1.7's LSK4 with the inproj folder)", LS.MAGIC_N != LS.MAGIC)
ip = 0x0123456789ABCDEF
hs_ip = {(me, r): LS._pack_handshake_n(92, 4, 0, 14368, 8, me, 3, r, 1, ow3.checksum(), 3, ip)
         for me in range(3) for r in range(3) if r != me}
check("N-way handshake passes when every station loaded the same inproj folder",
      all(len(LS._validate_handshakes_n(me, 3, cfg3, [r for r in range(3) if r != me],
                                        [hs_ip[(r, me)] for r in range(3) if r != me], inproj=ip)) == 2
          for me in range(3)))
check("N-way handshake refuses a peer with another inproj folder, or none where this station has one",
      raises(RuntimeError, LS._validate_handshakes_n, 0, 3, cfg3, [1, 2], [hs_ip[(1, 0)], hs3[(2, 0)]], inproj=ip)
      and raises(RuntimeError, LS._validate_handshakes_n, 0, 3, cfg3, [1, 2], [hs3[(1, 0)], hs3[(2, 0)]], inproj=ip)
      and raises(RuntimeError, LS._validate_handshakes_n, 0, 3, cfg3, [1, 2], [hs_ip[(1, 0)], hs_ip[(2, 0)]]))

# ------------------------------------------------------------------------------------ 4. Part 3 fail-closed guards
clean_env = {"K31_LS_SHARED_HALF": "0", "K31_LS_MANY_HALF": "0", "K31_LS_KDA_HEADS": "0",
             "K31_DSA_CHAIN_HEADS": "0", "K31_LS_VSPLIT": "0", "K31_LS_MLP0": "0", "K31_LS_DRAFT_MLP": "0",
             "K31_PROMPT_ROWS_SPLIT": "0", "K31_LS_DEV2": ""}
LS.check_nway_guards(3, env=clean_env)
LS.check_nway_guards(4, env=clean_env)
LS.check_nway_guards(3, env={**clean_env, "K31_LS_SHARED_HALF": "1", "K31_LS_MANY_HALF": "1",
                             "K31_LS_KDA_HEADS": "1", "K31_DSA_CHAIN_HEADS": "1",
                             "K31_LS_VSPLIT": "1", "K31_LS_MLP0": "1", "K31_LS_DRAFT_MLP": "1",
                             "K31_PROMPT_ROWS_SPLIT": "dsa"})
all_p3 = {"K31_LS_SHARED_HALF": "1", "K31_LS_MANY_HALF": "1", "K31_LS_KDA_HEADS": "1",
          "K31_DSA_CHAIN_HEADS": "1", "K31_LS_VSPLIT": "1", "K31_LS_MLP0": "1", "K31_LS_DRAFT_MLP": "1",
          "K31_PROMPT_ROWS_SPLIT": "1", "K31_LS_DEV2": "mlx5_1"}
LS.check_nway_guards(2, env=all_p3)
guard_cases = [
    ("K31_PROMPT_ROWS_SPLIT", "1"), ("K31_PROMPT_ROWS_SPLIT", "on"), ("K31_PROMPT_ROWS_SPLIT", "kda"),
    ("K31_PROMPT_ROWS_SPLIT", "bogus"), ("K31_LS_DEV2", "mlx5_1"),
]
check("Part 3 guards allow N=2 & all implemented 3A-3E (incl. PROMPT_ROWS_SPLIT=dsa), reject kda/1 & DEV2 for N>2",
      all(raises(RuntimeError, LS.check_nway_guards, 3, {**clean_env, k: v}) for k, v in guard_cases))
# 1.6's price-ordered prompt promotions: refused for N > 2 until measured there; any value at N = 2
LS.check_nway_guards(2, env={**clean_env, "K31_RES_PROMPT_PRICE": "/x/price-prompt-2bit.json"})
LS.check_nway_guards(3, env={**clean_env, "K31_RES_PROMPT_PRICE": "0"})
LS.check_nway_guards(3, env={**clean_env, "K31_RES_PROMPT_PRICE": ""})
check("K31_RES_PROMPT_PRICE (1.6's prompt promotions by price) refused for N > 2, allowed at N = 2 and when off",
      raises(RuntimeError, LS.check_nway_guards, 3, {**clean_env, "K31_RES_PROMPT_PRICE": "/x/price-prompt-2bit.json"}))
# 1.8's copy drafts: measured with two stations; refused for N > 2 (the copies, the segment rows, more than 4 drafts a
# step), allowed at N = 2 and when off (trio's own table 4,3,4,3,2,2,2,2 passes)
copy_on = {"K31_COPY": "1", "K31_DRAFTS_PLAIN": "4", "K31_DRAFTS_SEG": "1", "K31_DRAFTS_BY": "7,3,4,3,2,2,2,2"}
LS.check_nway_guards(2, env={**clean_env, **copy_on})
LS.check_nway_guards(3, env={**clean_env, "K31_COPY": "0", "K31_DRAFTS_PLAIN": "", "K31_DRAFTS_SEG": "0",
                             "K31_DRAFTS_BY": "4,3,4,3,2,2,2,2"})
check("1.8's copy drafts (K31_COPY, K31_DRAFTS_PLAIN, K31_DRAFTS_SEG, a drafts table above 4) refused for N > 2, allowed at "
      "N = 2 and when off",
      all(raises(RuntimeError, LS.check_nway_guards, 3, {**clean_env, k: v}) for k, v in copy_on.items())
      and raises(RuntimeError, LS.check_nway_guards, 4, {**clean_env, "K31_DRAFTS_BY": "5"}))
# the rows by confidence's history rule (K31_DRAFTS_HIST): measured with two stations only; refused for N > 2 when on
LS.check_nway_guards(2, env={**clean_env, **copy_on, "K31_DRAFTS_HIST": "1"})
LS.check_nway_guards(3, env={**clean_env, "K31_DRAFTS_HIST": "0"})
LS.check_nway_guards(3, env={**clean_env, "K31_DRAFTS_HIST": ""})
check("K31_DRAFTS_HIST (8-row steps on confident stretches) refused for N > 2, allowed at N = 2 and when off",
      raises(RuntimeError, LS.check_nway_guards, 3, {**clean_env, "K31_DRAFTS_HIST": "1"}))

# 1.8's prompt landings beside the attention and their cap: measured with two stations; refused for N > 2, allowed at
# N = 2 and when off (unset, empty or 0)
land_on = {"K31_RES_PROMPT_BESIDE": "1", "K31_RES_PROMPT_SUB_LAND": "40"}
LS.check_nway_guards(2, env={**clean_env, **land_on})
LS.check_nway_guards(3, env={**clean_env, "K31_RES_PROMPT_BESIDE": "0", "K31_RES_PROMPT_SUB_LAND": ""})
LS.check_nway_guards(3, env={**clean_env, "K31_RES_PROMPT_SUB_LAND": "0"})
check("1.8's prompt landings beside the attention (K31_RES_PROMPT_BESIDE) and their cap (K31_RES_PROMPT_SUB_LAND) refused "
      "for N > 2, allowed at N = 2 and when off",
      all(raises(RuntimeError, LS.check_nway_guards, 3, {**clean_env, k: v}) for k, v in land_on.items())
      and raises(RuntimeError, LS.check_nway_guards, 4, {**clean_env, "K31_RES_PROMPT_BESIDE": "1"}))

# 1.9's prompt fold: measured with two stations; refused for N > 2, allowed at N = 2 and when off (unset, empty or 0)
LS.check_nway_guards(2, env={**clean_env, "K31_PROMPT_FOLD": "1"})
LS.check_nway_guards(3, env={**clean_env, "K31_PROMPT_FOLD": "0"})
LS.check_nway_guards(3, env={**clean_env, "K31_PROMPT_FOLD": ""})
check("1.9's prompt fold (K31_PROMPT_FOLD) refused for N > 2, allowed at N = 2 and when off",
      raises(RuntimeError, LS.check_nway_guards, 3, {**clean_env, "K31_PROMPT_FOLD": "1"})
      and raises(RuntimeError, LS.check_nway_guards, 4, {**clean_env, "K31_PROMPT_FOLD": "1"}))

# ------------------------------------------------------------------------------------ 5. peer_bytes(f) & lsadmit integration
fake_ls = types.SimpleNamespace(n_peers=2, status=[0] * (12 + 4 * 2))
check("peer_bytes returns None when no peer recorded forward f",
      LS.LockStep.peer_bytes(fake_ls, 42) is None and LS.LockStep.peer_byte(fake_ls, 42) is None)

fake_ls.status[12 + 4 * 0 + (42 & 3)] = ((42 & 0xFFFFFF) << 8) | 0x15
check("peer_bytes returns (b0, None) when only peer 0 recorded forward 42",
      LS.LockStep.peer_bytes(fake_ls, 42) == (0x15, None) and LS.LockStep.peer_byte(fake_ls, 42) == 0x15)

fake_ls.status[12 + 4 * 1 + (42 & 3)] = ((42 & 0xFFFFFF) << 8) | 0x0B
check("peer_bytes returns (b0, b1) when both peers recorded forward 42",
      LS.LockStep.peer_bytes(fake_ls, 42) == (0x15, 0x0B)
      and LS.LockStep.peer_bytes(fake_ls, 46) is None)    # same slot (46 & 3 == 2), stale forward tag!

adm3 = LA.Admission(n_ranks=3)
for n in range(1, 25):
    adm3.receive(n, "add", f"k31c{n}-x")
adm3.report(42)
adm3.heard(42, LS.LockStep.peer_bytes(fake_ls, 42))
applied = adm3.step(44, busy=True)
check("peer_bytes(f) feeds lsadmit.Admission(n_ranks=3).heard() and advances to min(24, 21, 11) = 11",
      len(applied) == 11 and adm3.applied == 11)

# ------------------------------------------------------------------------------------ 6. Trio maps & bind_plan overflow check
hbm_duo = json.load(open(os.path.join(REPO, "engine/profiles/hbm-map-duo.json")))
hbm_trio = json.load(open(os.path.join(REPO, "engine/profiles/hbm-map-trio.json")))
band_trio = json.load(open(os.path.join(REPO, "engine/profiles/band-map-trio.json")))
own_counts3 = np.stack([(ow3.table == u).sum(axis=1) for u in range(3)])
trio_slots = np.array([hbm_trio["layers"][str(L)] for L in layers], dtype=np.int64)
band_slots = np.array([band_trio["layers"][str(L)] for L in layers], dtype=np.int64)
duo_counts_set = set(hbm_duo["layers"].values())
check("hbm-map-trio.json: 9354 rows, discrete subset of duo counts, L91/L92=260, 0 overflows on all 3 ranks",
      hbm_trio["total"] == 9354 and int(trio_slots.sum()) == 9354
      and set(hbm_trio["layers"].values()) <= duo_counts_set
      and hbm_trio["layers"]["91"] == 260 and hbm_trio["layers"]["92"] == 260
      and all(not (trio_slots > own_counts3[u]).any() for u in range(3)))
check("band-map-trio.json: 11170 records, hbm + band <= own_counts on all 92 layers for all 3 ranks",
      band_trio["total"] == 11170 and int(band_slots.sum()) == 11170
      and all(not (trio_slots + band_slots > own_counts3[u]).any() for u in range(3)))

# Test residency.bind_plan with hbm-map-trio.json (passes for A/B/C) and hbm-map-duo.json (raises explicit overflow error)
with tempfile.TemporaryDirectory() as td:
    rng = np.random.default_rng(7)
    order = [rng.permutation(O.E).tolist() for _ in layers]
    rk_path = os.path.join(td, "rank.json")
    json.dump({"layers": {str(L): order[j] for j, L in enumerate(layers)}}, open(rk_path, "w"))
    probe = f"""
import json, sys, types, numpy as np
if 'torch' not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        t = types.ModuleType('torch')
        t.Tensor = type('Tensor', (), {{}})
        t.dtype = object
        t.int32, t.int64, t.float32 = 1, 2, 3
        t.cuda = types.SimpleNamespace(CUDAGraph=type('G', (), {{'replay': lambda self: None}}))
        sys.modules['torch'] = t
sys.path.insert(0, {ENG!r})
import k31_engine.owner as O
import k31_engine.residency as R
R.PLAN_RANK = {rk_path!r}
R._LOG = lambda m: None
layers = list(range(1, 93))
ow3 = O.Owners(layers, n_ranks=3)
order = [json.load(open({rk_path!r}))['layers'][str(L)] for L in layers]
trio = json.load(open({os.path.join(REPO, 'engine/profiles/hbm-map-trio.json')!r}))['layers']
duo = json.load(open({os.path.join(REPO, 'engine/profiles/hbm-map-duo.json')!r}))['layers']
slots_trio = [trio[str(L)] for L in layers]
start_trio = O.plan_start(ow3, order, slots_trio)
for me in (0, 1, 2):
    assert int(start_trio[me].sum()) == 9354
    ns = types.SimpleNamespace(idx=layers, resident=start_trio[me].copy())
    R.Residency.bind_plan(ns, ow3, me, ow3.checksum())
    assert ns.plan_args[2] == me
# Now verify hbm-map-duo.json triggers explicit overflow RuntimeError on layer 91
res_bad = np.zeros((len(layers), O.E), dtype=bool)
for j, L in enumerate(layers):
    res_bad[j, :duo[str(L)]] = True
ns_bad = types.SimpleNamespace(idx=layers, resident=res_bad)
try:
    R.Residency.bind_plan(ns_bad, ow3, 0, ow3.checksum())
except RuntimeError as ex:
    assert 'layer 91' in str(ex) and 'exceeding universe A' in str(ex), str(ex)
else:
    raise AssertionError('expected overflow RuntimeError for hbm-map-duo on N=3')
print('OK')
"""
    p = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=30)
    check("residency.bind_plan accepts hbm-map-trio.json on all 3 ranks and rejects hbm-map-duo.json on layer 91",
          p.returncode == 0 and "OK" in p.stdout, p.stderr[-250:])

# ------------------------------------------------------------------------------------ 7. Canonical 0..N-1 FP32 __fadd_rn reference
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """IEEE-754 float32 -> BF16 uint16 using exact round-to-nearest-even (matching __float2bfloat16_rn)."""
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


def reduce_canonical_bf16(me: int, own_u16: np.ndarray, peers_u16: list) -> np.ndarray:
    """Exact reference of docs/nway-reduction.md and x_reduce_f32 / up_accum_u4:
    strict 0 -> 1 -> ... -> N - 1 FP32 accumulation (initialized from rank 0) + single BF16 round-to-nearest-even."""
    nr = len(peers_u16) + 1
    def get_f32(r):
        if r == me:
            return bf16_u16_to_f32(own_u16)
        p = r if r < me else r - 1
        return bf16_u16_to_f32(peers_u16[p])
    acc = get_f32(0).copy()
    for r in range(1, nr):
        acc = np.float32(acc) + np.float32(get_f32(r))
    return f32_to_bf16_u16(acc)


def reduce_local_first_bf16_intermediate(own_u16: np.ndarray, peers_u16: list) -> np.ndarray:
    """Anti-pattern (local-first + intermediate BF16 rounding) to prove our adversarial triples actually trigger drift."""
    acc = own_u16
    for p in peers_u16:
        acc = f32_to_bf16_u16(bf16_u16_to_f32(acc) + bf16_u16_to_f32(p))
    return acc


# Adversarial BF16 triples: catastrophic cancellation, sub-ULP accumulation, signed zeros
adv_f32 = np.array([
    [16384.0, -16384.0, 1.0],        # (A+B)+C = 1.0, (B+C)+A = 0.0
    [1.0, 2.0 ** -8, 2.0 ** -8],     # FP32 -> 1.0078125; intermediate BF16 -> 1.0!
    [-0.0, -0.0, -0.0],              # signed zero: stays -0.0 (0x8000)
    [-0.0, +0.0, -0.0],              # signed zero: (-0.0 + +0.0) + -0.0 = +0.0 (0x0000)
    [+0.0, -0.0, -0.0],              # signed zero: (+0.0 + -0.0) + -0.0 = +0.0 (0x0000)
    [-1e-4, 1024.0, -1024.0],        # non-associative across magnitudes
], dtype=np.float32)
adv_u16 = [f32_to_bf16_u16(adv_f32[:, r]) for r in range(3)]
outs_adv = [reduce_canonical_bf16(me, adv_u16[me], [adv_u16[r] for r in range(3) if r != me]) for me in range(3)]
naive_adv = [reduce_local_first_bf16_intermediate(adv_u16[me], [adv_u16[r] for r in range(3) if r != me]) for me in range(3)]
check("Adversarial BF16 triples: canonical 0->1->2 gives out_A == out_B == out_C bit-for-bit (and naive drifts)",
      np.array_equal(outs_adv[0], outs_adv[1]) and np.array_equal(outs_adv[0], outs_adv[2])
      and bf16_u16_to_f32(outs_adv[0])[0] == 1.0
      and bf16_u16_to_f32(outs_adv[0])[1] == np.float32(1.0 + 2.0 ** -7)
      and int(outs_adv[0][2]) == 0x8000 and int(outs_adv[0][3]) == 0x0000
      and not (np.array_equal(naive_adv[0], naive_adv[1]) and np.array_equal(naive_adv[0], outs_adv[0])))

# Random stress test for N=3 (10,000 triples) and N=4 (5,000 quads)
rng = np.random.default_rng(1234)
for nr, count in ((3, 10000), (4, 5000)):
    vals = [f32_to_bf16_u16((rng.standard_normal(count) * (2.0 ** rng.integers(-6, 8, size=count))).astype(np.float32))
            for _ in range(nr)]
    outs = [reduce_canonical_bf16(me, vals[me], [vals[r] for r in range(nr) if r != me]) for me in range(nr)]
    check(f"Random stress N={nr} ({count} vectors): all {nr} stations bit-identical",
          all(np.array_equal(outs[0], outs[u]) for u in range(1, nr)))

# N=2 bit-identity (including signed zeros)
v0_2 = f32_to_bf16_u16(np.concatenate([rng.standard_normal(2000).astype(np.float32),
                                       np.array([-0.0, -0.0, +0.0, +0.0], dtype=np.float32)]))
v1_2 = f32_to_bf16_u16(np.concatenate([rng.standard_normal(2000).astype(np.float32),
                                       np.array([-0.0, +0.0, -0.0, +0.0], dtype=np.float32)]))
ref_2 = f32_to_bf16_u16(bf16_u16_to_f32(v0_2) + bf16_u16_to_f32(v1_2))
o2_0 = reduce_canonical_bf16(0, v0_2, [v1_2])
o2_1 = reduce_canonical_bf16(1, v1_2, [v0_2])
check("N=2 bit-identity: canonical reduction equals bf16(f32(v0) + f32(v1)) bit-for-bit including signed zeros",
      np.array_equal(o2_0, ref_2) and np.array_equal(o2_1, ref_2)
      and int(o2_0[-4]) == 0x8000 and int(o2_0[-3]) == 0x0000)

# ------------------------------------------------------------------------------------ 8. ctypes struct sizes
check("ctypes ABI struct sizes match C++/CUDA layouts (Chan2=248, XRecvNArgs=208, GatherArgsN=200, _UpArgsN=272, _ArgsN=224)",
      ctypes.sizeof(DL.Chan2) == 248 and ctypes.sizeof(DL.XRecvNArgs) == 208 and ctypes.sizeof(DL.GatherArgsN) == 200
      and ctypes.sizeof(LS._UpArgsN) == 272 and ctypes.sizeof(UM._ArgsN) == 224,
      f"got ({ctypes.sizeof(DL.Chan2)}, {ctypes.sizeof(DL.XRecvNArgs)}, {ctypes.sizeof(DL.GatherArgsN)}, "
      f"{ctypes.sizeof(LS._UpArgsN)}, {ctypes.sizeof(UM._ArgsN)})")

print("LOCKSTEP NWAY CPU: " + ("ALL PASS" if not fails else f"FAILED ({len(fails)}: {', '.join(fails)})"), flush=True)
sys.exit(1 if fails else 0)
