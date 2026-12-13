"""K31_DRAFT_KV_HOST (k31_engine/draftkv.py) on vLLM's own planning and allocation code, CPU only (the image's vLLM; no
GPU, no model): Kimi K3.1's KV cache specs as the engine's start-up hands them over (24 DSA layers: FP8 latents of 576
B and index keys of 132 B a token; 69 KDA states of 6,807,552 B in align mode with one speculative block; the DSpark
drafter's 5 layers as full attention, 16 KV heads of 64 in BF16, K31_DRAFT_FULL_KV's form), blocks of 16,384 tokens.

  1. vLLM alone reproduces the served engine's numbers: one group of the 48 DSA layers and the drafter's 5, one of the
     69 KDA states; 613,941,248 B of pages a block; 20 GiB hold 34 blocks; 19 blocks a 262,144-token request (16 + 3),
     "469,099 tokens" (the 1.1 panel's engine log line); a 1M request does not fit (68 blocks).
  2. With the patch: the drafter's layers in the DSA layers' group (the same block table), the KDA states in 2 groups
     (35 and 34: 6 blocks a conversation); a block is the DSA pages alone (278,396,928 B, up to vLLM's alignment);
     20 GiB hold 77 blocks, a 1M request takes 64 + 6 (fits, beside the null block); 262,144 tokens: 3.5x.
     The GPU tensors name no drafter layer; the config carries the drafter's host layout (5 layers, 67,108,864 B a
     page, 335,544,320 B a row, the config's block count). K31_DRAFT_KV_HOST_KDA=vllm keeps vLLM's 3 KDA groups.
  3. k31.sh's kv_layout gives the planner's numbers (block tokens, blocks, KDA blocks, the fit, the host bytes) for
     the formats it knows (fp8 here; the planner's block bytes up to its alignment padding).
  4. allocate_kv_cache (patched, a CPU buffer standing in for the pinned host region): every layer gets a view; the
     drafter's views have the shapes and dtypes the unpatched allocation gives them, a block stride of 335,544,320 B,
     and block b of drafter layer l starts at b x 335,544,320 + l x 67,108,864 in the host region; the DSA and KDA
     views are those of the unpatched allocation of the stripped groups.
  python3 engine/tests/test_draftkv_cpu.py      (duo/run_cpu_tests.sh runs it in the image)"""
import importlib
import math
import os
import subprocess
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

FAIL = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAIL.append(what)


try:
    import vllm.v1.core.kv_cache_planning as P
    import vllm.v1.worker.utils as WU
    from vllm.v1.kv_cache_interface import (FullAttentionSpec, MambaSpec, MLAAttentionSpec, UniformTypeKVCacheSpecs)
    from vllm.v1.kv_cache_layout import KVCacheLayout
except Exception as ex:                               # noqa: BLE001
    print(f"DRAFTKV CPU: SKIPPED (no vLLM here: {type(ex).__name__}: {ex})")
    sys.exit(0)

BS, GIB = 16384, 1 << 30
STATE = 7 * 36864 * 2 + 96 * 128 * 128 * 4
LAYOUT = KVCacheLayout.BLHNC


def specs(draft=True, kda_spec=1, ddtype=torch.bfloat16):
    s = {}
    for i in range(24):
        L = 4 * (i + 1)
        s[f"model.layers.{L}.self_attn.attn"] = MLAAttentionSpec(block_size=BS, num_kv_heads=1, head_size=576,
                                                                 dtype=torch.uint8, cache_dtype_str="fp8")
        s[f"model.layers.{L}.self_attn.indexer.k_cache"] = MLAAttentionSpec(block_size=BS, num_kv_heads=1,
                                                                            head_size=132, dtype=torch.uint8,
                                                                            cache_dtype_str="fp8_idx")
    for i in range(69):
        s[f"model.layers.{i}.self_attn.kda"] = MambaSpec(block_size=BS, shapes=((7, 36864), (96, 128, 128)),
                                                         dtypes=(torch.bfloat16, torch.float32),
                                                         mamba_cache_mode="align", num_speculative_blocks=kda_spec)
    if draft:
        for i in range(5):
            s[f"draft.layers.{i}.self_attn.attn"] = FullAttentionSpec(block_size=BS, num_kv_heads=16, head_size=64,
                                                                       dtype=ddtype)
    return s


def cfg(maxlen):
    return NS(cache_config=NS(get_resolved_kv_cache_layout=lambda: LAYOUT, mamba_cache_mode="align", block_size=BS,
                              enable_prefix_caching=True, prefix_cache_retention_interval=None,
                              num_gpu_blocks_override=None),
              scheduler_config=NS(disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=8192),
              attention_config=NS(hisparse_config=None), model_config=NS(max_model_len=maxlen),
              parallel_config=NS(decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                 tensor_parallel_size=1),
              speculative_config=None, kv_transfer_config=None, max_in_flight_tokens=8192)


def per_request(groups, c):
    n = 0
    for g in groups:
        s = g.kv_cache_spec
        n += math.ceil(s.max_memory_usage_bytes(c) / s.page_size_bytes)
    return n


def plan(maxlen, kv, draft=True, ddtype=torch.bfloat16):
    c = cfg(maxlen)
    g = P.get_kv_cache_groups(c, specs(draft, ddtype=ddtype))
    bpb = P._get_kv_cache_bytes_per_block(g, LAYOUT)
    conf = P.get_kv_cache_config_from_groups(c, g, (kv // bpb) * bpb)
    return c, g, bpb, conf


def kind(g):
    sp = g.kv_cache_spec.kv_cache_specs if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs) else \
        {n: g.kv_cache_spec for n in g.layer_names}
    return "kda" if all(isinstance(x, MambaSpec) for x in sp.values()) else "attn"


# ---- 1. vLLM alone
c, g0, bpb0, conf0 = plan(262144, 20 * GIB)
attn0 = [x for x in g0 if kind(x) == "attn"]
check(len(g0) == 2 and len(attn0) == 1 and len(attn0[0].layer_names) == 53
      and sum(len(x.layer_names) for x in g0 if kind(x) == "kda") == 69,
      f"vLLM alone: {len(g0)} groups (the DSA layers with the drafter's 53, the 69 KDA states in one)")
check(613941248 <= bpb0 < 613941248 + (1 << 20) and conf0.num_blocks == 34,
      f"vLLM alone: {bpb0:,} B a block (613,941,248 of pages), 20 GiB = {conf0.num_blocks} blocks (34)")
pr0 = per_request(g0, c)
check(pr0 == 19 and int(conf0.num_blocks / pr0 * 262144) == 469099,
      f"vLLM alone: {pr0} blocks a 262,144-token request, {int(conf0.num_blocks / pr0 * 262144):,} tokens (the engine "
      "log's 469,099)")
c1 = cfg(1048576)
check(per_request(g0, c1) == 67 and per_request(g0, c1) > conf0.num_blocks - 1,
      f"vLLM alone: a 1M request takes {per_request(g0, c1)} blocks (64 + 3) of 34: does not fit")
# KV_DRAFT=fp8 (the speculative config's kv_cache_dtype fp8): the drafter's pages halve and vLLM's own grouping
# needs 2 KDA groups once 69 states no longer fit in a block
_, g0f, bpb0f, conf0f = plan(262144, 20 * GIB, ddtype=torch.uint8)
pr0f = per_request(g0f, c)
check(446169088 <= bpb0f < 446169088 + (1 << 20) and conf0f.num_blocks == 48 and pr0f == 22
      and sorted(len(x.layer_names) for x in g0f if kind(x) == "kda") == [34, 35],
      f"KV_DRAFT=fp8, vLLM alone: {bpb0f:,} B a block, 20 GiB = {conf0f.num_blocks} blocks, KDA in 2 groups, "
      f"{pr0f} blocks a 262,144-token request (16 + 6): {conf0f.num_blocks / pr0f:.2f}x (BF16 drafter 1.79x)")
small = 3                                              # (section 4's reference: the unpatched allocation of 3 blocks)
conf_o = P.get_kv_cache_config_from_groups(c, g0, small * bpb0)
kv0 = WU.allocate_kv_cache(conf_o, torch.device("cpu"), LAYOUT, None)

# ---- 2. with the patch
os.environ["K31_DRAFT_KV_HOST"] = "1"
os.environ.pop("K31_DRAFT_KV_HOST_KDA", None)
from k31_engine import draftkv  # noqa: E402
importlib.reload(draftkv)
draftkv.patch_planning(P)
draftkv.patch_worker(WU)
c, g1, bpb1, conf1 = plan(262144, 20 * GIB)
attn1 = [x for x in g1 if kind(x) == "attn"]
kda1 = [x for x in g1 if kind(x) == "kda"]
check(len(attn1) == 1 and len(attn1[0].layer_names) == 53
      and sorted(attn1[0].layer_names) == sorted(attn0[0].layer_names),
      "patched: the drafter's 5 layers in the DSA layers' group (one block table, as before)")
check(sorted(len(x.layer_names) for x in kda1) == [34, 35],
      f"patched: the KDA states in {len(kda1)} groups of {sorted(len(x.layer_names) for x in kda1)} (35 and 34)")
check(278396928 <= bpb1 < 278396928 + (1 << 20) and conf1.num_blocks == 77,
      f"patched: {bpb1:,} B a block (278,396,928 of DSA pages), 20 GiB = {conf1.num_blocks} blocks (77)")
pr1 = per_request(g1, c)
check(pr1 == 22, f"patched: {pr1} blocks a 262,144-token request (16 + 6); concurrency {conf1.num_blocks / pr1:.2f}x "
      f"(vLLM alone {conf0.num_blocks / pr0:.2f}x)")
pr1m = per_request(g1, cfg(1048576))
check(pr1m == 70 and pr1m <= conf1.num_blocks - 1, f"patched: a 1M request takes {pr1m} blocks (64 + 6) of 77: fits")
names = [t for x in conf1.kv_cache_tensors for t in x.layers]
check(not any(n.startswith("draft.") for n in names) and len(names) == 48 + 69,
      f"patched: the GPU tensors name {len(names)} layers, none of the drafter's")
h = getattr(conf1, draftkv.ATTR, None)
check(h is not None and len(h["layers"]) == 5 and h["page"] == 67108864 and h["row"] == 335544320
      and h["blocks"] == conf1.num_blocks, f"patched: the drafter's host layout {h and {k: h[k] for k in ('page', 'row', 'blocks')}}")
check(any(n.startswith("draft.") for x in conf1.kv_cache_groups for n in x.layer_names),
      "patched: the config's groups still hold the drafter's layers (the manager and the runner see them)")
# no drafter: the KDA states still in the fewest groups (k31.sh counts so)
_, g2, bpb2, _ = plan(262144, 20 * GIB, draft=False)
check(sorted(len(x.layer_names) for x in g2 if kind(x) == "kda") == [34, 35] and bpb2 == bpb1,
      "patched, no drafter: the KDA states in 2 groups, the same block")
# K31_DRAFT_KV_HOST_KDA=vllm: vLLM's own count
draftkv.KDA = "vllm"
_, g3, _, conf3 = plan(262144, 20 * GIB)
check(sorted(len(x.layer_names) for x in g3 if kind(x) == "kda") == [23, 23, 23] and per_request(g3, c) == 25,
      "K31_DRAFT_KV_HOST_KDA=vllm: vLLM's 3 KDA groups of 23 (9 blocks a conversation: 25 a 262,144-token request)")
draftkv.KDA = "min"

_, g1f, bpb1f, conf1f = plan(262144, 20 * GIB, ddtype=torch.uint8)
hf = getattr(conf1f, draftkv.ATTR, None)
check(bpb1f == bpb1 and conf1f.num_blocks == 77 and hf is not None and hf["page"] == 33554432
      and hf["row"] == 167772160,
      f"KV_DRAFT=fp8 with the patch: the GPU block as BF16's ({bpb1f:,} B, 77 blocks), the host row halves "
      f"({hf and hf['row']:,} B)")

# ---- 3. k31.sh's kv_layout against the planner
k31 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "k31.sh")
src = open(k31).read()
py = src.split("<<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]
for kv, host, want in ((20 * GIB, "1", (conf1.num_blocks, 6)), (20 * GIB, "0", (conf0.num_blocks, 3)),
                       (22 * GIB, "1", None), (16 * GIB, "1", None)):
    out = subprocess.run([sys.executable, "-I", "-", str(kv), "fp8", host, "1", "bf16"], input=py, capture_output=True,
                         text=True).stdout.split()
    bt, row, nb, kda, fit, dh = (int(x) for x in out)
    if want is not None:
        okr = (row == 278396928 if host == "1" else row == 613941248)
        check(bt == 16384 and okr and nb == want[0] and kda == want[1] and fit == (nb - 1 - kda) * bt
              and dh == (nb * bt * 20480 if host == "1" else 0),
              f"k31.sh kv_layout {kv >> 30} GiB, host {host}: {bt} tokens a block, {row:,} B, {nb} blocks, {kda} KDA "
              f"blocks, fit {fit:,} tokens, host {dh / GIB:.2f} GiB (the planner: {want[0]} blocks)")
    else:
        c2 = NS(**vars(cfg(262144)))
        bpbk = P._get_kv_cache_bytes_per_block(P.get_kv_cache_groups(c2, specs()), LAYOUT)
        check(nb == kv // bpbk, f"k31.sh kv_layout {kv >> 30} GiB, host {host}: {nb} blocks (the planner {kv // bpbk}); "
              f"fit {fit:,} tokens ({'>= 1M' if fit >= 1048576 else '< 1M'})")

for host, want_nb, want_row, want_kda in (("0", conf0f.num_blocks, 446169088, 6), ("1", conf1f.num_blocks, 278396928, 6)):
    out = subprocess.run([sys.executable, "-I", "-", str(20 * GIB), "fp8", host, "1", "fp8"], input=py,
                         capture_output=True, text=True).stdout.split()
    bt, row, nb, kda, fit, dh = (int(x) for x in out)
    check(nb == want_nb and row == want_row and kda == want_kda and dh == (nb * bt * 10240 if host == "1" else 0),
          f"k31.sh kv_layout KV_DRAFT=fp8, host {host}: {nb} blocks of {row:,} B, {kda} KDA blocks, host "
          f"{dh / GIB:.2f} GiB (the planner: {want_nb} blocks)")

# ---- 4. allocation: the views (a CPU buffer in place of the pinned region)
_reg = {}


def fake_host(n):
    t = torch.zeros(n, dtype=torch.int8)
    _reg["t"] = t
    return None, t, t


draftkv._host_buffer = fake_host
draftkv._S["region"] = None
c = cfg(262144)
conf_s = P.get_kv_cache_config_from_groups(c, g1, small * bpb1)
kv1 = WU.allocate_kv_cache(conf_s, torch.device("cpu"), LAYOUT, None)
dn = sorted(n for n in kv1 if n.startswith("draft."))
check(set(kv1) == set(kv0) and len(dn) == 5, f"allocation: {len(kv1)} views, the same layers as unpatched (5 drafter)")
same = all(kv1[n].shape == kv0[n].shape and kv1[n].dtype == kv0[n].dtype for n in kv1)
check(same, "allocation: every view has the unpatched shape and dtype")
host = _reg["t"]
check(host.numel() == small * 335544320 and all(kv1[n].stride(0) * kv1[n].element_size() == 335544320 for n in dn)
      and all(kv0[n].stride(0) * kv0[n].element_size() == bpb0 for n in dn),
      f"allocation: the host region {host.numel():,} B; the drafter's block stride 335,544,320 B (was {bpb0:,})")
okw = True
for li, n in enumerate(sorted(dn, key=lambda x: int(x.split(".")[2]))):
    for b in range(small):
        v = kv1[n][b]
        base = v.data_ptr() - host.data_ptr()
        okw &= base == b * 335544320 + li * 67108864
        v.view(torch.uint8).reshape(-1)[:4] = torch.tensor([b + 1, li + 1, 7, 9], dtype=torch.uint8)
        okw &= bool((host[base:base + 4].view(torch.uint8) == torch.tensor([b + 1, li + 1, 7, 9], dtype=torch.uint8)).all())
check(okw, "allocation: block b of drafter layer l starts at b x 335,544,320 + l x 67,108,864 of the host region "
      "(written through the view, read in the region)")
check(all(kv1[n].stride(0) * kv1[n].element_size() == bpb1 for n in kv1 if ".self_attn.attn" in n and n.startswith("model.")),
      f"allocation: the DSA views' block stride is the patched block ({bpb1:,} B)")
# the KV store in host memory (K31_KV_HOST=1, derpk31pro): the drafter's tensor listed after the allocation, so vLLM's
# offload worker (its loop over the config's tensors, as in simple_kv_offload/worker.py) finds two block-strided
# regions: the GPU pool's block and the drafter's host row
os.environ["K31_KV_HOST"] = "1"
draftkv._S["region"] = None
conf_k = P.get_kv_cache_config_from_groups(c, g1, small * bpb1)
n0 = len(conf_k.kv_cache_tensors)
kvk = WU.allocate_kv_cache(conf_k, torch.device("cpu"), LAYOUT, None)
regions, seen = [], set()
for t in conf_k.kv_cache_tensors:
    name = next((n for n in t.layers if n in kvk), None)
    span = small * t.block_stride
    raw = torch.empty(0, dtype=torch.int8).set_(kvk[name].untyped_storage())
    for r in raw[0:span].view(-1, small, t.block_stride):
        if r.data_ptr() not in seen:
            seen.add(r.data_ptr())
            regions.append(r.shape[1])
check(len(conf_k.kv_cache_tensors) == n0 + 1 and sorted(regions) == sorted([bpb1, 335544320]),
      f"K31_KV_HOST=1: the drafter's tensor listed after the allocation; the store's regions: {sorted(regions)} B a block")
os.environ.pop("K31_KV_HOST")
print(f"DRAFTKV CPU: {'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILED'}")
sys.exit(1 if FAIL else 0)
