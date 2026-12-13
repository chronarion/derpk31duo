"""K31_DRAFT_KV_HOST=1 (k31.sh: on with CONTEXT=1M; docs/long-context.md): the DSpark drafter's keys and values in
pinned host memory, read and written in place by the GPU over C2C, instead of in GPU memory beside the model's own.

Why. The drafter's five attention layers (16 KV heads of 64, BF16 keys and values) are handed to vLLM's KV manager as
full attention (K31_DRAFT_FULL_KV=1, hook.py: prefix-cache hits stay fine-grained), so each 16,384-token block of the
packed KV cache also holds their pages: 20,480 of a token's 37,472 bytes at FP8 (the DSA layers' latents and index keys
are the other 16,992), although the drafter's attention reads only its last 2,048 tokens (draftatt.py). Moved out, a
block holds the DSA pages alone: 2.2 times the tokens in the same GPU memory. The drafter's results do not change (the
same bytes, read from another place), so neither do its drafts, and the model's own numbers are not touched at all.

What changes. Nothing in the KV manager: the drafter's layers stay in the group of the MLA layers (the same block ids,
block table and prefix-cache hits as with K31_DRAFT_FULL_KV alone).
  planning (vllm.v1.core.kv_cache_planning, the engine core):
    get_kv_cache_groups              the model's layers are grouped without the drafter's, so the block's row and the
                                     KDA state groups are sized by the DSA pages alone; the KDA states then go into as
                                     few groups as fit in that row (K31_DRAFT_KV_HOST_KDA=min, the default; =vllm keeps
                                     vLLM's count: 3 groups of 23 states where 2 of 35 and 34 fit, 9 blocks a
                                     conversation instead of 6); then the drafter's layers join the MLA layers' group
    _get_kv_cache_bytes_per_block    a block's bytes without the drafter's pages (the GPU pool's block)
    get_kv_cache_config_from_groups  the GPU tensors for the model's layers only; the drafter's layout (its layers, page,
                                     row) rides on the config as `k31_draft_host` (and in this module)
  allocation (vllm.v1.worker.utils.allocate_kv_cache, the worker): the GPU pool as vLLM builds it, then one host region
    of blocks x the drafter's row (anonymous mmap, cudaHostRegister'ed mapped, as K31_EMBED_HOST's table), viewed as
    device tensors by vLLM's own create_kv_cache_views: the drafter's kernels get tensors of the same shapes as before,
    with a smaller block stride. vLLM's copies of partial blocks (prefix hits) copy these views too (they are in the
    runner's kv_caches). With the KV store in host memory on (K31_KV_HOST=1, derpk31pro), the drafter's tensor is
    listed in the config after the allocation, so the store keeps each block's drafter row beside its GPU row.
One line at start-up: the GPU block, the blocks, the host region and how long pinning took.

The rest of this file's functions are pure (CPU tests: tests/test_draftkv_cpu.py)."""
import dataclasses
import math
import mmap
import os
import sys
import time

ON = os.environ.get("K31_DRAFT_KV_HOST", "0") == "1"
KDA = (os.environ.get("K31_DRAFT_KV_HOST_KDA", "min") or "min").strip()
ATTR = "k31_draft_host"
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"host": None, "region": None, "said": set()}


def is_draft(spec) -> bool:
    """A drafter's layer: the model's own layers are MLA (latents and index keys) and KDA (Mamba states), so any other
    attention layer belongs to the drafter (as vLLM's gqa_draft.py decides)."""
    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec
    return bool(getattr(spec, "is_draft", False)) or (isinstance(spec, AttentionSpec)
                                                       and not isinstance(spec, MLAAttentionSpec))


def _layer_spec(group, name):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    s = group.kv_cache_spec
    return s.kv_cache_specs[name] if isinstance(s, UniformTypeKVCacheSpecs) else s


def _regroup(group, names, specs):
    """The group with only `names` (in order), its spec rebuilt from `specs` (name -> per-layer spec)."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    s = group.kv_cache_spec
    if isinstance(s, UniformTypeKVCacheSpecs):        # (a group of one spec keeps it)
        s = UniformTypeKVCacheSpecs.from_specs({n: specs[n] for n in names})
        if s is None:
            raise RuntimeError(f"K31_DRAFT_KV_HOST: layers {names[:3]}... are not of one type")
    return dataclasses.replace(group, layer_names=list(names), kv_cache_spec=s)


def strip(groups):
    """The groups without the drafter's layers (a group of drafter layers only is left out)."""
    out = []
    for g in groups:
        specs = {n: _layer_spec(g, n) for n in g.layer_names}
        keep = [n for n in g.layer_names if not is_draft(specs[n])]
        if len(keep) == len(g.layer_names):
            out.append(g)
        elif keep:
            out.append(_regroup(g, keep, specs))
    return out


def draft_layers(groups) -> list:
    """[(name, spec)] of the drafter's layers in these groups, in group order."""
    return [(n, _layer_spec(g, n)) for g in groups for n in g.layer_names if is_draft(_layer_spec(g, n))]


def _group_bytes(group) -> int:
    return sum(_layer_spec(group, n).page_size_bytes for n in group.layer_names)


def _is_state_group(group) -> bool:
    from vllm.v1.kv_cache_interface import MambaSpec
    return all(isinstance(_layer_spec(group, n), MambaSpec) for n in group.layer_names)


def fewest_state_groups(groups):
    """vLLM splits the KDA states into at least as many groups as the DSA pattern repeats (24 layers: 3 groups for 69
    states) even where fewer fit in a block's row. Each group holds 3 blocks a conversation (align mode: 2 + 1
    speculative), so the count is the conversation's fixed cost: the states in as few groups as fit in the widest
    other group's row, in vLLM's interleaved order (layer j of the merged list into group j % n)."""
    states = [g for g in groups if _is_state_group(g)]
    if len(states) <= 1:
        return groups
    others = [g for g in groups if not _is_state_group(g)]
    if not others:
        return groups
    pages = {_layer_spec(g, n).page_size_bytes for g in states for n in g.layer_names}
    if len(pages) != 1:
        return groups
    page = pages.pop()
    anchor = max(_group_bytes(g) for g in others)
    total = sum(len(g.layer_names) for g in states)
    per = max(anchor // page, 1)
    n = math.ceil(total / per)
    if n >= len(states):
        return groups
    k = len(states)                                    # vLLM's order: its group i took layers i, i + k, i + 2k, ...
    merged = [states[j % k].layer_names[j // k] for j in range(total)
              if j // k < len(states[j % k].layer_names)]
    if len(merged) != total:                           # (uneven groups: keep each group's order, concatenated)
        merged = [x for g in states for x in g.layer_names]
    specs = {x: _layer_spec(g, x) for g in states for x in g.layer_names}
    new = [_regroup(states[0], merged[i::n], specs) for i in range(n)]
    out, done = [], False
    for g in groups:
        if _is_state_group(g):
            if not done:
                out.extend(new)
                done = True
        else:
            out.append(g)
    return out


def with_draft(groups, draft: dict):
    """The drafter's layers (name -> spec) added to the group that holds the MLA layers, as K31_DRAFT_FULL_KV's
    grouping has them (one block table for both)."""
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, UniformTypeKVCacheSpecs
    for i, g in enumerate(groups):
        specs = {n: _layer_spec(g, n) for n in g.layer_names}
        if not any(isinstance(s, MLAAttentionSpec) for s in specs.values()):
            continue
        both = {**specs, **draft}
        u = UniformTypeKVCacheSpecs.from_specs(both)
        if u is None:
            raise RuntimeError("K31_DRAFT_KV_HOST=1: the drafter's layers cannot share the MLA layers' group (block "
                               f"sizes {sorted({s.block_size for s in both.values()})}, kinds "
                               f"{sorted({type(s).__name__ for s in both.values()})}); it needs K31_DRAFT_FULL_KV=1")
        out = list(groups)
        out[i] = dataclasses.replace(g, layer_names=list(g.layer_names) + list(draft), kv_cache_spec=u)
        return out
    raise RuntimeError("K31_DRAFT_KV_HOST=1: no KV cache group holds the MLA layers")


def plan_groups(orig, vllm_config, kv_cache_spec: dict):
    """get_kv_cache_groups with the drafter's pages out of the block (see the module's docstring)."""
    draft = {n: s for n, s in kv_cache_spec.items() if is_draft(s)}
    target = {n: s for n, s in kv_cache_spec.items() if n not in draft}
    groups = orig(vllm_config, target)
    kv_cache_spec.update(target)                       # (vLLM may unify the specs it was given in place)
    if KDA == "min":                                   # (also without a drafter: k31.sh's kv_layout counts so)
        groups = fewest_state_groups(groups)
    elif KDA != "vllm":
        raise RuntimeError(f"K31_DRAFT_KV_HOST_KDA={KDA!r}: min (the default) or vllm")
    return with_draft(groups, draft) if draft else groups


def host_layout(groups, num_blocks: int) -> dict | None:
    """The drafter's host region for these groups: its layers, their (one) spec's page, the row of all of them."""
    d = draft_layers(groups)
    if not d:
        return None
    pages = {s.page_size_bytes for _, s in d}
    if len(pages) != 1:
        raise RuntimeError(f"K31_DRAFT_KV_HOST=1: the drafter's layers have different page sizes {sorted(pages)}")
    page = pages.pop()
    return {"layers": [n for n, _ in d], "page": page, "row": page * len(d), "blocks": int(num_blocks),
            "bytes": page * len(d) * int(num_blocks)}


# ---------------------------------------------------------------------------------------------------------------------
# patches
# ---------------------------------------------------------------------------------------------------------------------
def patch_planning(module) -> None:
    if getattr(module, "_k31_draftkv", False):
        return
    og, ob, oc = module.get_kv_cache_groups, module._get_kv_cache_bytes_per_block, module.get_kv_cache_config_from_groups

    def get_kv_cache_groups(vllm_config, kv_cache_spec):
        return plan_groups(og, vllm_config, kv_cache_spec)

    def _get_kv_cache_bytes_per_block(kv_cache_groups, layout):
        return ob(strip(kv_cache_groups), layout)

    def get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, available_memory):
        lay = draft_layers(kv_cache_groups)
        if not lay:
            return oc(vllm_config, kv_cache_groups, available_memory)
        cfg = oc(vllm_config, strip(kv_cache_groups), available_memory)
        cfg.kv_cache_groups = list(kv_cache_groups)    # (the manager and the runner see the drafter's layers)
        info = host_layout(kv_cache_groups, cfg.num_blocks)
        setattr(cfg, ATTR, info)
        _S["host"] = info
        return cfg

    module.get_kv_cache_groups = get_kv_cache_groups
    module._get_kv_cache_bytes_per_block = _get_kv_cache_bytes_per_block
    module.get_kv_cache_config_from_groups = get_kv_cache_config_from_groups
    module._k31_draftkv = True


def _host_buffer(n: int):
    """n bytes of pinned host memory (anonymous mmap, registered mapped) as an int8 device tensor."""
    import torch
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    buf = mmap.mmap(-1, n)
    t = torch.frombuffer(buf, dtype=torch.int8)
    rc = int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), n, 0x3))   # portable | mapped
    if rc != 0:
        raise RuntimeError(f"K31_DRAFT_KV_HOST: could not pin {n / 2**30:.2f} GiB of host memory (cudaHostRegister "
                           f"{rc}); the engine's memory limit (k31.sh MEM_LIMIT) must leave room for it")
    return buf, t, get_accelerator_view_from_cpu_tensor(t)


def patch_worker(module) -> None:
    if getattr(module, "_k31_draftkv", False):
        return
    orig = module.allocate_kv_cache

    def allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes=None):
        kv = orig(kv_cache_config, device, layout, kernel_block_sizes)
        info = getattr(kv_cache_config, ATTR, None) or _S["host"]
        if not info:
            return kv
        from vllm.v1.kv_cache_interface import KVCacheTensor, create_kv_cache_views
        names, nb = info["layers"], kv_cache_config.num_blocks
        gid, group = next((i, g) for i, g in enumerate(kv_cache_config.kv_cache_groups) if names[0] in g.layer_names)
        spec = _layer_spec(group, names[0])
        row = info["page"] * len(names)
        t0 = time.time()
        if _S["region"] is not None and _S["region"][3] == nb * row:
            buf, t, view, _ = _S["region"]                 # (a second allocation in one process: the same region)
        else:
            buf, t, view = _host_buffer(nb * row)
            _S["region"] = (buf, t, view, nb * row)
        tensor = KVCacheTensor(size=nb * row, layers=list(names), layer_stride=info["page"], block_stride=row, offset=0)
        kbs = kernel_block_sizes[gid] if kernel_block_sizes is not None and gid < len(kernel_block_sizes) else None
        views = create_kv_cache_views(view, spec, nb, layout, tensor, kernel_block_size=kbs)
        kv.update(zip(names, views))
        if os.environ.get("K31_KV_HOST", "0") == "1" and \
                not any(x.layers == tensor.layers for x in kv_cache_config.kv_cache_tensors):
            # the KV store in host memory (kvtier.py, vLLM's offload connector) registers its regions from the config's
            # tensors after this allocation: with this one listed too, it stores and loads a block's drafter row beside
            # its GPU row (a returning conversation finds its drafter's window again)
            kv_cache_config.kv_cache_tensors.append(tensor)
        gpu_row = next((x.block_stride for x in kv_cache_config.kv_cache_tensors), 0)
        if "line" not in _S["said"]:
            _S["said"].add("line")
            _LOG(f"K31_DRAFT_KV_HOST: the drafter's keys and values ({len(names)} layers, {info['page']:,} B a layer and "
                 f"block) in host memory: {nb} blocks x {row:,} B = {nb * row / 2**30:.2f} GiB, pinned in "
                 f"{time.time() - t0:.1f} s; a block on the GPU {gpu_row:,} B ({gpu_row / 2**20:.1f} MiB), "
                 f"{nb} blocks = {nb * gpu_row / 2**30:.2f} GiB; KDA state groups: "
                 f"{sum(1 for g in kv_cache_config.kv_cache_groups if _is_state_group(g))}")
        return kv

    module.allocate_kv_cache = allocate_kv_cache
    module._k31_draftkv = True
    gu = sys.modules.get("vllm.v1.worker.gpu.attn_utils")      # (already imported: it took the old name)
    if gu is not None and getattr(gu, "allocate_kv_cache", None) is orig:
        gu.allocate_kv_cache = allocate_kv_cache


def patch_attn_utils(module) -> None:
    w = sys.modules.get("vllm.v1.worker.utils")
    if w is not None and getattr(w, "_k31_draftkv", False):
        module.allocate_kv_cache = w.allocate_kv_cache


def patches() -> dict:
    """hook.PATCHES entries (module name -> patch function)."""
    return {"vllm.v1.core.kv_cache_planning": patch_planning, "vllm.v1.worker.utils": patch_worker,
            "vllm.v1.worker.gpu.attn_utils": patch_attn_utils}
