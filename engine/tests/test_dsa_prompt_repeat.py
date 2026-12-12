"""Does the DSA indexer's top-k repeat bit for bit on prompt rows, and on the decode rows of a step that also holds prompt
rows (the lockstep of docs/release-architecture.md needs both stations to pick the same keys in the same order)?

Today, under the lockstep, decode-only steps use upstream's fused indexer (K31_DSA_UPSTREAM, which repeats). A prompt
chunk's rows, and every decode row of a step that has a prompt chunk, go through vLLM's own path:
  prompt rows   DeepGEMM fp8_fp4_mqa_logits over the prompt's gathered keys, then DeepSelect on the BF16 logits (vLLM's
                "auto" choice on the GB300; unsorted output), else its per-row top-k
  decode rows   DeepGEMM fp8_fp4_paged_mqa_logits, the FP32 upcast, cooperative_topk (12-10: repeated 0 of 4 past 2K keys)

Cases (one GB300, no model; random FP8 keys and queries, the index cache's formats): prompt chunks of 4,096 and 8,192
rows ending at 8K / 32K / 64K / 128K keys; a 20-row decode at 64K keys. Each is run REPEATS times (default 6), half of
them with another stream of GPU work going, and every run is compared with the first: the logits' bits, each row's picks
as a set, and their order. The candidates:
  vLLM's choice; DeepSelect with sorted_index=True (ascending keys); the per-row top-k; for decode rows also
  cooperative_topk and persistent_topk.
Prints one line per case and candidate (with its time, quiet) and "DSA PROMPT REPEAT: ..." naming which repeat.
   docker run --rm --network none --device nvidia.com/gpu=$GB --user $(id -u):$(id -g) -e HOME=/tmp --ulimit core=0 \\
     -v <repo>/engine:/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 -I /engine/tests/test_dsa_prompt_repeat.py"""
import os
import sys
import threading
import time

import torch

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import vllm._C_stable_libtorch  # noqa: E402,F401
from vllm.model_executor.layers import indexer_topk as T  # noqa: E402
from vllm.model_executor.layers.sparse_attn_indexer import as_fp32_logits, kv_cache_as_quant_view  # noqa: E402
from vllm.utils.deep_gemm import (fp8_fp4_mqa_logits, fp8_fp4_paged_mqa_logits,  # noqa: E402
                                  get_paged_mqa_logits_metadata, mqa_logits_mx_inputs)

dev = torch.device("cuda", torch.cuda.current_device())
FP8 = torch.float8_e4m3fn
H, D, K, PAGE, Q = 32, 128, 2048, 64, 5
N = int(os.environ.get("REPEATS", "6"))
SMS = torch.cuda.get_device_properties(dev).multi_processor_count
g = torch.Generator(device=dev).manual_seed(11)
summary = {}


def sync():
    torch.cuda.synchronize()


class Noise:
    """Other GPU work on its own stream while a case runs (the engine has side streams too)."""

    def __init__(self):
        self.stop = threading.Event()
        self.th = None

    def __enter__(self):
        a = torch.randn((4096, 4096), device=dev)
        s = torch.cuda.Stream(device=dev)

        def run():
            k = 0
            while not self.stop.is_set():
                with torch.cuda.stream(s):
                    b = a[: 512 + 256 * (k % 14)]
                    (b @ a).sum()
                s.synchronize()
                k += 1
        self.th = threading.Thread(target=run, daemon=True)
        self.th.start()
        time.sleep(0.05)
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.th.join()


def run(name, logits_fn, pickers: dict):
    """logits_fn() -> (logits [rows, keys], row ends [rows]); pickers: {label: fn(logits, ends) -> ids [rows, K]}."""
    first_lg = None
    lg_same = 0
    res = {p: {"exact": 0, "set": 0, "ms": []} for p in pickers}
    ref = {}
    for k in range(N):
        noise = Noise() if k % 2 else None
        if noise:
            noise.__enter__()
        try:
            lg, ends = logits_fn()
            sync()
            # (a row's columns past its end hold whatever the buffer held: compared as zeros)
            z = lg.masked_fill(torch.arange(lg.shape[1], device=dev)[None] >= ends[:, None], 0)
            if first_lg is None:
                first_lg = z.clone()
            lg_same += bool(torch.equal(z, first_lg))
            del z
            for p, fn in pickers.items():
                sync()
                t0 = time.time()
                ids = fn(lg, ends)
                sync()
                if not k % 2:
                    res[p]["ms"].append(1e3 * (time.time() - t0))
                ids = ids.clone()
                if p not in ref:
                    ref[p] = ids
                a, b = ids, ref[p]
                res[p]["exact"] += bool(torch.equal(a, b))
                res[p]["set"] += bool(torch.equal(a.sort(1).values, b.sort(1).values))
        finally:
            if noise:
                noise.__exit__()
    print(f"{name}: the logits repeat {lg_same} of {N}", flush=True)
    for p, r in res.items():
        ms = sorted(r["ms"])
        print(f"  {p}: same picks in the same order {r['exact']} of {N}, same sets {r['set']} of {N}"
              f" ({ms[len(ms) // 2]:.2f} ms)", flush=True)
        summary.setdefault(p, []).append((name, lg_same == N and r["exact"] == N, r["set"] == N))


def deep(lg, ends, sort_index: bool):
    out = torch.full((lg.shape[0], K), -1, dtype=torch.int32, device=dev)
    torch.ops.deep_select.topk(lg, K, None, ends, False, sort_index, None, out, None, -1, float("-inf"), False, False)
    return out


def per_row(lg, ends):
    out = torch.full((lg.shape[0], K), -1, dtype=torch.int32, device=dev)
    T.get_indexer_topk("auto").forward_prefill(as_fp32_logits(lg, ends), None, ends, out, K)
    return out


def prompt_case(L: int, rows: int):
    """A prompt chunk: `rows` query rows at positions L - rows .. L - 1 of one prompt; row i sees keys 0 .. its own."""
    keys = (torch.randn((L, D), generator=g, device=dev) * 2).to(FP8)
    scales = torch.full((L,), 0x7F7F7F7F, dtype=torch.int32, device=dev)            # unit UE8M0 scales
    q = (torch.randn((rows, H, D), generator=g, device=dev) * 2).to(FP8)
    w = (torch.randn((rows, H), generator=g, device=dev) * 2 ** -6).to(torch.bfloat16)
    qs, wm = mqa_logits_mx_inputs(q, None, w)
    ks = torch.zeros(rows, dtype=torch.int32, device=dev)
    ke = torch.arange(L - rows + 1, L + 1, dtype=torch.int32, device=dev)
    ends = ke - ks

    def logits():
        return fp8_fp4_mqa_logits((q, qs), (keys, scales), wm, ks, ke, L), ends
    return logits


def decode_case(B: int, ctx: int):
    """B requests of Q rows each at `ctx` keys, from the paged index cache (as vLLM's decode rows)."""
    nb = (ctx + PAGE - 1) // PAGE
    blocks = B * nb + 1
    cache = torch.zeros((blocks, PAGE, D + 4), dtype=torch.uint8, device=dev)
    words = cache.view(torch.int32).view(blocks, PAGE * (D + 4) // 4)
    vals = (torch.randn((blocks, PAGE, D), generator=g, device=dev) * 2).to(FP8)
    words[:, :PAGE * D // 4] = vals.view(torch.uint8).view(blocks, PAGE * D).view(torch.int32)
    words[:, PAGE * D // 4:] = 0x7F7F7F7F
    table = (torch.randperm(blocks - 1, generator=g, device=dev).to(torch.int32) + 1)[:B * nb].view(B, nb)
    rows = B * Q
    lens = torch.tensor([ctx - Q + j + 1 for _ in range(B) for j in range(Q)], dtype=torch.int32, device=dev)
    lens2 = lens.view(rows, 1)
    expanded = table.repeat_interleave(Q, dim=0).contiguous()
    q = (torch.randn((rows, H, D), generator=g, device=dev) * 2).to(FP8)
    w = (torch.randn((rows, H), generator=g, device=dev) * 2 ** -6).to(torch.bfloat16)
    q4 = q.view(rows, 1, H, D)
    qs, wm = mqa_logits_mx_inputs(q4, None, w)
    idx = torch.arange(rows, dtype=torch.int32, device=dev)
    sched = get_paged_mqa_logits_metadata(lens2, PAGE, SMS, indices=idx)
    kv = kv_cache_as_quant_view(cache, D, False)
    maxlen = 131072 + 1024
    ws = torch.empty(T.RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=dev)

    def logits():
        lg = fp8_fp4_paged_mqa_logits((q4, qs), kv, wm, lens2, expanded, sched, max_model_len=maxlen, indices=idx)
        return lg, lens

    def cooperative(lg, ends):
        out = torch.full((rows, K), -1, dtype=torch.int32, device=dev)
        torch.ops._C.cooperative_topk(as_fp32_logits(lg, ends), lens2, out, ws, K, int(lens.max()))
        return out

    def persistent(lg, ends):
        out = torch.full((rows, K), -1, dtype=torch.int32, device=dev)
        torch.ops._C.persistent_topk(as_fp32_logits(lg, ends), lens2, out, ws, K, int(lens.max()))
        return out
    return logits, {"cooperative (vLLM's choice)": cooperative, "persistent": persistent,
                    "DeepSelect, sorted": lambda lg, e: deep(lg, e, True)}


def upstream_prompt(L: int, rows: int = 512):
    """Upstream's fused indexer (the decode rows' exact one) on `rows` prompt rows at the end of an L-key prompt, each
    row as a one-row request over the prompt's own blocks: whether it takes them, whether it repeats, its time."""
    import types
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as up
    nb = (L + PAGE - 1) // PAGE
    cache = torch.zeros((nb + 1, PAGE, D + 4), dtype=torch.uint8, device=dev)
    words = cache.view(torch.int32).view(nb + 1, PAGE * (D + 4) // 4)
    vals = (torch.randn((nb + 1, PAGE, D), generator=g, device=dev) * 2).to(FP8)
    words[:, :PAGE * D // 4] = vals.view(torch.uint8).view(nb + 1, PAGE * D).view(torch.int32)
    words[:, PAGE * D // 4:] = 0x7F7F7F7F
    table = (torch.randperm(nb, generator=g, device=dev).to(torch.int32) + 1).view(1, nb).expand(rows, nb).contiguous()
    lens = torch.arange(L - rows + 1, L + 1, dtype=torch.int32, device=dev)
    q = (torch.randn((rows, H, D), generator=g, device=dev) * 2).to(FP8)
    w = (torch.randn((rows, H), generator=g, device=dev) * 2 ** -6).to(torch.bfloat16)
    stub = types.SimpleNamespace(k_cache=types.SimpleNamespace(kv_cache=cache), topk_tokens=K, max_model_len=262144,
                                 dcp_world_size=1)
    why = up.supports(stub, rows, 1)
    if why is not None:
        print(f"upstream's indexer on {rows} prompt rows at {L} keys: refused ({why})", flush=True)
        return
    t0 = time.time()
    f = up.FusedIndexer(stub, {(rows, 1)}, dev, rows, hold={(rows, 1)}, page=PAGE)
    ids = torch.full((rows, K), -1, dtype=torch.int32, device=dev)
    f.write_ids(ids)
    dm = types.SimpleNamespace(seq_lens=lens.view(rows, 1), block_table=table)
    print(f"upstream's indexer for {rows} prompt rows built in {time.time() - t0:.1f} s", flush=True)
    ref, same, ms = None, 0, []
    for k in range(N):
        noise = Noise() if k % 2 else None
        if noise:
            noise.__enter__()
        sync()
        t0 = time.time()
        f.run(q, w, dm, table, PAGE, rows, 1)
        sync()
        if not k % 2:
            ms.append(1e3 * (time.time() - t0))
        if noise:
            noise.__exit__()
        x = ids.clone()
        ref = x if ref is None else ref
        same += bool(torch.equal(x, ref))
    print(f"upstream's indexer on {rows} prompt rows at {L} keys: same picks in the same order {same} of {N} "
          f"({sorted(ms)[len(ms) // 2]:.2f} ms; a chunk of 8,192 rows is {8192 // rows} such calls a layer, 24 layers)",
          flush=True)
    summary["upstream on prompt rows"] = summary.get("upstream on prompt rows", []) + [("", same == N, same == N)]


def main():
    print(f"DSA prompt-row top-k repeatability: {torch.cuda.get_device_name(dev)}, {N} runs each (odd runs with other "
          f"GPU work going); deep_select available {T._HAS_DEEP_SELECT_C}", flush=True)
    for L in (8192, 32768, 65536, 131072):
        for rows in (4096, 8192):
            if rows > L:
                continue
            lf = prompt_case(L, rows)
            lg, ends = lf()
            auto = T.is_deep_select_supported(lg, K)
            picks = {"vLLM's choice (DeepSelect, unsorted)" if auto else "vLLM's choice (per row)":
                     (lambda lg, e: deep(lg, e, False)) if auto else per_row}
            if auto:
                picks["DeepSelect, sorted"] = lambda lg, e: deep(lg, e, True)
                picks["per row"] = per_row
            run(f"prompt chunk of {rows} rows at {L} keys", lf, picks)
            del lf, lg, ends
            torch.cuda.empty_cache()
    lf, picks = decode_case(4, 65536)
    run("20 decode rows (4 requests) at 64K keys", lf, picks)
    for L in (32768, 131072):
        try:
            upstream_prompt(L)
        except Exception as ex:  # noqa: BLE001
            print(f"upstream's indexer on prompt rows at {L} keys: failed ({type(ex).__name__}: {ex})", flush=True)
    ok = {p: all(x[1] for x in v) for p, v in summary.items()}
    sets = {p: all(x[2] for x in v) for p, v in summary.items()}
    print("DSA PROMPT REPEAT: " + "; ".join(f"{p}: {'repeats' if ok[p] else ('same sets, other order' if sets[p] else 'DIFFERS')}"
                                           for p in ok), flush=True)


if __name__ == "__main__":
    main()
