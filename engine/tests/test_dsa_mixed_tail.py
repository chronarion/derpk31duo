"""The decode rows of a step that also holds prompt rows: does their DSA top-k repeat bit for bit (picks and order), with
vLLM's choice and with K31_DSA_DECODE_TOPK=deep_select (dsa_fused.decode_topk)?

In the lockstep, a prompt step holds only prompt chunks (lsadmit.py), but vLLM files a chunk of up to 1 + the speculative
tokens rows as decode rows by its length alone: a prompt's last few tokens after a chunk, or what a prefix hit leaves.
Such rows go through vLLM's indexer op, decode branch (the fused decode indexer takes decode-only steps only):
  DeepGEMM fp8_fp4_paged_mqa_logits (BF16), then
    "auto" (vLLM's choice):   the FP32 upcast, cooperative_topk          (window LC3b, step 14338: the stations parted)
    "deep_select" (the fix):  DeepSelect on the BF16 logits, unsorted    (the prompt rows' own top-k under "auto")
This runs that branch on one GB300 (no model; random FP8 keys and queries in the index cache's format, as
test_dsa_prompt_repeat.py's decode case) for prompt tails and single rows from 100 to 131,072 keys, REPEATS times each
(default 10), odd runs with other GPU work going, and compares every run with the first: the logits' bits, each row's
picks in order and as a set; also which backend vLLM's dispatcher resolves to, and how often the two methods' sets differ.
Exit status 0 when deep_select repeats in every case ("DSA MIXED TAIL: PASS ...").
   docker run --rm --network none --device nvidia.com/gpu=$GB --user $(id -u):$(id -g) -e HOME=/tmp --ulimit core=0 \\
     -v <repo>/engine:/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 -I /engine/tests/test_dsa_mixed_tail.py"""
import os
import sys
import threading
import time

import torch

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import vllm._C_stable_libtorch  # noqa: E402,F401
from vllm.model_executor.layers import indexer_topk as T  # noqa: E402
from vllm.model_executor.layers.sparse_attn_indexer import as_fp32_logits, kv_cache_as_quant_view  # noqa: E402
from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata, mqa_logits_mx_inputs  # noqa: E402

dev = torch.device("cuda", torch.cuda.current_device())
FP8 = torch.float8_e4m3fn
H, D, K, PAGE = 32, 128, 2048, 64
N = int(os.environ.get("REPEATS", "10"))
MAXLEN = 262144
SMS = torch.cuda.get_device_properties(dev).multi_processor_count
g = torch.Generator(device=dev).manual_seed(13)


class Noise:
    """Other GPU work on its own stream while a run goes (the engine has side streams too)."""

    def __init__(self):
        self.stop, self.th = threading.Event(), None

    def __enter__(self):
        a = torch.randn((4096, 4096), device=dev)
        s = torch.cuda.Stream(device=dev)

        def run():
            k = 0
            while not self.stop.is_set():
                with torch.cuda.stream(s):
                    (a[: 512 + 256 * (k % 14)] @ a).sum()
                s.synchronize()
                k += 1
        self.th = threading.Thread(target=run, daemon=True)
        self.th.start()
        time.sleep(0.03)
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.th.join()


def case(B: int, Q: int, ctx: int):
    """B requests of Q rows each, the last at `ctx` keys (a prompt tail's rows see ctx - Q + 1 .. ctx keys), read from a
    paged index cache as vLLM's decode branch reads them (varlen: one row end per row)."""
    nb = (ctx + PAGE - 1) // PAGE
    blocks = B * nb + 1
    cache = torch.zeros((blocks, PAGE, D + 4), dtype=torch.uint8, device=dev)
    words = cache.view(torch.int32).view(blocks, PAGE * (D + 4) // 4)
    vals = (torch.randn((blocks, PAGE, D), generator=g, device=dev) * 2).to(FP8)
    words[:, :PAGE * D // 4] = vals.view(torch.uint8).view(blocks, PAGE * D).view(torch.int32)
    words[:, PAGE * D // 4:] = 0x7F7F7F7F                                          # unit UE8M0 scales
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
    ws = torch.empty(T.RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=dev)

    def logits():
        return fp8_fp4_paged_mqa_logits((q4, qs), kv, wm, lens2, expanded, sched, max_model_len=MAXLEN, indices=idx)

    def auto(lg):                                    # the op with topk_backend "auto": FP32 upcast, then vLLM's choice
        lg32 = as_fp32_logits(lg, lens)
        got = T.get_indexer_topk("auto").resolve_backend(lg32, K, rows)
        out = torch.full((rows, K), -1, dtype=torch.int32, device=dev)
        if got == "cooperative":
            torch.ops._C.cooperative_topk(lg32, lens2, out, ws, K, int(ctx))
        elif got == "persistent":
            torch.ops._C.persistent_topk(lg32, lens2, out, ws, K, int(ctx))
        else:
            raise RuntimeError(f"vLLM's choice resolved to {got}")
        return out, got

    def deep(lg):                                    # the op with topk_backend "deep_select": BF16 logits, the dispatcher
        sel = T.get_indexer_topk("deep_select")
        got = sel.resolve_backend(lg, K, rows)
        out = torch.full((rows, K), -1, dtype=torch.int32, device=dev)
        sel.forward(lg, lens2, 1, out, K, int(ctx))
        return out, got
    return logits, lens, {"auto (vLLM's choice)": auto, "deep_select (K31_DSA_DECODE_TOPK)": deep}


def valid_ok(ids: torch.Tensor, lens: torch.Tensor) -> bool:
    """Each row: min(len, K) distinct ids in 0 .. len - 1, the rest -1."""
    for r in range(ids.shape[0]):
        n = min(int(lens[r]), K)
        a = ids[r]
        if not bool((a[n:] == -1).all()):
            return False
        v = a[:n]
        if bool((v < 0).any()) or bool((v >= int(lens[r])).any()) or v.unique().numel() != n:
            return False
    return True


def main() -> int:
    print(f"DSA mixed-step decode rows: {torch.cuda.get_device_name(dev)}, {N} runs a case (odd runs with other GPU work "
          f"going); deep_select available {T._HAS_DEEP_SELECT_C}", flush=True)
    cases = [(1, 2, 100), (2, 1, 1000), (1, 2, 2047), (1, 2, 2050), (2, 1, 2049), (1, 5, 4096), (2, 1, 8192),
             (1, 2, 32768), (3, 1, 65536), (1, 2, 131072)]
    verdict = {"auto (vLLM's choice)": [], "deep_select (K31_DSA_DECODE_TOPK)": []}
    for B, Q, ctx in cases:
        logits_fn, lens, pick = case(B, Q, ctx)
        name = f"{B} x {Q} rows at {ctx} keys"
        ref, ref_lg, lg_same, res, got_b, ok_valid, diff_sets = {}, None, 0, {}, {}, {}, 0
        for k in range(N):
            noise = Noise() if k % 2 else None
            if noise:
                noise.__enter__()
            try:
                lg = logits_fn()
                torch.cuda.synchronize()
                z = lg.masked_fill(torch.arange(lg.shape[1], device=dev)[None] >= lens[:, None], 0)
                if ref_lg is None:
                    ref_lg = z.clone()
                lg_same += bool(torch.equal(z, ref_lg))
                outs = {}
                for p, fn in pick.items():
                    ids, got = fn(lg)
                    torch.cuda.synchronize()
                    ids = ids.clone()
                    outs[p] = ids
                    got_b[p] = got
                    r = res.setdefault(p, {"exact": 0, "set": 0})
                    if p not in ref:
                        ref[p] = ids
                        ok_valid[p] = valid_ok(ids, lens)
                    r["exact"] += bool(torch.equal(ids, ref[p]))
                    r["set"] += bool(torch.equal(ids.sort(1).values, ref[p].sort(1).values))
                a, b = list(outs.values())
                diff_sets += not bool(torch.equal(a.sort(1).values, b.sort(1).values))
            finally:
                if noise:
                    noise.__exit__()
        print(f"{name}: the logits repeat {lg_same} of {N}; the two methods' sets differ in {diff_sets} of {N} runs",
              flush=True)
        for p, r in res.items():
            print(f"  {p} -> {got_b[p]}: same picks in the same order {r['exact']} of {N}, same sets {r['set']} of {N}; "
                  f"ids valid {ok_valid[p]}", flush=True)
            verdict[p].append(lg_same == N and r["exact"] == N and ok_valid[p])
        del logits_fn, pick
        torch.cuda.empty_cache()
    a, d = verdict["auto (vLLM's choice)"], verdict["deep_select (K31_DSA_DECODE_TOPK)"]
    ok = all(d)
    print(f"DSA MIXED TAIL: {'PASS' if ok else 'FAIL'}: deep_select repeats in {sum(d)} of {len(d)} cases; vLLM's choice "
          f"(auto) in {sum(a)} of {len(a)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
