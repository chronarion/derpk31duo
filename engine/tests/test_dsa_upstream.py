"""K31_DSA_UPSTREAM on the GB300: upstream's fused decode indexer (the image's cutedsl FusedIndexer: a key-balanced
tcgen05 scorer + an exact radix select, ties to the lowest key) against today's decode path (vLLM's SM100 varlen form:
DeepGEMM fp8_fp4_paged_mqa_logits, the FP32 upcast, cooperative_topk, as the engine logs it), on the same index cache,
FP8 query and BF16 weights (the format dsa_fused.prologue writes).

Run (GB300 only, no other GPU work; from the repo root):
    docker run --rm --network none --device nvidia.com/gpu=$GB --user $(id -u):$(id -g) -e HOME=/tmp \
        -v "$PWD/engine":/engine:ro --entrypoint python3 vllm/vllm-openai:kimi-k31 -I /engine/tests/test_dsa_upstream.py

1. Sets: per row, the selected key set of each path. A row may differ only (a) at ties at the K-th score (today's FP32
   logits equal to the row's K-th largest), or (b) where cooperative_topk left -1 slots in a row with at least K keys
   (its fp16 boundary bin overflowed: upstream's own note on that op). (c) Any other difference fails.
2. Times (INFO): one request of 5 rows (1 + 4 drafts) at context 0, 16K, 64K, 128K, and 4 requests at 64K, both paths
   captured in CUDA graphs and warmed, then replayed (meaningful only on an otherwise idle GB300).
3. The workspace (INFO): upstream's scratch at the fast profile's longest decode (4 requests x 5 rows = 20; 64 rows,
   dsa_fused's limit) and longest context (262,144): its real bytes (the memory plan's line).
Exit 0 and "DSA UPSTREAM GPU: PASS" when no row has an unexplained difference."""
import os
import sys
import time
import types

import torch

sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import vllm._C_stable_libtorch  # noqa: E402,F401  (registers torch.ops._C.cooperative_topk)
from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE  # noqa: E402
from vllm.model_executor.layers.sparse_attn_indexer import as_fp32_logits, kv_cache_as_quant_view  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer as up  # noqa: E402
from vllm.utils.deep_gemm import (fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata,  # noqa: E402
                                  mqa_logits_mx_inputs)

dev = torch.device("cuda", torch.cuda.current_device())       # (with its index: upstream compiles per device index)
FP8 = torch.float8_e4m3fn
H, D, K, PAGE, Q = 32, 128, 2048, 64, 5
MAXLEN = 131072 + 1024
SMS = torch.cuda.get_device_properties(dev).multi_processor_count
g = torch.Generator(device=dev).manual_seed(7)
fails = []


def info(msg):
    print(f"INFO {msg}", flush=True)


def case(B, ctx, seed):
    """B requests of Q rows each, request b's context ctx[b] (its last row sees ctx[b] keys): the index cache (random
    FP8 keys, unit UE8M0 scales), the per-row (varlen) lengths, block tables and the query rows."""
    g.manual_seed(seed)
    nb = [(c + PAGE - 1) // PAGE for c in ctx]
    blocks = sum(nb) + 1
    # a page: its 64 keys' FP8 bytes (64 x 128), then their 64 scale words (UE8M0 x 4, here 2^0 each)
    cache = torch.zeros((blocks, PAGE, D + 4), dtype=torch.uint8, device=dev)
    vals = (torch.randn((blocks, PAGE, D), generator=g, device=dev) * 2).to(FP8)
    words = cache.view(torch.int32).view(blocks, PAGE * (D + 4) // 4)
    words[:, :PAGE * D // 4] = vals.view(torch.uint8).view(blocks, PAGE * D).view(torch.int32)
    words[:, PAGE * D // 4:] = 0x7F7F7F7F
    perm = torch.randperm(blocks - 1, generator=g, device=dev).to(torch.int32) + 1
    W = max(nb)
    table = torch.zeros((B, W), dtype=torch.int32, device=dev)
    o = 0
    for b in range(B):
        table[b, :nb[b]] = perm[o:o + nb[b]]
        o += nb[b]
    rows = B * Q
    lens = torch.tensor([max(1, ctx[b] - Q + j + 1) for b in range(B) for j in range(Q)], dtype=torch.int32,
                        device=dev)
    expanded = table.repeat_interleave(Q, dim=0).contiguous()
    qf = (torch.randn((rows, H, D), generator=g, device=dev) * 2).to(FP8)
    w = (torch.randn((rows, H), generator=g, device=dev) * 2 ** -6).to(torch.bfloat16)
    return cache, table, expanded, lens, qf, w


class Stock:
    """vLLM's decode scoring on SM100 (varlen: a row per token, its own length and expanded block table)."""

    def __init__(self, cache, expanded, lens, qf, w):
        rows = qf.shape[0]
        self.kv = kv_cache_as_quant_view(cache, D, False)
        self.q4 = qf.view(rows, 1, H, D)
        self.qs, self.w = mqa_logits_mx_inputs(self.q4, None, w)
        self.lens2 = lens.view(rows, 1)
        self.idx = torch.arange(rows, dtype=torch.int32, device=dev)
        self.table = expanded
        self.sched = get_paged_mqa_logits_metadata(self.lens2, PAGE, SMS, indices=self.idx)
        self.ws = torch.empty(RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=dev)
        self.out = torch.full((rows, K), -1, dtype=torch.int32, device=dev)
        self.maxlen = int(lens.max())
        self.logits = None

    def __call__(self):
        logits = fp8_fp4_paged_mqa_logits((self.q4, self.qs), self.kv, self.w, self.lens2, self.table, self.sched,
                                          max_model_len=MAXLEN, indices=self.idx)
        self.logits = as_fp32_logits(logits, self.lens2.view(-1))
        torch.ops._C.cooperative_topk(self.logits, self.lens2, self.out, self.ws, K, self.maxlen)
        return self.out


class Upstream:
    """upstream's FusedIndexer on the same cache (its logical ids written into ids)."""

    def __init__(self, cache, table, expanded, lens, qf, w):
        rows = qf.shape[0]
        stub = types.SimpleNamespace(k_cache=types.SimpleNamespace(kv_cache=cache), topk_tokens=K,
                                     max_model_len=MAXLEN, dcp_world_size=1)
        why = up.supports(stub, rows, Q)
        if why is not None:
            raise RuntimeError(f"upstream's indexer refuses ({rows}, {Q}): {why}")
        t0 = time.time()
        self.f = up.FusedIndexer(stub, {(rows, Q)}, dev, rows, hold={(rows, Q)}, page=PAGE)
        self.ids = torch.full((rows, K), -1, dtype=torch.int32, device=dev)
        self.f.write_ids(self.ids)
        info(f"upstream's indexer for ({rows}, {Q}) built in {time.time() - t0:.1f} s (compiles are cached per shape)")
        self.dm = types.SimpleNamespace(seq_lens=lens.view(rows, 1), block_table=expanded)
        self.table, self.qf, self.w, self.rows = table, qf, w, rows

    def __call__(self):
        self.f.run(self.qf, self.w, self.dm, self.table, PAGE, self.rows, Q)
        return self.ids


def compare(name, stock, upst, lens):
    """Per row, against the exact top-K of today's own FP32 logits: a correct set holds every key above the K-th
    score and fills up with keys tied at it. Equal sets; (a) both correct, different ties; (b) upstream correct, today's
    not (cooperative_topk's -1 slots or its overflowing fp16 boundary bin); (c) upstream not correct: fails."""
    a, b, lg = stock.out.cpu(), upst.ids.cpu(), stock.logits.float().cpu()
    n_eq = n_tie = n_neg = n_other = 0
    for r in range(a.shape[0]):
        n = int(lens[r])
        m = min(K, n)
        sa = set(a[r][a[r] >= 0].tolist())
        sb = set(b[r][b[r] >= 0].tolist())
        if sa == sb and len(sa) == m:
            n_eq += 1
            continue
        row = lg[r, :n]
        if m == n:
            must, tie, kth = set(range(n)), set(), float("nan")
        else:
            kth = float(torch.topk(row, m).values[-1])
            must = set((row > kth).nonzero().flatten().tolist())
            tie = set((row == kth).nonzero().flatten().tolist())
        good = lambda s: len(s) == m and must <= s <= (must | tie)  # noqa: E731
        if good(sb) and good(sa):
            n_tie += 1                                               # (a)
        elif good(sb):
            n_neg += 1                                               # (b)
        else:
            n_other += 1                                             # (c)
            if n_other <= 3:
                miss = sorted(must - sb)[:4]
                extra = sorted(sb - must - tie)[:4]
                info(f"{name} row {r} (len {n}): upstream selected {len(sb)} of {m}; misses {miss} (today's logits "
                     f"{[float(row[i]) for i in miss]}), holds {extra} below the K-th score {kth} (today's logits "
                     f"{[float(row[i]) for i in extra]}); today's set correct: {good(sa)}")
    ok = n_other == 0
    print(f"{'PASS' if ok else 'FAIL'} {name}: rows {a.shape[0]}: equal sets {n_eq}, (a) other ties at the K-th score "
          f"{n_tie}, (b) today's top-k not exact (-1 slots or its fp16 boundary bin) {n_neg}, (c) upstream wrong "
          f"{n_other}", flush=True)
    if not ok:
        fails.append(name)


def graph_time(fn, iters=200):
    """us per call: captured in a CUDA graph, warmed, replayed (eager if the capture fails)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    mode = "graph"
    try:
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            fn()
        run = gr.replay
    except Exception as ex:  # noqa: BLE001
        mode = f"eager ({type(ex).__name__})"
        torch.cuda.synchronize()
        run = fn
    for _ in range(10):
        run()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        run()
    e1.record()
    torch.cuda.synchronize()
    return 1e3 * e0.elapsed_time(e1) / iters, mode


# 1 + 2: sets and times
for name, B, ctx in (("ctx 0", 1, [Q]), ("ctx 16K", 1, [16384]), ("ctx 64K", 1, [65536]), ("ctx 128K", 1, [131072]),
                     ("4 requests at 64K", 4, [65536, 65536 - 77, 65536 - 1000, 65536 - 4097]),
                     ("4 requests mixed", 4, [3000, 2049, 40000, 131000])):
    cache, table, expanded, lens, qf, w = case(B, ctx, seed=len(name) * 31 + B)
    st = Stock(cache, expanded, lens, qf, w)
    us = Upstream(cache, table, expanded, lens, qf, w)
    st()
    us()
    torch.cuda.synchronize()
    compare(name, st, us, lens.cpu())
    t_st, m_st = graph_time(st)
    t_up, m_up = graph_time(us)
    info(f"{name}: {B * Q} rows: today {t_st:.1f} us ({m_st}), upstream {t_up:.1f} us ({m_up}): "
         f"{t_st - t_up:+.1f} us per DSA layer")
    del st, us, cache

# 4: repeatability (L6: the two stations' inputs to the first DSA layer's MoE differed by rounding once contexts passed
# 2048 keys): each path five times on the same inputs, its ids compared in order and as sets with the first run's
REPEAT = int(os.environ.get("K31_DSA_REPEAT", "5"))
for name, ctx in (("repeat 16K", [16384]), ("repeat 64K", [65536]), ("repeat 128K", [131072])):
    cache, table, expanded, lens, qf, w = case(1, ctx, seed=len(name) * 17)
    st = Stock(cache, expanded, lens, qf, w)
    us = Upstream(cache, table, expanded, lens, qf, w)
    res = {}
    for label, fn in (("today's", st), ("upstream", us)):
        outs = []
        for _ in range(REPEAT):
            if label == "today's":
                st.out.fill_(-1)
            else:
                us.ids.fill_(-1)
            outs.append(fn().clone())
            torch.cuda.synchronize()
        same_order = sum(torch.equal(o, outs[0]) for o in outs[1:])
        same_set = sum(all(set(o[r][o[r] >= 0].tolist()) == set(outs[0][r][outs[0][r] >= 0].tolist())
                           for r in range(o.shape[0])) for o in outs[1:])
        res[label] = (same_order, same_set)
        info(f"{name}: {label} path, {REPEAT} runs on the same inputs: {same_order} of {REPEAT - 1} repeat the first "
             f"bit for bit (ids in order), {same_set} of {REPEAT - 1} the same sets")
    ok = res["upstream"][0] == REPEAT - 1
    print(f"{'PASS' if ok else 'FAIL'} {name}: upstream repeats bit for bit ({res['upstream'][0]} of {REPEAT - 1}); "
          f"today's repeats in order {res["today's"][0]} of {REPEAT - 1}, as sets {res["today's"][1]} of {REPEAT - 1}",
          flush=True)
    if not ok:
        fails.append(name)
    del st, us, cache

# 3: the workspace at the fast profile's longest decode and context
for rows in (20, 64):
    stub = types.SimpleNamespace(k_cache=None, topk_tokens=K, max_model_len=262144, dcp_world_size=1)
    bufs = up.reserve(stub, dev, rows, 0, blocks=None)
    nbytes = sum(t.numel() * t.element_size() for t in bufs[:5])
    info(f"workspace at {rows} rows, context 262,144: {nbytes / 2**20:.1f} MiB (logits {tuple(bufs[0].shape)}, tops "
         f"{tuple(bufs[1].shape)}; shared by every DSA layer)")

print(f"DSA UPSTREAM GPU: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
