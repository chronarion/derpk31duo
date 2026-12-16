"""The prompt rows' bookkeeping (k31_engine/prows.py, docs/prompt-rows.md), CPU only: what both stations must decide
alike when a piece's attention is split by rows.
  1. the rule (takes): one prompt request of at least 2,048 rows and nothing else, in the lockstep
  2. the indexer's sub-chunk plan (prows.subchunks) against vLLM's own splitter
     (DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks) for one request: contexts of 16K to 1M keys,
     pieces of 2,048 to 16,384 rows, budgets of 512 and 2,048 MiB
  3. the sparse layers' cut (dsa_cut): a boundary of that plan nearest T / 2; T / 2 on groups of 64 for a plan of one
     sub-chunk (None with inner_only)
  4. the stations' sub-chunks (own_chunks): each station's rows covered once, the two together the whole plan's rows,
     the first of each station's gathering the keys
  5. the KDA cut: multiples of 64 nearest T / 2, never at an end; a piece too short refused
  6. the Y blocks and flags: balanced, covering, distinct flags per (forward, layer, block), never zero
  7. the KDA hand-overs' sizes and sides (a checkpoint in A's rows rides on M1, in B's on M2)
  8. indexer_rows_meta on vLLM's own dataclasses: per station compact rows from 0, the row bounds the whole call's rows'
     bounds, the gather flags, the keys' fields shared; mla_rows_meta's fields
  9. K31_PROMPT_ROWS_SPLIT's values (0, 1, dsa, kda; anything else stops the import)
 10. the kernels' keys (bigm-duo.json's table): o_proj (12,288 -> 7,168, int8) the same kernel at 512 to 16,384 rows;
     q_b_proj (1,536 -> 18,432) not at 1,024 against 4,096 (a split there would change its bits: refused)
 11. the sparse layers' decision on vLLM's indexer dataclasses with stand-in layers: split at the plan's boundary, with
     its Y blocks; not in HOME, with decode rows, on dense MHA, below 2,048 rows, beyond the region, for the KDA kind
     only, or where q_b_proj's kernel would change
 12. the KDA layers' decision: the cut on 64, B's 64 + 3 rows more; not with a checkpoint inside the piece, with
     speculative rows, or below 2,048 rows
 13. one decision per forward (new_forward), the forward counter advanced once, and only where the forward's first
     split layer comes before its first MoE layer
 14. o_proj into Y by blocks (the generic path): every row as the whole call's, each block posted right after its rows
  python3 -I tests/test_prows_cpu.py            (in the image, no GPU; "PROWS CPU: PASS")"""
import os
import sys
import types

if os.environ.get("TRITON_INTERPRET") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":   # (both read at import:
    os.execve(sys.executable, [sys.executable] + (["-I"] if sys.flags.isolated else []) + sys.argv,  # start again with them)
              dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from k31_engine import prows as P  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------------------------------------------- 1. the rule
check("1. one prompt piece of 8,192 rows in the lockstep: split", P.takes(1, 0, 8192, True))
check("1. 2,048 rows: split; 2,047: not", P.takes(1, 0, 2048, True) and not P.takes(1, 0, 2047, True))
check("1. a step with decode rows, with two prompts, or in HOME: not split",
      not P.takes(1, 2, 8192, True) and not P.takes(2, 0, 8192, True) and not P.takes(1, 0, 8192, False))
check("1. min_rows given: 4,096", P.takes(1, 0, 4096, True, 4096) and not P.takes(1, 0, 4095, True, 4096))

# ------------------------------------------------------------------------------------------- 2. the sub-chunk plan
vllm_split = None
try:
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder as _B
    vllm_split = _B._split_indexer_prefill_chunks
except Exception as ex:  # noqa: BLE001
    print(f"(vLLM's splitter not importable: {type(ex).__name__}: {ex})", flush=True)
CTX = (16384, 32768, 131072, 262144, 524288, 1035163, 1048576)
ROWS = (2048, 4096, 8192, 16384)
bad = []
for budget in (512, 2048):
    for C in CTX:
        for T in ROWS:
            if T > C:
                continue
            mine = P.subchunks(T, C, budget)
            if vllm_split is None:
                continue
            ref = vllm_split(torch.tensor([C]), torch.tensor([T]), 1 << 40, budget * 1024 * 1024, 0)
            theirs = [(s.start, s.stop) for _, s in ref]
            if mine != theirs:
                bad.append((budget, C, T, mine[:3], theirs[:3]))
check("2. prows.subchunks = vLLM's splitter for one request (2 budgets x 7 contexts x 4 piece sizes)",
      vllm_split is not None and not bad, f"{bad[:2]}" if bad else "")
check("2. rows a sub-chunk: 4,096 at 32K, 1,024 at 128K, 256 at 512K, 129 at 1,035,163 keys, 128 at 1M (512 MiB)",
      [P.subchunk_rows(C, 512) for C in (32768, 131072, 524288, 1035163, 1048576)] == [4096, 1024, 256, 129, 128])
check("2. 2,048 MiB: four times the rows", P.subchunk_rows(1035163, 2048) == 518 and P.subchunk_rows(32768, 2048) == 16384)

# ---------------------------------------------------------------------------------------------- 3. the sparse cut
starts = lambda T, C, b=512: [q0 for q0, _ in P.subchunks(T, C, b)]   # noqa: E731
check("3. 8,192 rows at 32K / 128K / 512K / 1M keys: 4,096", all(P.dsa_cut(8192, starts(8192, C)) == 4096
                                                                for C in (32768, 131072, 524288, 1048576)))
check("3. 8,192 rows at 1,035,163 keys (129 rows a sub-chunk): 4,128 (32 sub-chunks to A, 32 and the rest to B)",
      P.dsa_cut(8192, starts(8192, 1035163)) == 4128)
check("3. one sub-chunk (8,192 rows at 16K keys): 4,096 on groups of 64; None with inner_only",
      P.dsa_cut(8192, starts(8192, 16384)) == 4096 and P.dsa_cut(8192, starts(8192, 16384), inner_only=True) is None)
check("3. 16,384 rows at 32K keys (4,096 a sub-chunk): 8,192", P.dsa_cut(16384, starts(16384, 32768)) == 8192)
check("3. a tie goes to the lower boundary", P.dsa_cut(10, [0, 3, 7]) == 3 and P.dsa_cut(12, [0, 4, 8]) == 4)
cuts_ok = True
for C in CTX:
    for T in ROWS:
        if T <= C:
            m = P.dsa_cut(T, starts(T, C))
            st = starts(T, C)
            cuts_ok &= 0 < m < T and (m in st or len(st) == 1)
check("3. every cut inside the piece, at a plan boundary when the plan has more than one sub-chunk", cuts_ok)
check("3. an odd one-chunk piece: on groups of 64 (5,000 rows -> 2,496), inside", P.dsa_cut(5000, [0]) == 2496)

# ------------------------------------------------------------------------------------- 4. the stations' sub-chunks
own_ok = True
for C in CTX:
    for T in ROWS:
        if T > C:
            continue
        spans = P.subchunks(T, C)
        m = P.dsa_cut(T, [s for s, _ in spans])
        seen = []
        for me in (0, 1):
            a, b = P.part(me, T, m)
            oc = P.own_chunks(spans, a, b)
            own_ok &= bool(oc) and oc[0][0] == a and oc[-1][1] == b and oc[0][2] and not any(g for _, _, g in oc[1:])
            own_ok &= all(oc[i][1] == oc[i + 1][0] for i in range(len(oc) - 1))
            seen += [(lo, hi) for lo, hi, _ in oc]
        own_ok &= sorted(seen) == spans if len(spans) > 1 else seen == [(0, m), (m, T)]
check("4. own_chunks: each station's rows once, in order, first one gathering; together the whole plan's sub-chunks",
      own_ok)
check("4. part: A [0, m), B [m, T)", P.part(0, 8192, 4096) == (0, 4096) and P.part(1, 8192, 4096) == (4096, 8192))
for bad_m in (0, 8192):
    try:
        P.part(0, 8192, bad_m)
        check(f"4. part refuses the cut {bad_m}", False)
    except ValueError:
        check(f"4. part refuses the cut {bad_m}", True)

# ---------------------------------------------------------------------------------------------------- 5. KDA cut
kc = [P.kda_cut(T) for T in (128, 2048, 4096, 5000, 8192, 8256, 16384)]
check("5. KDA cuts: multiples of 64 nearest T / 2 (ties low), inside", kc == [64, 1024, 2048, 2496, 4096, 4096, 8192]
      and all(c % 64 == 0 for c in kc), f"{kc}")
try:
    P.kda_cut(100)
    check("5. a piece of 100 rows refused", False)
except ValueError:
    check("5. a piece of 100 rows refused", True)
check("5. another chunk (16): 4,096 rows -> 2,048; 5,000 -> 2,496 (2,496 = 156 x 16)",
      P.kda_cut(4096, 16) == 2048 and P.kda_cut(5000, 16) == 2496)

# -------------------------------------------------------------------------------------------- 6. blocks and flags
yb = P.y_blocks(4096, 8192, 4)
check("6. 4 blocks of 1,024 rows over [4096, 8192)", yb == [(4096, 5120), (5120, 6144), (6144, 7168), (7168, 8192)])
yb = P.y_blocks(0, 4128, 8)
check("6. uneven: sizes differ by at most one row, cover [0, 4128)",
      yb[0][0] == 0 and yb[-1][1] == 4128 and max(b - a for a, b in yb) - min(b - a for a, b in yb) <= 1 and
      all(yb[i][1] == yb[i + 1][0] for i in range(7)))
check("6. more blocks than rows: one a row", P.y_blocks(10, 13, 8) == [(10, 11), (11, 12), (12, 13)])
flags = {P.y_flag(f, P.y_tag(L, k), bl) for f in (1, 2, 1 << 40) for L in (0, 1, 92) for k in (False, True)
         for bl in range(8)}
check("6. flags distinct over forwards, layers, kinds and blocks; never 0", len(flags) == 3 * 3 * 2 * 8 and 0 not in flags)
check("6. tags: KDA layers 128 apart from sparse ones", P.y_tag(5, True) - P.y_tag(5, False) == 128)

# -------------------------------------------------------------------------------------------------- 7. hand-overs
kp = P.kda_plan(8192, 4096)
check("7. one state 6,291,456 bytes, one convolution window 442,368", kp.state_bytes == 6291456 and kp.conv_bytes == 442368)
check("7. no checkpoint: M1 one state, M2 a state and a window", kp.ckpt_side == -1 and kp.m1() == 6291456 and
      kp.m2() == 6291456 + 442368)
kp = P.kda_plan(8192, 4096, 1024)
check("7. a checkpoint at row 1,024 (A's): it rides on M1", kp.ckpt_side == 0 and kp.m1() == 2 * 6291456 + 442368)
kp = P.kda_plan(8192, 4096, 6144)
check("7. at row 6,144 (B's): on M2", kp.ckpt_side == 1 and kp.m2() == 2 * (6291456 + 442368))
kp = P.kda_plan(8192, 4096, 4096)
check("7. at the cut itself: A's, and S_m (already on M1) with B's own window: no bytes more",
      kp.ckpt_side == 0 and kp.m1() == 6291456 and kp.m2() == 6291456 + 442368)

# ------------------------------------------------------------------------------------- 8. the metadata transforms
try:
    from vllm.v1.attention.backends.mla import indexer as V
    have_v = True
except Exception as ex:  # noqa: BLE001
    have_v = False
    print(f"(vLLM's indexer dataclasses not importable: {type(ex).__name__}: {ex})", flush=True)
if have_v:
    T, C = 8192, 1035163
    spans = P.subchunks(T, C)
    bt = torch.arange(100, dtype=torch.int32).view(1, 100)
    chunks = []
    for q0, q1 in spans:
        ks = torch.zeros(q1 - q0, dtype=torch.int32)
        ke = torch.arange(C - T + q0 + 1, C - T + q1 + 1, dtype=torch.int32)
        chunks.append(V.DeepseekV32IndexerPrefillChunkMetadata(
            block_table=bt, cu_seqlen_ks=ks, cu_seqlen_ke=ke, cu_seq_lens=torch.tensor([0, C], dtype=torch.int32),
            token_to_seq=torch.zeros(1, dtype=torch.int32), total_seq_lens=C, max_seqlen_k=C, token_start=q0,
            token_end=q1, num_reqs=1, skip_kv_gather=q0 > 0, local_total_seq_lens=C, max_local_total_seq_lens=C))
    imeta = V.DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([C]), max_seq_len=C, slot_mapping=torch.arange(T), num_decodes=0, num_decode_tokens=0,
        num_prefills=1, num_prefill_tokens=T, prefill=V.DeepseekV32IndexerPrefillMetadata(chunks, max_prefill_seq_len=C))
    m = P.dsa_cut(T, [c.token_start for c in chunks])
    rows_back = []
    ok = True
    for me in (0, 1):
        a, b = P.part(me, T, m)
        om = P.indexer_rows_meta(imeta, a, b)
        cs = om.prefill.chunks
        ok &= om.num_prefill_tokens == b - a and om.num_prefills == 1 and om.slot_mapping is imeta.slot_mapping
        ok &= cs[0].token_start == 0 and cs[-1].token_end == b - a and cs[0].skip_kv_gather is False
        ok &= all(c.skip_kv_gather for c in cs[1:]) and all(cs[i].token_end == cs[i + 1].token_start
                                                            for i in range(len(cs) - 1))
        for c in cs:
            ok &= c.block_table is bt and c.max_seqlen_k == C and c.total_seq_lens == C and \
                c.cu_seqlen_ke.numel() == c.token_end - c.token_start
            rows_back.append(c.cu_seqlen_ke + 0)
        ok &= imeta.prefill.chunks[0].token_start == 0           # (the whole call's metadata untouched)
    whole_ke = torch.cat([c.cu_seqlen_ke for c in chunks])
    check("8. indexer_rows_meta: compact rows per station, gathers in its first sub-chunk, the keys' fields shared, "
          "the whole metadata untouched", ok)
    check("8. the two stations' row bounds, in order, are the whole call's", torch.equal(torch.cat(rows_back), whole_ke))
    try:
        P.indexer_rows_meta(V.DeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([C]), max_seq_len=C, slot_mapping=torch.arange(T), num_decodes=1, num_decode_tokens=5,
            num_prefills=1, num_prefill_tokens=T - 5, prefill=imeta.prefill), 0, 100)
        check("8. a step with decode rows refused", False)
    except ValueError:
        check("8. a step with decode rows refused", True)
md = types.SimpleNamespace(num_actual_tokens=8192, num_decode_tokens=0, req_id_per_token=torch.arange(8192), other=7)
mm = P.mla_rows_meta(md, 4096, 8192)
check("8. mla_rows_meta: rows, no decode rows, the rows' request ids; the original untouched",
      mm.num_actual_tokens == 4096 and mm.num_decode_tokens == 0 and int(mm.req_id_per_token[0]) == 4096 and
      mm.other == 7 and md.num_actual_tokens == 8192)

# ------------------------------------------------------------------------------------- 9. K31_PROMPT_ROWS_SPLIT's values
import subprocess  # noqa: E402

ENG = os.path.join(HERE, "..")
code = f"import sys; sys.path.insert(0, {ENG!r}); from k31_engine import prows; print('KINDS', prows.KINDS)"
seen = {}
for v in ("0", "1", "dsa", "kda", "bogus"):
    r = subprocess.run([sys.executable, "-I", "-c", code], env=dict(os.environ, K31_PROMPT_ROWS_SPLIT=v),
                       capture_output=True, text=True, timeout=60)
    seen[v] = (r.returncode, (r.stdout.strip().splitlines() or [""])[-1])
check("9. K31_PROMPT_ROWS_SPLIT 0 / 1 / dsa / kda: (), both kinds, one kind each",
      seen["0"] == (0, "KINDS ()") and seen["1"] == (0, "KINDS ('dsa', 'kda')") and
      seen["dsa"] == (0, "KINDS ('dsa',)") and seen["kda"] == (0, "KINDS ('kda',)"), str(seen))
check("9. any other value stops the engine at import", seen["bogus"][0] != 0, str(seen["bogus"]))

# ------------------------------------------------------------------------------------------- 10. the kernels' keys
os.environ.update(K31_FLAGS_FILE="/nonexistent/k31-flags.json", K31_I8_BIG_M_KERNEL="1",
                  K31_BIGM_CFG=os.path.join(HERE, "..", "profiles", "bigm-duo.json"))


class IW:                                               # (w8i.I8W's shape fields)
    def __init__(self, n, k):
        self.N, self.K = n, k


class Lin:                                              # a stand-in linear: y = x @ W^T (the generic path's call)
    def __init__(self, n, k, i8=False, seed=0):
        self.N, self.bias = n, None
        if i8:
            self._k31_i8 = (IW(n, k), n)
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(n, k, generator=g) if k * n <= 1 << 22 else None

    def __call__(self, x):
        return x @ self.W.t(), None


o8, qb8 = Lin(7168, 12288, True), Lin(18432, 1536, True)
ko = {P.lin_key(o8, n) for n in (512, 1024, 2048, 3072, 4096, 8192, 16384)}
check("10. o_proj (int8, 12,288 -> 7,168): one kernel at 512 to 16,384 rows (bigm's unpack)",
      ko == {("i8", "bigm", "unpack", None)}, str(ko))
check("10. q_b_proj (int8, 1,536 -> 18,432): 1,024 rows on another kernel than 4,096; 2,048 on 4,096's",
      P.lin_key(qb8, 1024) != P.lin_key(qb8, 4096) and P.lin_key(qb8, 2048) == P.lin_key(qb8, 4096),
      f"{P.lin_key(qb8, 1024)} / {P.lin_key(qb8, 2048)} / {P.lin_key(qb8, 4096)}")
check("10. formats without a row-count dispatch: one key", P.lin_key(Lin(64, 64), 100) == P.lin_key(Lin(64, 64), 9000))
check("10. a GEMV-size call is another kernel", P.i8_key(IW(7168, 12288), 16) == ("gemv",))

# ------------------------------------------------------------------------------------- 11. the sparse layers' decision
NS = types.SimpleNamespace
said = []
P._E["log"] = said.append


class LS:                                               # a stand-in LockStep
    def __init__(self, me=0, cap=16384, layers=(1, 2, 3, 4)):
        self.me, self.rows, self.serving, self.layers = me, NS(cap=cap), True, list(layers)
        self.j = {L: i for i, L in enumerate(self.layers)}
        self.count_steps, self.begins = False, 0

    def begin_rows(self):
        self.begins += 1


LS0 = LS()
P._E["ls"] = lambda: LS0
P.KINDS = ("dsa", "kda")


def mk_imeta(T, C):
    bt = torch.arange(100, dtype=torch.int32).view(1, 100)
    ch = []
    for q0, q1 in P.subchunks(T, C):
        ch.append(V.DeepseekV32IndexerPrefillChunkMetadata(
            block_table=bt, cu_seqlen_ks=torch.zeros(q1 - q0, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(C - T + q0 + 1, C - T + q1 + 1, dtype=torch.int32),
            cu_seq_lens=torch.tensor([0, C], dtype=torch.int32), token_to_seq=torch.zeros(1, dtype=torch.int32),
            total_seq_lens=C, max_seqlen_k=C, token_start=q0, token_end=q1, num_reqs=1, skip_kv_gather=q0 > 0,
            local_total_seq_lens=C, max_local_total_seq_lens=C))
    return V.DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([C]), max_seq_len=C, slot_mapping=torch.arange(T), num_decodes=0, num_decode_tokens=0,
        num_prefills=1, num_prefill_tokens=T, prefill=V.DeepseekV32IndexerPrefillMetadata(ch, max_prefill_seq_len=C))


def mk_w(mha=False):
    layer = NS(layer_name="L.mla", impl=NS(is_sparse=True, dcp_world_size=1), _use_sparse_mha=lambda md: mha,
               use_pcp=False, use_shardq=False, hisparse_cache=None)
    ix = NS(use_fused_k_insert=True, shardq_layer_name="", use_pcp=False, dcp_world_size=1, k_cache=NS(prefix="L.ix"))
    return NS(q_lora_rank=1536, fuse_qkv_rmsnorm=False, rotary_emb=None, is_sparse=True, indexer=ix, skip_topk=False,
              dcp_q_replicate=False, g_proj=object(), mla_attn=layer, q_b_proj=qb8, o_proj=o8)


def dsa_am(T, C, nd=0, dense=False):
    return {"L.mla": NS(num_actual_tokens=T, num_decode_tokens=nd, num_prefills=1, prefill=NS(use_dense_mha=dense)),
            "L.ix": mk_imeta(T, C)}


if have_v:
    w = mk_w()
    ok = True
    for T, C in ((8192, 32768), (8192, 131072), (8192, 1048576), (16384, 524288), (4096, 131072), (7104, 23490)):
        P.new_forward()
        am = dsa_am(T, C)
        p = P._decide("dsa", w, torch.empty(T, 8), am)
        want_m = P._round_group(T / 2, T, 64)
        ok &= p == (T, want_m, P.n_blocks(T, want_m)) and P.n_blocks(T, want_m) == min(P.BLOCKS, min(want_m, T - want_m) // 512)
    check("11. sparse layers: one prompt piece of 4,096-16,384 rows at 23K-1M keys split at T / 2 on 64 rows (7,104 rows "
          "at 23,490 keys: 3,584, where the plan's only boundary, 5,713, left 1,391 rows to B: RS refused it), with its "
          "Y blocks", ok)
    am = dsa_am(7104, 23490)
    check("11. ... and the boundary rule (K31_PROMPT_ROWS_DSA_CUT=boundary) still gives 5,713 there",
          P.dsa_cut(7104, [c.token_start for c in am["L.ix"].prefill.chunks]) == 5713)
    im = mk_imeta(8192, 1035163)                         # (sub-chunks of 129 rows: 4,096 falls inside one)
    ok, back = True, []
    for me in (0, 1):
        a_, b_ = P.part(me, 8192, 4096)
        cs = P.indexer_rows_meta(im, a_, b_).prefill.chunks
        ok &= cs[0].token_start == 0 and cs[-1].token_end == b_ - a_ and cs[0].skip_kv_gather is False and \
            all(c.skip_kv_gather for c in cs[1:]) and all(c.cu_seqlen_ke.numel() == c.token_end - c.token_start for c in cs)
        back += [c.cu_seqlen_ke + 0 for c in cs]
    ok &= torch.equal(torch.cat(back), torch.cat([c.cu_seqlen_ke for c in im.prefill.chunks]))
    check("11. a cut inside a sub-chunk (8,192 rows at 1,035,163 keys, at 4,096): each station's rows from 0, its first "
          "(partial) sub-chunk gathering, the two stations' row bounds in order the whole call's", ok)
    cases = {"HOME (no lockstep)": None, "decode rows in the step": dsa_am(8192, 32768, nd=3),
             "dense MHA": dsa_am(8192, 32768, dense=True), "2,047 rows": dsa_am(2047, 32768),
             "more rows than the region": dsa_am(16384, 131072)}
    for what, am in cases.items():
        P.new_forward()
        LS0.rows.cap = 8192 if "region" in what else 16384
        get = P._E["ls"]
        if am is None:
            P._E["ls"], am = (lambda: None), dsa_am(8192, 32768)
        T = am["L.mla"].num_actual_tokens
        p = P._decide("dsa", w, torch.empty(T, 8), am)
        P._E["ls"] = get
        check(f"11. not split: {what}", p is None, str(p))
    LS0.rows.cap = 16384
    P.new_forward()
    P.KINDS = ("kda",)
    check("11. not split: K31_PROMPT_ROWS_SPLIT=kda", P._decide("dsa", w, torch.empty(8192, 8), dsa_am(8192, 32768)) is None)
    P.KINDS = ("dsa", "kda")
    P.new_forward()
    p = P._decide("dsa", mk_w(), torch.empty(3072, 8), dsa_am(3072, 131072))
    check("11. not split: 3,072 rows cut at 1,536 (q_b_proj's kernel under 2,048 rows is not the whole call's), said once",
          p is None and any("q_b_proj" in x for x in said), str(said[-1:]))
    P.new_forward()
    p = P._decide("dsa", mk_w(mha=True), torch.empty(8192, 8), dsa_am(8192, 32768))
    check("11. not split: the MLA layer takes dense MHA for these rows", p is None)

# ---------------------------------------------------------------------------------------- 12. the KDA layers' decision


def mk_kda():
    lay = NS(kda_prefill_backend="flashkda", tp_size=1, gemm_rs_ar=None, prefix="L.kda", _k31_rows_conv="three",
             local_projection_size=12288,
             _flashkda_buffer_specs=(((1, 16384, 96, 128), torch.bfloat16), ((8, 96, 128, 128), torch.float32),
                                     ((8, 96, 128, 128), torch.float32), ((64,), torch.uint8)),
             kv_cache=[torch.zeros(4, 3, 36864), torch.zeros(1)], in_proj_qkvgfab=Lin(64, 64), f_b_proj=Lin(64, 64),
             o_proj=o8)
    return lay


def kda_am(T, ckpt=None, spec=0):
    return {"L.kda": NS(num_prefills=1, num_decodes=0, num_spec_decodes=spec, num_actual_tokens=T, checkpoint=ckpt,
                        has_initial_state=torch.tensor([True]), non_spec_query_start_loc=torch.tensor([0, T]),
                        non_spec_state_indices_tensor=torch.tensor([1], dtype=torch.int32))}


lay = mk_kda()
ok = True
for T in (2048, 2112, 2304, 4032, 4096, 6080, 7104, 8192, 16384):
    P.new_forward()
    p = P._decide("kda", lay, torch.empty(T, 8), kda_am(T))
    m = P.kda_cut(T)
    ok &= p == (T, m, P.n_blocks(T, m)) and m % 64 == 0 and m - P.KDA_LEAD - P.CONV_ROWS > 0
check("12. KDA layers: pieces of 2,048-16,384 rows on 64 (8,192, 16,384 and real prompts' last pieces: 2,112, 2,304, "
      "4,032, 6,080, 7,104) split on 64 nearest T / 2 (B's recurrence from 64 rows before the cut)", ok)
w0 = P.rules_word()
P.KDA_SIZES, P.KDA_ALIGN = frozenset({8192, 16384}), 128
P.new_forward()
ok = P._decide("kda", lay, torch.empty(8192, 8), kda_am(8192)) == (8192, 4096, P.n_blocks(8192, 4096))
P.new_forward()
ok &= P._decide("kda", lay, torch.empty(6080, 8), kda_am(6080)) is None and \
    P._E["refused"].get("kda: a piece size the sweep did not pass", 0) >= 1
ok &= P.kda_split_cut(6080) == 3072 and P.kda_split_cut(4032) == 2048 and P.rules_word() != w0
P.KDA_SIZES, P.KDA_ALIGN = None, 64
check("12. K31_PROMPT_ROWS_KDA_SIZES / _ALIGN (U5c's rule): only the listed sizes split, the cut on 128 rows (6,080 -> "
      "3,072, 4,032 -> 2,048), and the settings' checksum (the rows region's handshake) changes with them",
      ok and P.rules_word() == w0)
P.new_forward()
check("12. not split: a piece of 5,000 rows (not a multiple of 64: UR5's two differing rows), the reason counted",
      P._decide("kda", lay, torch.empty(5000, 8), kda_am(5000)) is None and
      P._E["refused"].get("kda: a piece not on 64 rows", 0) >= 1)
for what, am, T in (("a prefix-cache checkpoint inside the piece", kda_am(8192, ckpt=NS(checkpoint_offsets=None)), 8192),
                    ("speculative rows in the step", kda_am(8192, spec=2), 8192), ("2,047 rows", kda_am(2047), 2047)):
    P.new_forward()
    check(f"12. not split: {what}", P._decide("kda", lay, torch.empty(T, 8), am) is None)
check("12. a state of 6,291,456 B and a window of 442,368 B fill the messages exactly",
      P._kda_bytes(lay) == (P.KDA_STATE_BYTES, P.KDA_CONV_BYTES), str(P._kda_bytes(lay)))
lay16 = mk_kda()
lay16.kv_cache = [torch.zeros(4, 7, 36864, dtype=torch.bfloat16), torch.zeros(1)]
check("12. the engine's slot (BF16: vLLM's mamba_cache_dtype auto; 3 + 4 drafts' columns: 516,096 B, which window RS3's "
      "build refused): the window that crosses is the prefill's 3 columns, 221,184 B, within the message",
      P._kda_bytes(lay16) == (P.KDA_STATE_BYTES, 221184), str(P._kda_bytes(lay16)))
P.new_forward()
check("12. ... and such a layer's piece splits (no 'state size' refusal)",
      P._decide("kda", lay16, torch.empty(8192, 8), kda_am(8192)) == (8192, 4096, P.n_blocks(8192, 4096)))
nr = dict(P._E["refused"])
check("12. refusals counted by reason (the lockstep's line shows them)",
      nr.get("kda: a prefix-cache checkpoint inside the piece", 0) >= 1 and nr.get("kda: rows", 0) >= 1 and
      nr.get("dsa: a GEMM's kernel at a part's rows", 0) >= 1 and "refused" not in P.line() and
      "not split" in P.line(), str(nr))

# ------------------------------------------------------------------------------- 13. one decision a forward, the counter
P.new_forward()
am = kda_am(8192)
calls = []
orig_plan = P._plan_kda
P._plan_kda = lambda *a: calls.append(1) or orig_plan(*a)
for _ in range(5):
    P._decide("kda", lay, torch.empty(8192, 8), am)
P.new_forward()
P._decide("kda", lay, torch.empty(8192, 8), am)
P._plan_kda = orig_plan
check("13. the KDA decision made once per forward (5 layers), again after new_forward", len(calls) == 2, str(calls))
LS0.begins = 0
P.new_forward()
P._decide("kda", lay, torch.empty(8192, 8), am)
for idx in (0, 1, 2, 3, 4):
    P._begin(LS0, idx)
first = LS0.begins
P.new_forward()
P._decide("dsa", w, torch.empty(8192, 8), dsa_am(8192, 32768)) if have_v else None
P._begin(LS0, 3)                                         # (a sparse layer 3, after the first MoE layer 1)
second = LS0.begins - first
LS0.layers = [3, 4]
P.new_forward()
P._decide("kda", lay, torch.empty(8192, 8), am)
P._begin(LS0, 3)
third = LS0.begins - first - second
check("13. the counter advanced once in a forward whose first split layer (0) precedes its first MoE layer (1); not "
      "where it follows it (3 after 1); once where it is that layer (3)", (first, second, third) == (1, 0, 1),
      str((first, second, third)))

# ------------------------------------------------------------------------------------- 14. o_proj into Y by blocks
lo = Lin(48, 32, seed=3)
x = torch.randn(1000, 32, generator=torch.Generator().manual_seed(4))
Y = torch.zeros(3000, 48)
sent = []
blocks = P.y_blocks(1200, 2200, 3)
P.o_into(lo, x, Y, 1200, blocks, lambda i: sent.append((i, bool(Y[blocks[i][0]:blocks[i][1]].abs().sum() > 0))))
whole = lo(x)[0]
check("14. o_into (generic): rows [1200, 2200) of Y = the whole call's, the rest untouched; block i posted right after "
      "its rows were written", torch.equal(Y[1200:2200], whole) and float(Y[:1200].abs().sum()) == 0.0 and
      float(Y[2200:].abs().sum()) == 0.0 and sent == [(0, True), (1, True), (2, True)], str(sent))
check("14. Y blocks: 4 a station at 4,096-16,384 rows, fewer below (none under 512 rows)",
      P.n_blocks(8192, 4096) == 4 and P.n_blocks(4096, 2048) == 4 and P.n_blocks(2048, 1024) == 2 and
      P.n_blocks(3072, 1024) == 2 and min(b - a for a, b in P.y_blocks(0, 1024, P.n_blocks(2048, 1024))) >= 512)

print("PROWS CPU: " + ("PASS" if not fails else f"FAIL ({len(fails)}: {', '.join(fails[:4])})"), flush=True)
sys.exit(1 if fails else 0)
