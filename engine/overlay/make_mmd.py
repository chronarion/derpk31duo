"""MM-D (docs/mmd-design.md): overlay/megamoe_k31_mmd from overlay/megamoe_k31_k2's two headers (K2's build, which
make_k2.py writes from the served fork). Every edit is a block between "// MMD>> K31_MM_D" and "// <<MMD" lines;
replaced lines stay, between a block that ends in "#else" and one that starts with "#endif" (tests/test_mm_d_cpu.py).
P0-P2: the table's layout and reader, the scheduler's table path, the dispatch warps (no histogram), C1's all-token
head, the epilogues, the combine and the cleanup from the table. No call takes it yet: the engine sets no MM-D flag
(k31x.write masks it). P3 (prebuilt maps) and the debug check are not here yet. usage: python3 overlay/make_mmd.py overlay/megamoe_k31_k2/include/deep_gemm \
    overlay/megamoe_k31_mmd/include/deep_gemm"""
import os
import sys

base, out = sys.argv[1], sys.argv[2]
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
B, E = "// MMD>> K31_MM_D\n", "// <<MMD\n"


def blk(text):
    return B + text + E


def apply(src, edits, name):
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"{name}: anchor occurs {n} times: {old[:80]!r}"
        src = src.replace(old, new)
    return src


def replace(old, new_text):
    """old's lines kept between a block ending in #else (new_text first) and a block starting with #endif"""
    return blk("#if DRP_MMD\n" + new_text + "#else\n") + old + blk("#endif\n")


# ---------------------------------------------------------------- scheduler
s_edits = []
a = "// TODO: add MegaMoE namespace\nnamespace deep_gemm::sched {\n"
s_edits.append((a, blk(
    "// DerpK31Duo MM-D (docs/mmd-design.md): the kernel header of overlay/megamoe_k31_mmd sets DRP_MMD before it\n"
    "// includes this file; any other kernel that includes it schedules without the task table.\n"
    "#ifndef DRP_MMD\n#define DRP_MMD 0\n#endif\n"
    "#if DRP_MMD\n"
    "namespace deep_gemm::k31mmd {\n"
    "// The task table (k31_engine/mmdtab.py writes and checks the same layout): byte offsets from the table's start\n"
    "constexpr uint32_t kTokSlotsOff = 16;      // u16[16]: token t's picks that have a MegaMoE row (bit k)\n"
    "constexpr uint32_t kRmOff = 64;            // u32[256]: entry i's row (bits 0-15) and token mask (bits 16-31)\n"
    "constexpr uint32_t kSlotsOff = 1088;       // u64[256]: entry i, token t's top-k slot in bits 4t..4t+3\n"
    "constexpr uint32_t kWOff = 3200;           // f32[256][16]: entry i, token t's routing weight (0: not routed)\n"
    "constexpr uint32_t kMaxEntries = 256, kMaxTokens = 16, kTableBytes = 19712;\n"
    "constexpr uint32_t kFreshOff = 48;        // u32: 1 = written for this call (unitk); SM 0 clears it at the end\n"
    "// Where it lives: the layer's K31X block (k31_engine/k31x.py), after C1's clone slots: the MM-D part's static\n"
    "// words and prebuilt maps (1 KB), then the table. The block itself follows the layer's clone table and its tail\n"
    "constexpr uint64_t kK31xOffset = 160ull * 4 * 128 + 4 * 128 + 128;    // sf6.CLONE_BYTES + sf6.TAIL_BYTES\n"
    "constexpr uint64_t kPartOffset = 256 + 160 * 128;                     // k31x.EXT_BYTES\n"
    "constexpr uint64_t kTableOffset = kPartOffset + 1024;\n"
    "constexpr uint32_t kMagic = 0x5831334Bu, kFlag = 16u, kCtlBit = 8u;    // \"K31X\"; k31x.MMD; control word 11\n"
    "\n"
    "// The layer's table when the engine writes one (K31X flag kFlag), else null\n"
    "__device__ __forceinline__ const uint32_t* table(const int* ctl, const bool drp_host) {\n"
    "    if (not drp_host or (static_cast<uint32_t>(__ldg(ctl + 11)) & kCtlBit) == 0u)\n"
    "        return nullptr;\n"
    "    const uint64_t tbl = reinterpret_cast<const uint64_t*>(ctl)[7];\n"
    "    if (tbl == 0)\n"
    "        return nullptr;\n"
    "    const uint32_t* ext = reinterpret_cast<const uint32_t*>(tbl + kK31xOffset);\n"
    "    if (ext[0] != kMagic or (ext[1] & kFlag) == 0u)\n"
    "        return nullptr;\n"
    "    // a call whose path wrote no table (fresh 0: cleared by the last call that read one) runs K2's code\n"
    "    const uint32_t* t = reinterpret_cast<const uint32_t*>(tbl + kK31xOffset + kTableOffset);\n"
    "    return t[kFreshOff / 4] != 0u ? t : nullptr;\n"
    "}\n"
    "// Header: n entries, T tokens, D staged entries (the host lane's pool blocks), the call counter\n"
    "__device__ __forceinline__ uint4 header(const uint32_t* t) {\n"
    "    return *reinterpret_cast<const uint4*>(t);\n"
    "}\n"
    "__device__ __forceinline__ uint32_t row(const uint32_t* t, const uint32_t i) {\n"
    "    return t[kRmOff / 4 + i] & 0xffffu;\n"
    "}\n"
    "__device__ __forceinline__ uint32_t token_mask(const uint32_t* t, const uint32_t i) {\n"
    "    return t[kRmOff / 4 + i] >> 16;\n"
    "}\n"
    "__device__ __forceinline__ uint64_t slots(const uint32_t* t, const uint32_t i) {\n"
    "    return reinterpret_cast<const uint64_t*>(reinterpret_cast<const char*>(t) + kSlotsOff)[i];\n"
    "}\n"
    "__device__ __forceinline__ const float* weights(const uint32_t* t, const uint32_t i) {\n"
    "    return reinterpret_cast<const float*>(reinterpret_cast<const char*>(t) + kWOff) + i * kMaxTokens;\n"
    "}\n"
    "__device__ __forceinline__ uint32_t tok_slots(const uint32_t* t, const uint32_t token) {\n"
    "    return reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(t) + kTokSlotsOff)[token];\n"
    "}\n"
    "// Entry i's combine slot for token m (`none` where m is not routed to it): what allt_slot finds in the ids\n"
    "__device__ __forceinline__ uint32_t slot_of(const uint32_t* t, const uint32_t i, const uint32_t m, const uint32_t none) {\n"
    "    return ((token_mask(t, i) >> m) & 1u) ? static_cast<uint32_t>((slots(t, i) >> (4 * m)) & 15ull) : none;\n"
    "}\n"
    "// The K31X block that holds the table, and C1's per-CTA token map clones in it (k31x.DESC_OFFSET)\n"
    "constexpr uint64_t kDescOffset = 256;\n"
    "constexpr uint32_t kMaxSMs = 160;\n"
    "__device__ __forceinline__ char* ext(const uint32_t* t) {\n"
    "    return const_cast<char*>(reinterpret_cast<const char*>(t)) - kTableOffset;\n"
    "}\n"
    "// MM-D's static part (docs/mmd-design.md 4.4): a key (u64 x 6: the token buffer's base, the four host bases of\n"
    "// control words 2-9, 1 + coded) and five prebuilt tensor maps (the token map re-based to the token buffer; the\n"
    "// host rows' L1 / L1 SF / L2 / L2 SF maps on the host bases), built by a call's CTA 0 for the calls after it\n"
    "constexpr uint32_t kKeyWords = 6, kMapsOff = 128;\n"
    "__device__ __forceinline__ char* part(const uint32_t* t) {\n"
    "    return ext(t) + kPartOffset;\n"
    "}\n"
    "// This lane's key word for the call (lanes 0-5), and whether the stored key is the call's (every lane of the warp)\n"
    "__device__ __forceinline__ uint64_t key_word(const uint32_t lane, const uint64_t token_base, const int* ctl, const bool coded) {\n"
    "    return lane == 0 ? token_base : lane < 5 ? reinterpret_cast<const uint64_t*>(ctl + 2)[lane - 1] :\n"
    "           lane == 5 ? (coded ? 2ull : 1ull) : 0ull;\n"
    "}\n"
    "__device__ __forceinline__ bool key_matches(const uint32_t* t, const uint64_t token_base, const int* ctl, const bool coded) {\n"
    "    const uint32_t lane = threadIdx.x & 31u;\n"
    "    bool ok = true;\n"
    "    if (lane < kKeyWords) {\n"
    "        uint64_t v;\n"
    "        asm volatile(\"ld.acquire.gpu.global.u64 %0, [%1];\" : \"=l\"(v) : \"l\"(reinterpret_cast<const uint64_t*>(part(t)) + lane) : \"memory\");\n"
    "        ok = v == key_word(lane, token_base, ctl, coded);\n"
    "    }\n"
    "    return __all_sync(0xffffffffu, ok);\n"
    "}\n"
    "// P3's build (CTA 0's weight-load warp, when the key is not the call's): the five maps copied from their sources,\n"
    "// re-based to the key's bases, released, then the key. Out of line: it runs once per layer and change of bases\n"
    "__device__ __noinline__ void build_maps(char* p, const uint32_t* s0, const uint32_t* s1, const uint32_t* s2,\n"
    "                                       const uint32_t* s3, const uint32_t* s4, const uint64_t token_base,\n"
    "                                       const int* ctl, const bool coded) {\n"
    "    const uint32_t lane = threadIdx.x & 31u;\n"
    "    uint32_t* pm = reinterpret_cast<uint32_t*>(p + kMapsOff);\n"
    "    pm[0 * 32 + lane] = s0[lane];\n"
    "    pm[1 * 32 + lane] = s1[lane];\n"
    "    pm[2 * 32 + lane] = s2[lane];\n"
    "    pm[3 * 32 + lane] = s3[lane];\n"
    "    pm[4 * 32 + lane] = s4[lane];\n"
    "    __syncwarp();\n"
    "    if (lane < 5) {\n"
    "        asm volatile(\"tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;\"\n"
    "                     :: \"l\"(reinterpret_cast<uint64_t>(pm + lane * 32)), \"l\"(key_word(lane, token_base, ctl, coded)) : \"memory\");\n"
    "    }\n"
    "    __syncwarp();\n"
    "    asm volatile(\"fence.proxy.tensormap::generic.release.gpu;\" ::: \"memory\");\n"
    "    __syncwarp();\n"
    "    if (lane < kKeyWords) {\n"
    "        asm volatile(\"st.release.gpu.global.u64 [%0], %1;\"\n"
    "                     :: \"l\"(reinterpret_cast<uint64_t*>(p) + lane), \"l\"(key_word(lane, token_base, ctl, coded)) : \"memory\");\n"
    "    }\n"
    "    __syncwarp();\n"
    "}\n"
    "// Staged-last (docs/mmd-design.md 9, K31X flag kLateFlag): the table's last `late` entries are staging rows that the\n"
    "// late stager may still be copying. The stager writes the call counter into `go` after its own dependency wait\n"
    "// (MegaMoE starts on it instead of the stager's grid) and into `ready` once every record of the call is in its rows\n"
    "// (a late entry's tasks wait for it). The static part keeps the counter of the last call that started on go.\n"
    "constexpr uint32_t kLateOff = 52, kGoOff = 56, kReadyOff = 60;    // table words\n"
    "constexpr uint32_t kConsumedOff = 64, kStagerSmsOff = 68, kFallbackOff = 72;   // static words (part + offset)\n"
    "constexpr uint32_t kLateFlag = 32u;                                // k31x.MMD_LATE\n"
    "constexpr uint64_t kGoBoundNs = 200000ull;                         // then the grid's completion (counted)\n"
    "__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {\n"
    "    uint32_t v;\n"
    "    asm volatile(\"ld.acquire.gpu.global.u32 %0, [%1];\" : \"=r\"(v) : \"l\"(p) : \"memory\");\n"
    "    return v;\n"
    "}\n"
    "__device__ __forceinline__ uint64_t gtimer() {\n"
    "    uint64_t t;\n"
    "    asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t));\n"
    "    return t;\n"
    "}\n"
    "__device__ __forceinline__ uint32_t* sword(const uint32_t* t, const uint32_t off) {\n"
    "    return reinterpret_cast<uint32_t*>(part(t) + off);\n"
    "}\n"
    "// The table of a staged-last layer, before the dependency wait: the control block's magic and word 11, the K31X\n"
    "// block's address and flags are written once at load (sf6rows.attach, k31x.write), so they need no wait\n"
    "__device__ __forceinline__ const uint32_t* late_table(const int* ctl) {\n"
    "    if (ctl == nullptr or __ldg(ctl) != 0x53505244 or (static_cast<uint32_t>(__ldg(ctl + 11)) & kCtlBit) == 0u)\n"
    "        return nullptr;\n"
    "    const uint64_t tbl = reinterpret_cast<const uint64_t*>(ctl)[7];\n"
    "    if (tbl == 0)\n"
    "        return nullptr;\n"
    "    const uint32_t* x = reinterpret_cast<const uint32_t*>(tbl + kK31xOffset);\n"
    "    if (x[0] != kMagic or (x[1] & (kFlag | kLateFlag)) != (kFlag | kLateFlag))\n"
    "        return nullptr;\n"
    "    return reinterpret_cast<const uint32_t*>(tbl + kK31xOffset + kTableOffset);\n"
    "}\n"
    "// The start of a staged-last call: one poller waits until the stager's go word differs from the last call's\n"
    "// counter, the CTA's nwait threads meet on barrier 15 (dsv41 R1's form), and on a timeout (a call path that ran no\n"
    "// late stager) every thread waits for the grid instead. Returns whether the call started on go.\n"
    "__device__ __forceinline__ bool late_start(const uint32_t* t, const uint32_t nwait, const bool poller) {\n"
    "    uint32_t fail = 0u;\n"
    "    if (poller) {\n"
    "        const uint32_t last = *const_cast<volatile const uint32_t*>(sword(t, kConsumedOff));\n"
    "        const uint64_t t0 = gtimer();\n"
    "        while (ld_acq(t + kGoOff / 4) == last) {\n"
    "            if (gtimer() - t0 > kGoBoundNs) { fail = 1u; atomicAdd(sword(t, kFallbackOff), 1u); break; }\n"
    "            __nanosleep(100);\n"
    "        }\n"
    "    }\n"
    "    uint32_t any_fail;\n"
    "    asm volatile(\"{\\n .reg .pred p, q;\\n setp.ne.u32 p, %1, 0;\\n barrier.cta.red.or.pred q, 15, %2, p;\\n\"\n"
    "                 \" selp.u32 %0, 1, 0, q;\\n}\" : \"=r\"(any_fail) : \"r\"(fail), \"r\"(nwait) : \"memory\");\n"
    "    if (any_fail == 0u) {\n"
    "        asm volatile(\"fence.proxy.async.global;\" ::: \"memory\");\n"
    "        return true;\n"
    "    }\n"
    "    cudaGridDependencySynchronize();\n"
    "    return false;\n"
    "}\n"
    "// A late entry's first task on this CTA: lane 0 waits until the stager's ready word holds the call's counter\n"
    "__device__ __forceinline__ void wait_ready(const uint32_t* t, const uint32_t seq) {\n"
    "    if ((threadIdx.x & 31u) == 0u) {\n"
    "        const uint64_t t0 = gtimer();\n"
    "        while (ld_acq(t + kReadyOff / 4) != seq) {\n"
    "            if (gtimer() - t0 > 2000000000ull) {\n"
    "                printf(\"DERPSEEK MegaMoE (MM-D late): no ready word for call %u (block %u)\\n\", seq, blockIdx.x);\n"
    "                asm volatile(\"trap;\");\n"
    "            }\n"
    "        }\n"
    "        asm volatile(\"fence.proxy.async.global;\" ::: \"memory\");   // the TMA loads after it read the rows\n"
    "    }\n"
    "    __syncwarp();\n"
    "}\n"
    "// Row r's entry (n: none): the HBM rows' run [0, n - late) ascends, then the staging rows' [n - late, n)\n"
    "__device__ __forceinline__ uint32_t find(const uint32_t* t, const uint32_t n, const uint32_t late, const uint32_t r) {\n"
    "    for (uint32_t run = 0; run < 2; ++ run) {\n"
    "        uint32_t lo = run == 0 ? 0u : n - late, hi = run == 0 ? n - late : n;\n"
    "        while (lo < hi) {\n"
    "            const uint32_t mid = (lo + hi) / 2;\n"
    "            if (row(t, mid) < r) lo = mid + 1; else hi = mid;\n"
    "        }\n"
    "        if (lo < (run == 0 ? n - late : n) and row(t, lo) == r)\n"
    "            return lo;\n"
    "    }\n"
    "    return n;\n"
    "}\n"
    "}  // namespace deep_gemm::k31mmd\n"
    "#endif\n") + a))

a = ("    CUTLASS_DEVICE void use_local_counts(const uint32_t* counts, const uint32_t* ready) {\n"
     "        fd_counts = counts;\n"
     "        fd_ready = ready;\n"
     "    }\n")
s_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "    // MM-D: the call's task table (null: the counts). Its entries are the call's pool blocks, one each (T <= 16 =\n"
    "    // BLOCK_M), in ascending row order: the order the counts give them\n"
    "    const uint32_t* mmd_tbl = nullptr;\n"
    "    uint32_t mmd_n = 0, mmd_t = 0, mmd_expect_t = 0;\n"
    "    uint32_t mmd_skip = 0;            // staged-last: the late stager's clusters, left out of the fair first wave\n"
    "    CUTLASS_DEVICE void use_table(const uint32_t* tbl, const uint32_t num_tokens) {\n"
    "        mmd_tbl = tbl;\n"
    "        mmd_expect_t = num_tokens;\n"
    "    }\n"
    "#endif\n")))

a = ("    CUTLASS_DEVICE void fetch_expert_recv_count(const bool counts_ready = false) {\n"
     "        if (fd_counts != nullptr) {\n")
first, rest = a.split("\n", 1)
s_edits.append((a, first + "\n" + blk(
    "#if DRP_MMD\n"
    "        uint32_t mmd_host_blocks = 0;\n"
    "        if (mmd_tbl != nullptr) {\n"
    "            // MM-D: the header instead of the counts (no ready flag: unitk wrote the table before this call's\n"
    "            // dependency wait); the nine count registers stay zero\n"
    "            const uint4 h = k31mmd::header(mmd_tbl);\n"
    "            // the dispatch warps' ready flag: the token scales' copy into ring block 0 is in place (the first L1\n"
    "            // task loads it); the dispatch warps themselves pass counts_ready\n"
    "            if (not counts_ready and fd_ready != nullptr) {\n"
    "                const uint64_t t0 = drp_now();\n"
    "                while (*fd_ready == 0) {\n"
    "                    if (drp_now() - t0 > DRP_SPIN_NS) {\n"
    "                        if (ptx::get_lane_idx() == 0)\n"
    "                            printf(\"DERPSEEK MegaMoE (MM-D) stuck waiting for the scales' copy: block %u\\n\", blockIdx.x);\n"
    "                        asm volatile(\"trap;\");\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            mmd_n = h.x;\n"
    "            mmd_t = h.y;\n"
    "            mmd_host_blocks = h.z;\n"
    "            if (mmd_t != mmd_expect_t or mmd_n > k31mmd::kMaxEntries) {   // a table that is not this call's\n"
    "                if (ptx::get_lane_idx() == 0)\n"
    "                    printf(\"DERPSEEK MegaMoE (MM-D): the task table is not this call's (T %u, the table's %u, %u entries)\\n\",\n"
    "                           mmd_expect_t, mmd_t, mmd_n);\n"
    "                asm volatile(\"trap;\");\n"
    "            }\n"
    "        } else\n"
    "#endif\n") + rest))

s_edits.append(("        num_total_m_blocks = get_num_total_pool_blocks();\n", replace(
    "        num_total_m_blocks = get_num_total_pool_blocks();\n",
    "        num_total_m_blocks = mmd_tbl != nullptr ? mmd_n : get_num_total_pool_blocks();\n")))

s_edits.append(("            const uint32_t host_blocks = get_pool_block_offset(drp_num_host);\n", replace(
    "            const uint32_t host_blocks = get_pool_block_offset(drp_num_host);\n",
    "            const uint32_t host_blocks = mmd_tbl != nullptr ? mmd_host_blocks : get_pool_block_offset(drp_num_host);\n")))

a = "        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);\n"
s_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "        if (mmd_tbl != nullptr) {\n"
    "            // MM-D: pool block m_block_idx is entry m_block_idx: its row, one m block, every token of the call\n"
    "            // (the all-token head reads them in place)\n"
    "            result.local_expert_idx = k31mmd::row(mmd_tbl, m_block_idx);\n"
    "            result.valid_m = mmd_t;\n"
    "            return result;\n"
    "        }\n"
    "#endif\n")))

a = "        const uint32_t fair_clusters = kNumSMs / 2 - (drp_active ? drp_lane_n : 0u);\n"
s_edits.append((a, replace(a,
    "        // (MM-D staged-last: the clusters on the late stager's SMs start when it ends)\n"
    "        const uint32_t fair_clusters = kNumSMs / 2 - (drp_active ? drp_lane_n : 0u) - mmd_skip;\n")))

# ---------------------------------------------------------------- kernel
k_edits = []
a = "#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif\n// <<K2\n"
k_edits.append((a, a + blk(
    "// DerpK31Duo MM-D (docs/mmd-design.md): MegaMoE's decode build on K2. A decode call (fast dispatch, BLOCK_M 16,\n"
    "// at most 16 rows, no fused shared expert) of a layer whose K31X block carries the MM-D flag reads unitk's task\n"
    "// table: no histogram, no prefix sums, no pulls (C1's all-token head), and its epilogues, combine and cleanup read\n"
    "// the table. Every other call runs K2's code. The lines between \"// MMD>> K31_MM_D\" and \"// <<MMD\" are MM-D's;\n"
    "// without them both headers are overlay/megamoe_k31_k2's (tests/test_mm_d_cpu.py). The engine sets no flag yet.\n"
    "#ifndef DRP_MMD\n#define DRP_MMD 1\n#endif\n"
    "#ifndef DRP_MMD_CHECK\n#define DRP_MMD_CHECK 0\n#endif\n"
    "#if DRP_MMD and not (DRP_K2 & 8)\n#error \"MM-D's combine sits on K2's (DRP_K2 bit 8)\"\n#endif\n")))

a = "    const bool fast_dispatch = kFastDispatchPossible and num_tokens <= 64;\n"
k_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "    // MM-D: the layer's task table for a decode call in its scope (control words read after the dependency wait)\n"
    "    const uint32_t* const mmd_tbl = fast_dispatch and not kHasShared and BLOCK_M == 16 and num_tokens <= 16 ?\n"
    "        k31mmd::table(cumulative_local_expert_recv_stats, drp_host) : nullptr;\n"
    "#endif\n")))

a = "    const bool allt_head = kHasShared and fast_dispatch and BLOCK_M == 16 and num_tokens <= 16;\n"
k_edits.append((a, replace(a,
    "    // MM-D: a call with a task table takes C1's all-token head (the routed first GEMM reads every token in place)\n"
    "    const bool allt_head = (kHasShared or mmd_tbl != nullptr) and fast_dispatch and BLOCK_M == 16 and num_tokens <= 16;\n")))

a = "    if (fast_dispatch)\n        scheduler.use_local_counts(fd_counts, fd_ready);\n"
k_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "    if (mmd_tbl != nullptr)\n"
    "        scheduler.use_table(mmd_tbl, num_tokens);\n"
    "    // staged-last: a cluster with a CTA on one of the late stager's SMs starts when it ends; its S CTAs can hold up to\n"
    "    // S clusters (a lower target only ends the wait sooner)\n"
    "    if (mmd_tbl != nullptr and mmd_go_ok)\n"
    "        scheduler.mmd_skip = cute::min(*k31mmd::sword(mmd_tbl, k31mmd::kStagerSmsOff), kNumSMs / 2 - 1u);\n"
    "#endif\n")))

a = ("    if (not early_shared_weights or\n"
     "        (warp_idx != kNumDispatchWarps + 1 and warp_idx != kNumDispatchWarps + 3))\n"
     "        w6p3::dep_wait(w6c11, r1_flag, kNumThreads - (early_shared_weights ? 64u : 0u),\n")
k_edits.append((a, blk(
    "#if DRP_MMD\n"
    "    // MM-D staged-last (docs/mmd-design.md 9): a decode call of a staged-last layer starts on the late stager's go word,\n"
    "    // not on its grid's completion (the stager is this call's PDL primary; its CTAs are resident before ours)\n"
    "    const uint32_t* const mmd_late_t = (kNumRanks == 1 and not kHasShared and BLOCK_M == 16 and num_tokens <= 16) ?\n"
    "        k31mmd::late_table(cumulative_local_expert_recv_stats) : nullptr;\n"
    "    bool mmd_go_ok = false;\n"
    "    if (mmd_late_t != nullptr)\n"
    "        mmd_go_ok = k31mmd::late_start(mmd_late_t, kNumThreads, warp_idx == 0 and ptx::get_lane_idx() == 0);\n"
    "    else\n"
    "#endif\n") + a))

# dispatch warps: the scales' copy for every all-token call without a shared expert (C1), no histogram
a = "            const bool drp_sf6_allt = drp_sf6 and allt_head;\n"
k_edits.append((a, replace(a,
    "            // (MM-D, as C1: an all-token call without a shared expert copies them too, + E0 only if coded)\n"
    "            const bool drp_sf6_allt = allt_head and (drp_sf6 or mmd_tbl != nullptr);\n")))
a = "            for (uint32_t i = thread_idx; i < num_tokens * kNumTopk; i += kNumDispatchThreads) {\n"
k_edits.append((a, blk("#if DRP_MMD\n            if (mmd_tbl == nullptr)        // MM-D: the table is the count\n#endif\n") + a))
a = "                            drp_sf6_w[it] + derpseek_sf6::kE0Word;\n"
k_edits.append((a, replace(a, "                            drp_sf6_w[it] + drp_sf6_word;   // (MM-D / C1: + E0 only if the call is coded)\n")))
a = ("                asm volatile(\"fence.proxy.async.global;\" ::: \"memory\");   // this CTA's own TMA reads the copy "
     "(every SM writes the same words): a proxy fence, not a GPU-scope one\n            }\n")
k_edits.append((a, a + blk(
    "#if DRP_MMD and DRP_MMD_CHECK\n"
    "            // MM-D debug check (DRP_MMD_CHECK=1, tests/fork/mmd_test.py): SM 0 checks the task table against the index\n"
    "            // half: every pick with a row sits in its entry (token bit, slot nibble, the same weight bits) and the\n"
    "            // token's slot mask; the entries hold no other token\n"
    "            if (mmd_tbl != nullptr and sm_idx == 0) {\n"
    "                const uint32_t n = k31mmd::header(mmd_tbl).x;\n"
    "                uint32_t picks = 0;\n"
    "                for (uint32_t i = thread_idx; i < num_tokens * kNumTopk; i += kNumDispatchThreads) {\n"
    "                    const int64_t r = fd_topk[i];\n"
    "                    const uint32_t t = i / kNumTopk, k = i % kNumTopk;\n"
    "                    bool ok = ((k31mmd::tok_slots(mmd_tbl, t) >> k) & 1u) == (r >= 0 ? 1u : 0u);\n"
    "                    if (r >= 0) {\n"
    "                        // the entries' rows ascend in two runs (staged-last: the staging rows' entries last)\n"
    "                        const uint32_t lo = k31mmd::find(mmd_tbl, n, mmd_tbl[k31mmd::kLateOff / 4], static_cast<uint32_t>(r));\n"
    "                        ok &= lo < n and k31mmd::row(mmd_tbl, lo) == static_cast<uint32_t>(r) and\n"
    "                              k31mmd::slot_of(mmd_tbl, lo, t, kNumTopk) == k and\n"
    "                              __float_as_uint(k31mmd::weights(mmd_tbl, lo)[t]) ==\n"
    "                              __float_as_uint(buffer.input_topk_weights_buffer.get_base_ptr<float>()[i]);\n"
    "                        ++ picks;\n"
    "                    }\n"
    "                    if (not ok) {\n"
    "                        printf(\"DERPSEEK MegaMoE (MM-D check): pick %u (token %u slot %u row %lld) is not in the table\\n\",\n"
    "                               i, t, k, static_cast<long long>(r));\n"
    "                        asm volatile(\"trap;\");\n"
    "                    }\n"
    "                }\n"
    "                // the entries' token bits less the picks, summed over the four dispatch warps in fd_counts[0] (no\n"
    "                // histogram under MM-D: the word is free); 0 when no entry holds a token it was not picked by\n"
    "                uint32_t bits = 0;\n"
    "                for (uint32_t e = thread_idx; e < n; e += kNumDispatchThreads)\n"
    "                    bits += __popc(k31mmd::token_mask(mmd_tbl, e));\n"
    "                atomicAdd_block(fd_counts, bits - picks);\n"
    "                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);\n"
    "                if (thread_idx == 0 and fd_counts[0] != 0u) {\n"
    "                    printf(\"DERPSEEK MegaMoE (MM-D check): the entries hold %d token bits more than the picks\\n\",\n"
    "                           static_cast<int>(fd_counts[0]));\n"
    "                    asm volatile(\"trap;\");\n"
    "                }\n"
    "            }\n"
    "#endif\n")))

# SM 0's cleanup: the table is spent (every CTA read its fresh word at entry, before the epilogue's grid sync)
a = "            // SM 0: clear expert send count and schedule task counters\n"
k_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "            if (mmd_tbl != nullptr and thread_idx == 0)\n"
    "                *const_cast<volatile uint32_t*>(mmd_tbl + k31mmd::kFreshOff / 4) = 0u;\n"
    "            if (mmd_tbl != nullptr and mmd_go_ok and thread_idx == 0)   // staged-last: the next call waits for a newer go\n"
    "                *const_cast<volatile uint32_t*>(k31mmd::sword(mmd_tbl, k31mmd::kConsumedOff)) = mmd_tbl[3];\n"
    "#endif\n")))
# cleanup: the entries' pool blocks and the rows' residency counts
a = "            // Other SMs: clean blocks\n"
k_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "            if (mmd_tbl != nullptr) {\n"
    "                // MM-D: entry i is pool block i: its four ring words, and its row's tokens into the residency counts.\n"
    "                // Fast dispatch writes no send or recv count words, so nothing else needs clearing\n"
    "                const uint32_t mmd_n = k31mmd::header(mmd_tbl).x;\n"
    "                for (uint32_t i = sm_idx - 1; i < mmd_n; i += kNumSMs - 1) {\n"
    "                    if (thread_idx == 0 and drp_recv_stats != nullptr)\n"
    "                        ptx::red_add(drp_recv_stats + k31mmd::row(mmd_tbl, i), static_cast<int>(__popc(k31mmd::token_mask(mmd_tbl, i))));\n"
    "                    const uint32_t rb = i % kNumRingBlocks;\n"
    "                    if (thread_idx == 1) *workspace.get_l1_full_count_ptr(rb) = 0;\n"
    "                    if (thread_idx == 2) *workspace.get_l1_empty_count_ptr(rb) = 0;\n"
    "                    if (thread_idx == 3) *workspace.get_l2_full_mask_ptr(rb) = 0;\n"
    "                    if (thread_idx == 4) *workspace.get_l2_empty_count_ptr(rb) = 0;\n"
    "                }\n"
    "                __syncwarp();\n"
    "            } else\n"
    "#endif\n")))

# the token loads: C1's per-CTA clone of the L1 token map, re-based to the input token buffer (P3: prebuilt)
a = "        // GEMM TMA load warp for tokens with SFA\n        task_info_t task_info;\n"
k_edits.append((a, blk(
    "#if DRP_MMD\n"
    "        // MM-D (C1's code; P3 prebuilds it): the all-token head reads the call's tokens where the launcher put them,\n"
    "        // the input token buffer, through this CTA's clone of the L1 token map re-based there (in the layer's K31X block)\n"
    "        const cute::TmaDescriptor* mmd_allt_map = &tensor_map_shared_l1_acts;\n"
    "        bool mmd_prebuilt = false;\n"
    "        if constexpr (not kHasShared) {\n"
    "            if (allt_head) {   // P3: the layer's prebuilt token map, when it was built for this call's bases\n"
    "                const uint64_t tb = reinterpret_cast<uint64_t>(buffer.input_token_buffer.get_data_buffer(0).get_base_ptr());\n"
    "                mmd_prebuilt = k31mmd::key_matches(mmd_tbl, tb, cumulative_local_expert_recv_stats, drp_sf6);\n"
    "                if (mmd_prebuilt) {\n"
    "                    mmd_allt_map = reinterpret_cast<const cute::TmaDescriptor*>(k31mmd::part(mmd_tbl) + k31mmd::kMapsOff);\n"
    "                    if (ptx::get_lane_idx() == 0)\n"
    "                        ptx::tensor_map_acquire_gpu(mmd_allt_map);\n"
    "                    __syncwarp();\n"
    "                }\n"
    "            }\n"
    "            if (allt_head and not mmd_prebuilt) {\n"
    "                DG_STATIC_ASSERT(kNumSMs <= k31mmd::kMaxSMs, \"Invalid K31X clone slots\");\n"
    "                cute::TmaDescriptor* clone = reinterpret_cast<cute::TmaDescriptor*>(\n"
    "                    k31mmd::ext(mmd_tbl) + k31mmd::kDescOffset) + blockIdx.x;\n"
    "                const uint32_t lane = ptx::get_lane_idx();\n"
    "                reinterpret_cast<uint32_t*>(clone)[lane] = reinterpret_cast<const uint32_t*>(&tensor_map_l1_acts)[lane];\n"
    "                __syncwarp();\n"
    "                if (lane == 0) {\n"
    "                    const uint64_t base = reinterpret_cast<uint64_t>(buffer.input_token_buffer.get_data_buffer(0).get_base_ptr());\n"
    "                    asm volatile(\"tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;\"\n"
    "                                 :: \"l\"(reinterpret_cast<uint64_t>(clone)), \"l\"(base) : \"memory\");\n"
    "                }\n"
    "                __syncwarp();\n"
    "                ptx::tensor_map_release_gpu();\n"
    "                if (lane == 0)\n"
    "                    ptx::tensor_map_acquire_gpu(clone);\n"
    "                __syncwarp();\n"
    "                mmd_allt_map = clone;\n"
    "            }\n"
    "        }\n"
    "#endif\n") + a))
a = ("            const auto tensor_map_a_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? "
     "(allt_head ? &tensor_map_shared_l1_acts : &tensor_map_l1_acts) :\n")
k_edits.append((a, replace(a,
    "            const auto tensor_map_a_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? "
    "(allt_head ? mmd_allt_map : &tensor_map_l1_acts) :\n")))
a = ("            const auto tensor_map_sfa_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? "
     "(allt_head and not drp_sf6 ? &tensor_map_shared_l1_acts_sf : &tensor_map_l1_acts_sf) :\n")
k_edits.append((a, replace(a,
    "            // (MM-D, as C1: without a shared expert always the copy in ring block 0)\n"
    "            const auto tensor_map_sfa_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? "
    "(allt_head and not drp_sf6 and kHasShared ? &tensor_map_shared_l1_acts_sf : &tensor_map_l1_acts_sf) :\n")))

# weight-load warp (P3): the layer's prebuilt host-row maps when the key is the call's; else the per-CTA clones, and
# CTA 0 builds the prebuilt set for the calls after this one
a = ("        if (drp_host) {\n"
     "            DG_STATIC_ASSERT(kNumSMs <= derpseek_host::kMaxSMs, \"Invalid Derpseek host-map table\");\n")
k_edits.append((a, blk(
    "#if DRP_MMD\n"
    "        bool mmd_pre_b = false;\n"
    "        if (mmd_tbl != nullptr) {      // P3: the prebuilt host-row maps, when they were built for this call's bases\n"
    "            const uint64_t tb = reinterpret_cast<uint64_t>(buffer.input_token_buffer.get_data_buffer(0).get_base_ptr());\n"
    "            mmd_pre_b = k31mmd::key_matches(mmd_tbl, tb, cumulative_local_expert_recv_stats, drp_sf6);\n"
    "            if (mmd_pre_b) {\n"
    "                drp_desc = reinterpret_cast<cute::TmaDescriptor*>(k31mmd::part(mmd_tbl) + k31mmd::kMapsOff) + 1;\n"
    "                if (ptx::get_lane_idx() < 4)\n"
    "                    ptx::tensor_map_acquire_gpu(drp_desc + ptx::get_lane_idx());\n"
    "                __syncwarp();\n"
    "            }\n"
    "        }\n"
    "#endif\n") + replace(a,
    "        if (drp_host and not mmd_pre_b) {\n"
    "            DG_STATIC_ASSERT(kNumSMs <= derpseek_host::kMaxSMs, \"Invalid Derpseek host-map table\");\n")))
a = ("            if (lane < 4)\n"
     "                ptx::tensor_map_acquire_gpu(drp_desc + lane);\n"
     "            __syncwarp();\n"
     "        }\n")
k_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "        if (mmd_tbl != nullptr and not mmd_pre_b and blockIdx.x == 0) {\n"
    "            // P3: CTA 0 builds the layer's prebuilt maps for the calls after this one (this call's CTAs cloned their\n"
    "            // own above): the token map and the four host-row maps, from the same sources as the clones\n"
    "            k31mmd::build_maps(k31mmd::part(mmd_tbl),\n"
    "                reinterpret_cast<const uint32_t*>(&tensor_map_l1_acts), reinterpret_cast<const uint32_t*>(&tensor_map_l1_weights),\n"
    "                reinterpret_cast<const uint32_t*>(drp_sf6 ? drp_sf6_maps : &tensor_map_l1_weights_sf),\n"
    "                reinterpret_cast<const uint32_t*>(&tensor_map_l2_weights),\n"
    "                reinterpret_cast<const uint32_t*>(drp_sf6 ? drp_sf6_maps + 1 : &tensor_map_l2_weights_sf),\n"
    "                reinterpret_cast<uint64_t>(buffer.input_token_buffer.get_data_buffer(0).get_base_ptr()),\n"
    "                cumulative_local_expert_recv_stats, drp_sf6);\n"
    "        }\n"
    "#endif\n")))

a = ("        task_info_t task_info;\n"
     "        while (scheduler.get_next_task(task_info)) {\n"
     "            if (allt_head and not task_info.is_shared())\n"
     "                task_info.valid_m = num_tokens;\n"
     "            const bool drp_row = drp_host and not task_info.is_shared() and task_info.local_expert_idx < drp_num_host;\n")
k_edits.append((a, blk(
    "#if DRP_MMD\n"
    "        // staged-last: the entries from here on are the late ones (n: none)\n"
    "        const uint32_t mmd_late_from = (mmd_tbl != nullptr and mmd_go_ok) ? mmd_tbl[0] - mmd_tbl[k31mmd::kLateOff / 4] : 0xffffffffu;\n"
    "        bool mmd_ready_seen = false;\n"
    "#endif\n") + a))

a = ("            const bool drp_row = drp_host and not task_info.is_shared() and task_info.local_expert_idx < drp_num_host;\n"
     "            const uint32_t drp_expert_idx = (drp_host and not task_info.is_shared() and not drp_row) ?\n")
k_edits.append((a, blk(
    "#if DRP_MMD\n"
    "            // staged-last: the first task of a late entry on this CTA waits for the stager's ready word (the rows it\n"
    "            // loads are the call's staged records); the HBM entries' tasks went before it\n"
    "            if (not mmd_ready_seen and mmd_tbl != nullptr and mmd_go_ok and not task_info.is_shared() and\n"
    "                task_info.pool_block_idx >= mmd_late_from) {\n"
    "                k31mmd::wait_ready(mmd_tbl, mmd_tbl[3]);\n"
    "                mmd_ready_seen = true;\n"
    "            }\n"
    "#endif\n") + a))
# L1 epilogue: the entry's weight row
a = ("                                const uint32_t slot = allt_slot(token, task_info.local_expert_idx);\n"
     "                                stored_cached_weight = slot < kNumTopk ?\n"
     "                                    buffer.input_topk_weights_buffer.get_base_ptr<float>()[token * kNumTopk + slot] : 0.0f;\n")
k_edits.append((a, replace(a,
    "                                // MM-D: entry (pool block) i's weight of this token: the same float, 0 where not routed\n"
    "                                if (mmd_tbl != nullptr) {\n"
    "                                    stored_cached_weight = token < k31mmd::kMaxTokens ?\n"
    "                                        k31mmd::weights(mmd_tbl, task_info.pool_block_idx)[token] : 0.0f;\n"
    "                                } else {\n"
    "                                const uint32_t slot = allt_slot(token, task_info.local_expert_idx);\n"
    "                                stored_cached_weight = slot < kNumTopk ?\n"
    "                                    buffer.input_topk_weights_buffer.get_base_ptr<float>()[token * kNumTopk + slot] : 0.0f;\n"
    "                                }\n")))

# L2 epilogue: the row's combine slot
a = "                                    allt_slot(m_idx_in_block, task_info.local_expert_idx)) :\n"
k_edits.append((a, replace(a,
    "                                    (mmd_tbl != nullptr ? k31mmd::slot_of(mmd_tbl, task_info.pool_block_idx, m_idx_in_block, kNumTopk) :\n"
    "                                     allt_slot(m_idx_in_block, task_info.local_expert_idx))) :\n")))

# combine: the token's slot mask from the table (K2 bit 8's preload and item code)
a = ("            k2_ids0 = static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()"
     "[(k2_item0 / k2_num_pieces) * kNumTopk + lane_idx]);\n")
k_edits.append((a, a + blk(
    "#if DRP_MMD\n"
    "        // MM-D: the first item's slot mask instead (the same bits as the ballot of its ids)\n"
    "        const uint32_t mmd_mask0 = mmd_tbl != nullptr and k2_item0 < num_tokens * k2_num_pieces ?\n"
    "            k31mmd::tok_slots(mmd_tbl, k2_item0 / k2_num_pieces) : 0u;\n"
    "#endif\n")))
a = ("                const int stored_topk_slot_idx = lane_idx < kNumTopk ? (item == k2_item0 ? k2_ids0 :\n"
     "                    static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx])) :\n"
     "                    (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);\n"
     "                const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);\n")
k_edits.append((a, replace(a,
    "                // MM-D: the token's slot mask from the table, no id loads\n"
    "                uint32_t total_mask;\n"
    "                if (mmd_tbl != nullptr) {\n"
    "                    total_mask = item == k2_item0 ? mmd_mask0 : k31mmd::tok_slots(mmd_tbl, token_idx);\n"
    "                } else {\n"
    "                const int stored_topk_slot_idx = lane_idx < kNumTopk ? (item == k2_item0 ? k2_ids0 :\n"
    "                    static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx])) :\n"
    "                    (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);\n"
    "                total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);\n"
    "                }\n")))


for rel, edits in ((SCHED, s_edits), (IMPLS, k_edits)):
    src = open(os.path.join(base, rel)).read()
    dst = apply(src, edits, rel)
    os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
    open(os.path.join(out, rel), "w").write(dst)
    print(f"{rel}: {len(edits)} edits, {src.count(chr(10))} -> {dst.count(chr(10))} lines")
