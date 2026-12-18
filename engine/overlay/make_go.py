"""K31_MM_GO (docs/hq.md, "MegaMoE by words"): overlay/megamoe_k31_go from overlay/megamoe_k31_k2's two headers. Every
edit is a block between "// GO>> K31_MM_GO" and "// <<GO" lines; replaced lines stay, between a block that ends in
"#else" and one that starts with "#endif" (tests/test_mm_go_cpu.py). With DRP_GO 0, and in every call whose control
word 11 has no bit 4, the kernel is K2's.
usage: python3 overlay/make_go.py overlay/megamoe_k31_k2/include/deep_gemm overlay/megamoe_k31_go/include/deep_gemm"""
import os
import sys

base, out = sys.argv[1], sys.argv[2]
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
B, E = "// GO>> K31_MM_GO\n", "// <<GO\n"


def blk(text):
    return B + text + E


def apply(src, edits, name):
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"{name}: anchor occurs {n} times: {old[:90]!r}"
        src = src.replace(old, new)
    return src


def replace(old, new_text):
    """old's lines kept between a block ending in #else (new_text first) and a block starting with #endif"""
    return blk("#if DRP_GO\n" + new_text + "#else\n") + old + blk("#endif\n")


# ------------------------------------------------------------------------------------------------ the scheduler
s = []
a = "#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif\n// <<K2\n\n#include <cutlass/arch/barrier.h>\n"
s.append((a, a.replace("// <<K2\n\n", "// <<K2\n" + blk(
    "// DerpK31Duo K31_MM_GO: the kernel header of overlay/megamoe_k31_go sets DRP_GO before it includes this file; any other\n"
    "// kernel that includes it schedules without it.\n"
    "#ifndef DRP_GO\n#define DRP_GO 0\n#endif\n") + "\n")))

a = "        drp_lane_n = lane_n;\n    }\n"
s.append((a, a + blk(
    "#if DRP_GO\n"
    "    // K31_MM_GO: the bank's first go_rows rows hold a call's staged experts, whose weights may come late: their tasks are\n"
    "    // claimed last, by every cluster, from two counters of their own (the host lane's). In the pool they stay first. go_sms:\n"
    "    // the SMs that the stager's blocks hold, so the clusters that may enter late\n"
    "    uint32_t go_rows = 0, go_sms = 0;\n"
    "    uint32_t go_state = 0;           // 0: the other tasks; 1 / 2: the staged experts' up / down tasks; 3: none left\n"
    "    CUTLASS_DEVICE void use_late(const uint32_t rows, uint32_t* cnt, const uint32_t sms) {\n"
    "        go_rows = rows;\n"
    "        go_sms = sms;\n"
    "        drp_cnt = cnt;\n"
    "    }\n"
    "#endif\n")))

a = "        const uint32_t fair_clusters = kNumSMs / 2 - (drp_active ? drp_lane_n : 0u);\n"
s.append((a, replace(a, "        const uint32_t fair_clusters = kNumSMs / 2 - (drp_active ? drp_lane_n : 0u) - go_sms;\n")))

a = "            drp_state = (host_blocks != 0 and drp_is_lane) ? 0u : 2u;\n        }\n"
s.append((a, a + blk(
    "#if DRP_GO\n"
    "        if (go_rows != 0 and fd_counts != nullptr and num_total_m_blocks <= kNumRingBlocks) {\n"
    "            drp_hb = get_pool_block_offset(go_rows);\n"
    "            drp_h1 = drp_hb * kNumL1Clusters;\n"
    "            drp_h2 = drp_hb * kNumL2Clusters;\n"
    "        }\n"
    "#endif\n")))

# get_next_task: one create_task (nine sums over the lanes, inlined) for every kind of task, instead of one each
NEXT = """    // K31_MM_GO: as the one below, with a single create_task (its sums over the lanes are 7 KB of code each) and, last, the
    // tasks of the call's staged experts (use_late)
    CUTLASS_DEVICE task_info_t get_next_task() {
        static_assert((DRP_K2 & 2) == 0, "K31_MM_GO: not with K2's static first claims");
        BlockPhase phase = BlockPhase::None;
        uint32_t m_block_idx = 0, n_cluster_idx = 0;
        if (drp_state == 0) {                    // a host lane's cluster: the host rows' up tasks, then their down tasks
            const uint32_t idx = get_next_local_task_idx(drp_cnt, 0);
            if (idx < drp_h1)
                phase = BlockPhase::Linear1, m_block_idx = idx / kNumL1Clusters, n_cluster_idx = idx % kNumL1Clusters;
            else
                drp_state = 1;
        }
        if (drp_state == 1) {
            const uint32_t idx = get_next_local_task_idx(drp_cnt + 1, 0);
            if (idx < drp_h2)
                phase = BlockPhase::Linear2, m_block_idx = idx / kNumL2Clusters, n_cluster_idx = idx % kNumL2Clusters;
            else
                drp_state = 2;
        }
        const uint32_t num_hbm_m_blocks = num_total_m_blocks - drp_hb;
        while (phase == BlockPhase::None and go_state == 0) {
            if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                -- num_sched_l1_waves;
                if (not get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), num_hbm_m_blocks, m_block_idx, n_cluster_idx)) {
                    num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }
                phase = BlockPhase::Linear1, m_block_idx += drp_hb;
            } else {
                if (not get_next_task_idx<kNumL2Clusters>(workspace.get_l2_task_count_ptr(), num_hbm_m_blocks, m_block_idx, n_cluster_idx)) {
                    go_state = 1;
                    break;
                }
                if (num_sched_l1_waves != kNumSchedL1WavesDone)
                    num_sched_l1_waves = 1;
                // until all the up tasks that it needs are claimed
                const auto num_required_l1_tasks = (m_block_idx + 1) * (kNumL1Clusters / kNumLocalityDomains);
                #pragma unroll
                for (uint32_t i = 0; i < kNumLocalityDomains; ++ i) {
                    const uint64_t t0 = drp_now();
                    while (ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i) < num_required_l1_tasks) {
                        if (drp_now() - t0 > DRP_SPIN_NS) {
                            if (ptx::get_lane_idx() == 0)
                                printf("K31 MegaMoE stuck in the claim-order wait: block %u needs %u up claims, has %u\\n", blockIdx.x,
                                       num_required_l1_tasks, ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i));
                            asm volatile("trap;");
                        }
                    }
                }
                phase = BlockPhase::Linear2, m_block_idx += drp_hb;
            }
        }
        // nothing else is left to claim: the staged experts' tasks (the pool's first drp_hb blocks). All their up tasks are
        // claimed before any of their down tasks, whose K blocks wait for them in the consumer
        if (phase == BlockPhase::None and go_rows != 0 and drp_hb != 0) {
            if (go_state == 1) {
                const uint32_t idx = get_next_local_task_idx(drp_cnt, 0);
                if (idx < drp_h1)
                    phase = BlockPhase::Linear1, m_block_idx = idx / kNumL1Clusters, n_cluster_idx = idx % kNumL1Clusters;
                else
                    go_state = 2;
            }
            if (phase == BlockPhase::None and go_state == 2) {
                const uint32_t idx = get_next_local_task_idx(drp_cnt + 1, 0);
                if (idx < drp_h2)
                    phase = BlockPhase::Linear2, m_block_idx = idx / kNumL2Clusters, n_cluster_idx = idx % kNumL2Clusters;
                else
                    go_state = 3;
            }
        }
        if (phase == BlockPhase::None)
            return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
        const bool up = phase == BlockPhase::Linear1;
        return create_task(phase, m_block_idx, n_cluster_idx, up ? L1_SHAPE_N : L2_SHAPE_N, up ? L1_SHAPE_K : L2_SHAPE_K);
    }

"""


def next_task(src):
    i = src.index("    CUTLASS_DEVICE task_info_t get_next_task() {\n")
    j = src.index("    CUTLASS_DEVICE void publish_task(")
    return src[:i] + replace(src[i:j], NEXT) + src[j:]


# the second fetch of the counts (after the fused shared expert's tasks) when there is no such expert
a = "        fetch_expert_recv_count(fd_counts != nullptr);\n"
s.append((a, blk("#if DRP_GO\n        if (kHasShared or fd_counts == nullptr)\n#endif\n") + a))

# --------------------------------------------------------------------------------------------------- the kernel
k = []
a = "#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif\n// <<K2\n\n#include <cstdint>\n"
k.append((a, a.replace("// <<K2\n\n", "// <<K2\n" + blk(
    "// DerpK31Duo K31_MM_GO (docs/hq.md, \"MegaMoE by words\"): a decode call whose control word 11 has bit 4 set waits for no\n"
    "// kernel's end. It starts once two words say that its token rows and its routing are there, claims the tasks of the call's\n"
    "// staged experts last, and loads their weights once the stager's word says that their rows are filled. It is placed on the\n"
    "// SMs, and sets up, while the kernels that set the words still run.\n"
    "#ifndef DRP_GO\n#define DRP_GO 1\n#endif\n") + "\n")))

a = "}  // namespace w6p3\n"
k.append((a, a + blk(
    "#if DRP_GO\n"
    "// K31_MM_GO: the control block of such a call (k31_engine/hook.py _bind_go), int32 words: [2..9] four addresses as uint64: the\n"
    "// routing front's word, the token rows' word, the stager's word, the forward counter; [11] bit 4, the words' tag in bits\n"
    "// 8-15, the bank's rows that hold staged experts (its first) in bits 16-23, the stager's blocks in bits 24-30. A word is\n"
    "// this call's once it holds tag + 256 x the counter. [12], [13]: the staged tasks' claim counters (SM 0 clears them)\n"
    "namespace k31go {\n"
    "constexpr uint32_t kBit = 16u;\n"
    "struct Words { const unsigned long long *front, *rows, *staged, *ctr; };\n"
    "__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const void* p) {\n"
    "    uint64_t v;\n"
    "    asm volatile(\"ld.acquire.gpu.global.b64 %0, [%1];\" : \"=l\"(v) : \"l\"(p) : \"memory\");\n"
    "    return v;\n"
    "}\n"
    "// One thread: until the word holds v\n"
    "__device__ __forceinline__ void wait(const unsigned long long* word, const uint64_t v, const int which) {\n"
    "    uint64_t t0 = 0;\n"
    "    while (ld_acquire_gpu_u64(word) != v) {\n"
    "        const uint64_t t = w6p3::globaltimer();\n"
    "        if (t0 == 0) t0 = t;\n"
    "        else if (t - t0 > DRP_SPIN_NS) {\n"
    "            printf(\"K31 MegaMoE stuck: word %d, block %u wants %llx has %llx\\n\", which, blockIdx.x, (unsigned long long) v, *word);\n"
    "            asm volatile(\"trap;\");\n"
    "        }\n"
    "    }\n"
    "}\n"
    "}  // namespace k31go\n"
    "#endif\n")))

# the control word and the words' values, read while the block sets up
a = "    // Prefetch TMA descriptors at the very beginning\n    if (warp_idx == 0) {\n"
k.append((a, blk(
    "#if DRP_GO\n"
    "    // K31_MM_GO: the call's control words (static) and the counter, asked for at once: their round trips run beside the set-up\n"
    "    const uint32_t go_ctl = (kNumRanks == 1 and num_tokens <= 16 and cumulative_local_expert_recv_stats != nullptr and\n"
    "                             __ldg(cumulative_local_expert_recv_stats) == derpseek_host::kMagic) ?\n"
    "                            static_cast<uint32_t>(__ldg(cumulative_local_expert_recv_stats + 11)) : 0u;\n"
    "    const bool go = (go_ctl & k31go::kBit) != 0u;\n"
    "    const bool go_poller = go and thread_idx == kNumThreads - 1u;      // (an epilogue thread: nothing to set up)\n"
    "    const auto go_words = reinterpret_cast<const k31go::Words*>(cumulative_local_expert_recv_stats + 2);\n"
    "    uint64_t go_want = 0;\n"
    "    if (go_poller)\n"
    "        go_want = ((go_ctl >> 8) & 255u) + 256ull * w6p3::ld_volatile_u64(go_words->ctr);\n"
    "#endif\n") + a))

# the wait
a = "    const bool r1_flag = kNumRanks == 1 and num_tokens <= 16 and w6p3::ld_volatile_u32(&w6c11->flag_mode) == 1u;\n"
k.append((a, replace(a,
    "    const bool r1_flag = not go and kNumRanks == 1 and num_tokens <= 16 and w6p3::ld_volatile_u32(&w6c11->flag_mode) == 1u;\n"
    "    if (go) {\n"
    "        // one thread polls; the barrier (15, as dep_wait's) orders its acquire before every thread's later loads, the proxy\n"
    "        // fence before their TMA reads\n"
    "        if (go_poller) {\n"
    "            k31go::wait(go_words->rows, go_want, 0);\n"
    "            k31go::wait(go_words->front, go_want, 1);\n"
    "        }\n"
    "        asm volatile(\"barrier.cta.sync 15, %0;\" :: \"r\"(kNumThreads) : \"memory\");\n"
    "        asm volatile(\"fence.proxy.async.global;\" ::: \"memory\");\n"
    "    } else\n")))

# the scheduler's staged rows
a = ("            scheduler.use_host_lane(drp_num_host, reinterpret_cast<uint32_t*>(cumulative_local_expert_recv_stats + 12),\n"
     "                                    blockIdx.x / 2 >= kNumSMs / 2 - drp_lane, drp_lane);\n    }\n")
k.append((a, a + blk(
    "#if DRP_GO\n"
    "    if (go)\n"
    "        scheduler.use_late((go_ctl >> 16) & 255u, reinterpret_cast<uint32_t*>(cumulative_local_expert_recv_stats + 12),\n"
    "                           cute::min(go_ctl >> 24, kNumSMs / 2 - 1));\n"
    "#endif\n")))

# the weight-load warp: no clones without host rows (a GO call's words 2-9 are no base addresses)
a = ("        if (drp_host) {\n            DG_STATIC_ASSERT(kNumSMs <= derpseek_host::kMaxSMs, \"Invalid Derpseek host-map table\");\n")
h = "        if (drp_host) {\n"
k.append((a, replace(h, "        if (drp_host and drp_num_host != 0) {\n") + a[len(h):]))

a = ("        task_info_t task_info;\n        while (scheduler.get_next_task(task_info)) {\n"
     "            if (allt_head and not task_info.is_shared())\n                task_info.valid_m = num_tokens;\n"
     "            const bool drp_row = ")
h, t = a.split("            const bool drp_row = ")
k.append((a, blk("#if DRP_GO\n        bool go_staged = not go;                 // the call's staged rows are filled\n#endif\n") + h + blk(
    "#if DRP_GO\n"
    "            // K31_MM_GO: a staged expert's weights, once the stager says that they are in their row\n"
    "            if (not go_staged and not task_info.is_shared() and task_info.local_expert_idx < ((go_ctl >> 16) & 255u)) {\n"
    "                if (ptx::get_lane_idx() == 0)\n"
    "                    k31go::wait(go_words->staged, ((go_ctl >> 8) & 255u) + 256ull * w6p3::ld_volatile_u64(go_words->ctr), 2);\n"
    "                __syncwarp();\n"
    "                asm volatile(\"fence.proxy.async.global;\" ::: \"memory\");\n"
    "                go_staged = true;\n"
    "            }\n"
    "#endif\n") + "            const bool drp_row = " + t))

# the end: this call is over once its predecessors are
a = ("            if (r1_flag) {\n                w6c11->ready = 0u;\n                cudaGridDependencySynchronize();\n            }\n")
k.append((a, a + blk("#if DRP_GO\n            if (go)\n                cudaGridDependencySynchronize();\n#endif\n")))

for rel, edits in ((IMPLS, k), (SCHED, s)):
    src = apply(open(os.path.join(base, rel)).read(), edits, rel)
    if rel == SCHED:
        src = next_task(src)
    dst = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(src)
    print("wrote", dst)
