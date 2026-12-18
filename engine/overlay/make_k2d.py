"""K2D (DerpK31Duo 1.6, design review 19 item 6: MegaMoE's decode code trimmed; docs/mm-decode-trim.md):
overlay/megamoe_k31_k2d from overlay/megamoe_k31_k2's two headers (K2, the served build). Every edit is a block between
"// K2D>> K31_MM_K2D" and "// <<K2D" lines; without the blocks both headers are K2's byte for byte
(tests/test_mm_k2d_cpu.py). The trims apply to the decode instantiations alone (BLOCK_M <= 32: DeepGEMM picks BLOCK_M 16
for 1 to 143-316 rows and 32 up to 345-759, so these binaries also run prompt tails and joint calls with fast dispatch
off; every trim keeps every path, only its code's shape changes); BLOCK_M 64 and up compile to K2's code.
DRP_K2D bits (the kernel header's default below; the scheduler header's is 0, for any other kernel that includes it):
  1 roll   the scheduler's per-lane loops over the experts (kNumExpertsPerLane = E / 32 iterations, fully unrolled in K2:
           ~9 KB of code for every 32 experts) not unrolled: one copy of each body. The per-lane counts then live in local
           memory (a dynamic index), the same values in the same order
  2 scan   the scheduler's task lookup (create_task: which expert holds pool block m) by one reduction per 32-expert
           chunk and one scan inside the chunk that holds the block, as K2 bit 4's find_expert does for routes, instead
           of a scan in every chunk: the same task info (the blocks' ranges are disjoint), registers kept
  4 one    the task lookup out of line (a static function taking the counts by value): the four call sites share one
           copy of its code (with bit 2)
  8 warm   (off by default) each epilogue warp's first up task and first down task run twice: once dry, as soon as the
           warp has the task and while the tile's MMA streams its weights, then for real once the tile is in tensor
           memory. The dry pass runs the same instructions on whatever its registers hold and leaves no trace: no
           tensor memory read (the MMA may be writing it), no wait for the tile, no release of the task or of the
           tensor memory stage, no TMA store, no scale bytes, no count or readiness word, no remote row (each a few
           instructions skipped by a predicate); what it writes to shared memory (amax, the staged tile) the real pass
           overwrites behind the same barriers. So the real pass finds its code in the SM's instruction cache; its
           arithmetic and bits are K2's
usage: python3 overlay/make_k2d.py overlay/megamoe_k31_k2/include/deep_gemm overlay/megamoe_k31_k2d/include/deep_gemm"""
import os
import sys

IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
B, E = "// K2D>> K31_MM_K2D\n", "// <<K2D\n"
DEFAULT_BITS = 2


def blk(text):
    return B + text + E


def apply(src, edits, name):
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"{name}: anchor occurs {n} times: {old[:80]!r}"
        src = src.replace(old, new)
    return src


def loop_at(src, anchor):
    """the text of the loop that starts at the '#pragma unroll' line right after `anchor` (anchor unique): from that line
    to the loop's last character (its closing brace, or the ';' of a one-statement body) and the newline after it"""
    n = src.count(anchor)
    assert n == 1, f"loop anchor occurs {n} times: {anchor[:80]!r}"
    a = src.index(anchor) + len(anchor)
    line_end = src.index("\n", a)
    assert src[a:line_end].strip() == "#pragma unroll", f"no '#pragma unroll' after {anchor[:60]!r}: {src[a:line_end]!r}"
    f = src.index("for (", line_end)
    assert src[line_end + 1:f].strip() == "", "the pragma is not right before the loop"
    depth, i = 0, f + len("for ")
    while True:                                   # the header's closing parenthesis
        c = src[i]
        depth += c == "("
        depth -= c == ")"
        i += 1
        if depth == 0:
            break
    j = i
    while src[j] in " \t\n":
        j += 1
    if src[j] == "{":
        depth = 0
        while True:
            c = src[j]
            depth += c == "{"
            depth -= c == "}"
            j += 1
            if depth == 0:
                break
    else:
        j = src.index(";", j) + 1
    assert src[j] == "\n", f"loop does not end its line: {src[j:j + 40]!r}"
    return src[a:j + 1]


def roll(src, anchor, bit=1, cond="kK2DRoll"):
    """the loop after `anchor` as an `if constexpr (cond)` pair: a copy with '#pragma unroll 1' for the decode
    instantiations, K2's loop (unchanged, in the else branch) for every other"""
    loop = loop_at(src, anchor)
    indent = loop[:len(loop) - len(loop.lstrip(" "))]
    rolled = loop.replace("#pragma unroll\n", "#pragma unroll 1\n", 1)
    new = (blk(f"#if DRP_K2D & {bit}\n{indent}if constexpr ({cond}) {{\n" + rolled + f"{indent}}} else {{\n#endif\n")
           + loop + blk(f"#if DRP_K2D & {bit}\n{indent}}}\n#endif\n"))
    return anchor + loop, anchor + new


# ---------------------------------------------------------------- scheduler
def sched_edits(src):
    e = []
    a = "#pragma once\n"
    e.append((a, a + blk(
        "// DerpK31Duo K2D (1.6, MegaMoE's decode code trimmed): the kernel header of overlay/megamoe_k31_k2d sets DRP_K2D\n"
        "// before it includes this file. Any other kernel that includes this file is scheduled as in K2.\n"
        "#ifndef DRP_K2D\n#define DRP_K2D 0\n#endif\n")))

    a = "    static constexpr bool kHasShared = kNumSharedExperts > 0;\n"
    e.append((a, a + blk(
        "#if DRP_K2D\n"
        "    // K2D: the decode instantiations (BLOCK_M 16 / 32) take the trims; every other keeps K2's code\n"
        "    static constexpr bool kK2DDecode = BLOCK_M <= 32;\n"
        "    static constexpr bool kK2DRoll = (DRP_K2D & 1) != 0 and kK2DDecode;\n"
        "    static constexpr bool kK2DScan = (DRP_K2D & 2) != 0 and kK2DDecode;\n"
        "#endif\n")))

    # bit 1: the per-lane loops
    e.append(roll(src, "    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {\n"
                       "        uint32_t valid_value = 0;\n"))
    e.append(roll(src, "    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {\n"
                       "        uint32_t num_blocks = 0;\n"))
    e.append(roll(src, "    CUTLASS_DEVICE uint32_t get_num_total_tokens() const {\n"
                       "        uint32_t sum = 0;\n"))
    e.append(roll(src, "        uint32_t base = 0, hit_v = 0, hit_base = 0, hit_i = 0;\n"
                       "        bool found = false;\n"))
    e.append(roll(src, "                        asm volatile(\"trap;\");\n"
                       "                    }\n"
                       "                }\n"
                       "            }\n"))
    e.append(roll(src, "        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)\n"))
    e.append(roll(src, "        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);\n"
                       "        uint32_t block_offset = 0;\n"))

    # bits 2 / 4: the task lookup by chunk totals (and out of line)
    a = ("    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,\n"
         "                                        const uint32_t& m_block_idx,\n"
         "                                        const uint32_t& n_cluster_idx,\n"
         "                                        const uint32_t& shape_n,\n"
         "                                        const uint32_t& shape_k) const {\n")
    e.append((a, blk(
        "#if DRP_K2D & 2\n"
        "    // K2D scan: the expert that holds pool block m_block_idx. The blocks of chunk i (experts i * 32 + lane) follow\n"
        "    // those of chunks 0..i-1, so one reduction per chunk finds the chunk (uniform across the warp: the totals and\n"
        "    // the running base are), then one inclusive scan inside it the owner lane: what K2's scan in every chunk finds\n"
        "    // (the ranges are disjoint; lanes past the experts count 0 rows), with no owner the same zero fields. With bit 1\n"
        "    // the chunk loop is not unrolled; with bit 4 the function is out of line (one copy for the four call sites)\n"
        "    // (static, the counts by value: a member function out of line would take the scheduler's address, and an object\n"
        "    // whose address leaves the kernel's code stays in local memory in every warp role)\n"
        "    struct K2DCounts { uint32_t v[kNumExpertsPerLane]; };\n"
        "#if DRP_K2D & 4\n"
        "    static __device__ __noinline__\n"
        "#else\n"
        "    static CUTLASS_DEVICE\n"
        "#endif\n"
        "    task_info_t k2d_create_task(const K2DCounts counts, const BlockPhase block_phase, const uint32_t m_block_idx,\n"
        "                                const uint32_t n_cluster_idx, const uint32_t shape_n, const uint32_t shape_k) {\n"
        "        const uint32_t lane_idx = ptx::get_lane_idx();\n"
        "        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);\n"
        "        uint32_t base = 0, hit_base = 0, hit_i = 0, hit_n = 0;\n"
        "        bool found = false;\n"
        "        #pragma unroll (kK2DRoll ? 1 : kNumExpertsPerLane)\n"
        "        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {\n"
        "            const uint32_t n = counts.v[i];\n"
        "            const uint32_t total = __reduce_add_sync(0xffffffff, math::ceil_div(n, BLOCK_M));\n"
        "            const bool here = not found and m_block_idx < base + total;\n"
        "            hit_base = here ? base : hit_base;\n"
        "            hit_i = here ? i : hit_i;\n"
        "            hit_n = here ? n : hit_n;\n"
        "            found = found or here;\n"
        "            base += total;\n"
        "        }\n"
        "        if (found) {\n"
        "            const uint32_t expert_idx = hit_i * 32 + lane_idx;\n"
        "            const uint32_t num_m_blocks = math::ceil_div(hit_n, BLOCK_M);\n"
        "            const uint32_t lane_pool_block_offset = hit_base + math::warp_inclusive_sum(num_m_blocks, lane_idx) - num_m_blocks;\n"
        "            const bool is_owner = expert_idx < kNumExpertsPerRank and\n"
        "                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;\n"
        "            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);\n"
        "            if (owner_mask) {\n"
        "                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);\n"
        "                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;\n"
        "                const uint32_t owner_valid_m = cute::min(hit_n - owner_m_block_idx * BLOCK_M, BLOCK_M);\n"
        "                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);\n"
        "                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);\n"
        "                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);\n"
        "            }\n"
        "        }\n"
        "        return result;\n"
        "    }\n"
        "#endif\n") + a + blk(
        "#if DRP_K2D & 2\n"
        "        if constexpr (kK2DScan) {\n"
        "            K2DCounts counts;\n"
        "            #pragma unroll\n"
        "            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i)\n"
        "                counts.v[i] = stored_num_tokens_per_expert[i];\n"
        "            return k2d_create_task(counts, block_phase, m_block_idx, n_cluster_idx, shape_n, shape_k);\n"
        "        }\n"
        "#endif\n")))
    return e


# ---------------------------------------------------------------- kernel
def kernel_edits(src):
    e = []
    a = ("#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif\n// <<K2\n")
    e.append((a, a + blk(
        "// DerpK31Duo K2D (1.6, MegaMoE's decode code trimmed; docs/mm-decode-trim.md): the decode instantiations\n"
        "// (BLOCK_M <= 32) with less code on their path, the same tasks and bits; BLOCK_M 64 and up are K2's code. DRP_K2D bits\n"
        "// (the scheduler header reads them; overlay/make_k2d.py says what each does): 1 the scheduler's per-lane loops not\n"
        "// unrolled, 2 the task lookup by chunk totals, 4 the task lookup out of line, 8 (off by default) the epilogue's first\n"
        "// up and down tasks run once dry before the real pass, so that their code is warm. The lines between\n"
        "// \"// K2D>> K31_MM_K2D\" and \"// <<K2D\" are K2D's; without them both headers are overlay/megamoe_k31_k2's\n"
        "// (tests/test_mm_k2d_cpu.py).\n"
        f"#ifndef DRP_K2D\n#define DRP_K2D {DEFAULT_BITS}\n#endif\n")))
    return e


def warm_edits(src):
    """bit 8: the epilogue's first up and first down task, once dry before the real pass (insertions only)"""
    e = []
    a = ("        // Persistently schedule over blocks\n"
         "        uint32_t current_iter_idx = 0;\n"
         "        task_info_t task_info;\n"
         "        while (scheduler.get_next_task(task_info)) {\n")
    e.append((a, a.replace("        while (scheduler.get_next_task(task_info)) {\n", blk(
        "#if DRP_K2D & 8\n"
        "        // K2D warm (bit 8, the decode instantiations): a warp's first up task and first down task run twice, dry\n"
        "        // then real (see overlay/make_k2d.py); every later task once\n"
        "        constexpr bool kK2DWarm = BLOCK_M <= 32;\n"
        "        bool k2d_warm_up = kK2DWarm, k2d_warm_down = kK2DWarm;\n"
        "#endif\n") + "        while (scheduler.get_next_task(task_info)) {\n" + blk(
        "#if DRP_K2D & 8\n"
        "        const bool k2d_up = task_info.block_phase == sched::BlockPhase::Linear1;\n"
        "        const bool k2d_twice = not task_info.is_shared() and (k2d_up ? k2d_warm_up : k2d_warm_down);\n"
        "        if (not task_info.is_shared()) {\n"
        "            k2d_warm_up = k2d_warm_up and not k2d_up;\n"
        "            k2d_warm_down = k2d_warm_down and k2d_up;\n"
        "        }\n"
        "        #pragma unroll 1\n"
        "        for (uint32_t k2d_pass = k2d_twice ? 0u : 1u; k2d_pass < 2u; ++ k2d_pass) {\n"
        "        const bool k2d_dry = k2d_pass == 0u;\n"
        "#endif\n"))))

    a = ("            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;\n"
         "            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);\n")
    e.append((a, a.replace("            shared_storage.tmem_full_barriers", blk(
        "#if DRP_K2D & 8\n"
        "            current_iter_idx -= k2d_dry ? 1u : 0u;   // (the dry pass leaves the stage and its phase to the real one)\n"
        "            if (not k2d_dry)\n"
        "#endif\n") + "            shared_storage.tmem_full_barriers")))

    a = "            // Now we can release the task\n            scheduler.release_task_info();\n"
    e.append((a, a.replace("            scheduler.release_task_info();\n", blk(
        "#if DRP_K2D & 8\n            if (not k2d_dry)\n#endif\n") + "            scheduler.release_task_info();\n")))

    a = ("            const auto release_tmem = [&]() {\n"
         "                ptx::tcgen05_before_thread_sync();\n")
    e.append((a, a.replace("                ptx::tcgen05_before_thread_sync();\n", blk(
        "#if DRP_K2D & 8\n                if (k2d_dry)\n                    return;\n#endif\n") +
        "                ptx::tcgen05_before_thread_sync();\n")))

    # the dry pass reads no tensor memory: the tile's MMA may be writing it (what the registers then hold is unused)
    a = ("                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,\n"
         "                                                           values[0], values[1], values[2], values[3]);\n"
         "                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,\n"
         "                                                           values[4], values[5], values[6], values[7]);\n")
    e.append((a, blk("#if DRP_K2D & 8\n                    if (not k2d_dry) {\n#endif\n") + a +
              blk("#if DRP_K2D & 8\n                    }\n#endif\n")))

    a = "                        if (warp_idx_in_wg % 2 == 0 and lane_idx < 4) {\n"
    e.append((a, blk("#if DRP_K2D & 8\n                        if (not k2d_dry)\n#endif\n") + a))

    a = "                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {\n"
    e.append((a, blk("#if DRP_K2D & 8\n                    if (not k2d_dry)\n#endif\n") + a))

    a = ("                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);\n"
         "                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n"
         "                    if (task_info.is_shared()) {\n")
    e.append((a, a.replace("                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n", blk(
        "#if DRP_K2D & 8\n                if (not k2d_dry)\n#endif\n") +
        "                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n")))

    a = ("                if (not task_info.is_shared()) {\n"
         "                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n"
         "                        ptx::red_add(\n"
         "                            workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);\n")
    e.append((a, a.replace("                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n", blk(
        "#if DRP_K2D & 8\n                    if (not k2d_dry)\n#endif\n") +
        "                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n")))

    a = "                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;\n"
    e.append((a, blk("#if DRP_K2D & 8\n                        if (not k2d_dry)\n#endif\n") + a))

    a = ("                // Ensure the next epilogue safe to use shared memory\n"
         "                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);\n"
         "            }\n"
         "        }\n")
    e.append((a, a[:-len("        }\n")] + blk("#if DRP_K2D & 8\n        }\n#endif\n") + "        }\n"))
    return e


def main(plain, out):
    for rel, fn in ((SCHED, sched_edits), (IMPLS, lambda src: kernel_edits(src) + warm_edits(src))):
        src = open(os.path.join(plain, rel)).read()
        dst = apply(src, fn(src), rel)
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        open(os.path.join(out, rel), "w").write(dst)
        print(f"{rel}: {dst.count(B)} blocks, {src.count(chr(10))} -> {dst.count(chr(10))} lines")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
