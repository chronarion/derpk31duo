"""K31_AR_MX8's kernel (armx8.py): the image's seven-block cluster AttnRes (vllm/models/kimi_k3/nvidia/
specialized_decode/cutedsl/attn_res/kernel.py, the tensor-input form), whose last part also writes the row as DeepGEMM's
FP8 x FP4 GEMM takes it: the E4M3 codes and the packed UE8M0 scales of mxfp4dg._mx8 (a scale per 32 columns: four
threads of eight). Its dependents launch once its own input is there, not at its start: in_proj takes every SM, and the
kernels of other streams that this one's predecessor may still be waiting for need theirs.

Imported only when the switch is on (it needs the image's CuTe)."""
from functools import cache

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.runtime import make_fake_stream
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.kernel import (
    ClusterAttnRes,
    block_ptr,
    dot8,
    unpack,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import dynamic_fake, fake
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    at,
    attn_res_rstd,
    bf16x2,
    fma,
    load_words,
    mx_exponent,
    mx_rescale,
    pack_fp8,
    store_words,
    zeros,
)


class ArMx8(ClusterAttnRes):
    """args: ClusterAttnRes's nine, then the codes [R, 3584] and the scales [56, 2 R'] as BF16 views."""

    @cute.kernel
    def kernel(self, args):
        delta, prefix, blocks, norm, query, out_norm, output, eps, out_eps = args[0:9]
        rank, token, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        bufs = self.setup(cutlass.utils.SmemAllocator())
        cute.arch.cluster_arrive_relaxed()
        state = self.state()
        rows, ids = (prefix, blocks, norm, query, out_norm), (rank, token, tid)
        self.pre(state, bufs, rows, eps, ids)
        self.post(state, bufs, delta, rows, output, eps, out_eps, ids, args[9:])

    @cute.jit
    def post(
        self, state, bufs, delta, rows, output, eps: Float32, out_eps: Float32, ids, aux
    ):
        """ClusterAttnRes.post for a tensor delta before a layer, then the row's codes and scales."""
        prefix, blocks, norm, query, out_norm = rows
        codes, scales = aux
        rank, token, tid = ids
        warp_buf, peer_buf, total, bars = bufs
        mixture, scal = state
        maximum, exp_sum = scal[0], scal[1]
        v = cute.make_rmem_tensor((self.nb + 4, 8), Float32)
        col = (rank * 128 + tid) * 8
        W, G, OLD, NEW = self.nb, self.nb + 1, self.nb + 2, self.nb + 3
        self.weights(v, norm, query, col)
        unpack(load_words(out_norm.iterator + col, count=4), v, G)
        if cutlass.const_expr(self.has_delta):
            unpack(load_words(at(prefix, token, col), count=4, mutable=True), v, OLD)
        cur = cute.make_rmem_tensor((1, 8), Float32)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        unpack(load_words(at(delta, token, col), count=4, mutable=True), cur, 0)
        words = cute.make_rmem_tensor(4, cutlass.Uint32)
        for j in cutlass.range_constexpr(4):
            lo, hi = cur[0, 2 * j], cur[0, 2 * j + 1]
            if cutlass.const_expr(self.has_delta):
                lo, hi = v[OLD, 2 * j] + lo, v[OLD, 2 * j + 1] + hi
            words[j] = bf16x2(lo, hi)
        unpack(words, v, NEW)
        values = zeros(self.kpost, Float32)
        values[0] = dot8(v, NEW, v, NEW)
        if cutlass.const_expr(self.nb > 0):
            values[1] = dot8(v, NEW, v, W)
            values[2] = dot8(mixture, 0, v, NEW)
            values[3] = dot8(mixture, 0, mixture, 0)
        self.exchange(values, self.npost, self.kpost, bufs, 1, ids)
        row = (words[0], words[1], words[2], words[3])
        store_words(at(prefix, token, col), row)
        if cutlass.const_expr(self.write >= 0):
            store_words(block_ptr(blocks, token, self.write, col), row)
        result = cute.make_rmem_tensor((1, 8), Float32)
        if cutlass.const_expr(self.nb == 0):
            scale = attn_res_rstd(total[1, 0], out_eps)
            for i in cutlass.range_constexpr(8):
                result[0, i] = v[NEW, i] * scale * v[G, i]
        else:
            ss, dot = total[1, 0], total[1, 1]
            logit = dot * attn_res_rstd(ss, eps)
            top = cute.arch.fmax(maximum, logit)
            alpha = cute.math.exp(maximum - top, fastmath=True)
            ep = cute.math.exp(logit - top, fastmath=True)
            denominator = fma(alpha, exp_sum, ep)
            a2, t3 = alpha * alpha, total[1, 3]
            ae2 = Float32(2) * alpha * ep
            quad = fma(a2, t3, fma(ae2, total[1, 2], ep * ep * ss))
            scale = attn_res_rstd(quad, out_eps, denominator)
            ca, cp = alpha * scale, ep * scale
            for i in cutlass.range_constexpr(8):
                result[0, i] = fma(ca, mixture[0, i], cp * v[NEW, i]) * v[G, i]
        for j in cutlass.range_constexpr(4):
            words[j] = bf16x2(result[0, 2 * j], result[0, 2 * j + 1])
        store_words(at(output, token, col), tuple(words[j] for j in range(4)))
        # the codes of the rounded row: a scale per four threads
        unpack(words, result, 0)
        amax = abs(result[0, 0])
        for i in cutlass.range_constexpr(1, 8):
            amax = cute.arch.fmax(amax, abs(result[0, i]))
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 2))
        e = mx_exponent(amax)
        inv = mx_rescale(e)
        c0 = pack_fp8(tuple(result[0, i] * inv for i in range(4)))
        c1 = pack_fp8(tuple(result[0, i] * inv for i in range(4, 8)))
        store_words(at(codes, token, col // 2), (c0, c1))
        lane = tid % 32
        word = Int32(e) << (8 * ((lane // 4) % 4))
        word |= cute.arch.shuffle_sync_bfly(word, 4)
        word |= cute.arch.shuffle_sync_bfly(word, 8)
        if lane % 16 == 0:
            store_words(at(scales, rank * 8 + tid // 16, 2 * token), (word,))


@cache
def compile_consumer(nb, delta, write, arch):
    row, weight, eps = dynamic_fake(2), fake((7168,), (1,)), Float32(1e-6)
    kernel = ArMx8(nb, slots=0, has_delta=delta, write=write)
    args = (row, row, dynamic_fake(3), weight, weight, weight, row, eps, eps, row, row)
    return cute.compile(kernel, *args, make_fake_stream(), options=f"--gpu-arch={arch}")
