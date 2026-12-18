#!/bin/bash
# MegaMoE's code size by instantiation, from a DeepGEMM JIT cache (CPU only, in the vLLM image: cuobjdump; the image has no
# nvdisasm, so the size is the kernel's .text section from the ELF table). One line per cached sm100_fp8_fp4_mega_moe_situ
# kernel: kNumMaxTokensPerRank, kNumExperts, BLOCK_M, kNumStages, .text bytes, the cubin's date; then the mean, least and
# most by BLOCK_M (decode calls take BLOCK_M 16 / 32, an 8,192-row prompt piece 192 / 240: DeepGEMM picks it per call,
# so decode and prompt calls already run different instantiations of the same header).
#   bash tools/fork/mm_text_sizes.sh CACHE_DIR     (e.g. STATE/vllm/deep_gemm/cache)
set -u
C=${1:?a DeepGEMM JIT cache directory}
docker run --rm --network none --cpuset-cpus ${CPUS:-60-63} -v "$(cd "$C" && pwd)":/c:ro --entrypoint bash \
  vllm/vllm-openai:kimi-k31 -c '
for f in $(ls -d /c/sm100_fp8_fp4_mega_moe_situ.* 2> /dev/null); do
  a=$(sed -n "/mega_moe_situ_impl</,/>);/p" $f/kernel.cu | tr -d " \n" | sed "s/.*impl<//; s/>);.*//" | cut -d, -f1,4,7,16)
  hx=$(/usr/local/cuda/bin/cuobjdump -elf $f/kernel.cubin 2> /dev/null | grep -E "PROGBITS +[0-9a-f]+ +[0-9a-f]+ +[0-9a-f]+ +\.text\._ZN9deep_gemm32sm100_fp8_fp4_mega_moe_situ_impl" | head -1 | awk "{print \$3}")
  echo "$a ${hx:-0} $(date -r $f/kernel.cubin +%m-%d)"
done' 2> /dev/null | while read -r a hx dt; do echo "$(echo $a | tr , ' ') $((16#$hx)) $dt"; done | tee /dev/stderr | \
  awk '{k=$3; n[k]++; s[k]+=$5; if(!(k in mn)||$5<mn[k])mn[k]=$5; if($5>mx[k])mx[k]=$5}
       END {for (k in n) printf "BLOCK_M %3s: %4d kernels, .text mean %.0f KB (least %.0f, most %.0f)\n", k, n[k], s[k]/n[k]/1024, mn[k]/1024, mx[k]/1024}' | sort -k2n
