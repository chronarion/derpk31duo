#!/bin/bash
# Build every native library from source inside the vLLM kimi-k31 image (its CUDA 13 nvcc); nothing is installed on
# the host. Outputs (all git-ignored):
#   engine/band/    the engine's libraries (GB300, sm_103a): librtxband_gb300.so, libbandhost.so, libbandbulk.so,
#                   librtxband_fused_v4.so and librtxband_fused_j.so (the same build: the fused band send / finish,
#                   and since 1.5 a decode batch's band calls in one send and one finish), libk31route.so, k31i8.so,
#                   libk31front.so (the routing chain in one kernel, K31_NOPREP_FRONT),
#                   libkdacore.so (the KDA layers' decode core, K31_KDA_CORE), libi8rows.so (the wide int8 GEMV, K31_I8_WIDE),
#                   libdecmoe.so (the routed experts of a decode call, K31_DECMOE),
#                   libmxproj.so (the KDA input projection by heads, K31_MXPROJ),
#                   libi8many.so (the int8 GEMV of 9 - 24 rows, K31_I8_MANY), libxwait.so (K31_COMMIT_SPLIT's wait),
#                   libkdacommit.so (their state commit, K31_COMMIT_CUDA),
#                   libdraftcand.so (the drafter's last stage, K31_DRAFT_CAND),
#                   libverify1.so (a verify step's sampling, K31_VERIFY1),
#                   libdraftlin.so (the drafter's linears, K31_DRAFT_LIN),
#                   libdraftatt.so (the drafter's attention, K31_DRAFT_ATTN),
#                   libctxwait.so (a wait between streams inside a graph, K31_DRAFT_CTX_EARLY=3),
#                   libdsaq.so, libdsar.so, libi8one.so and libdsas.so (the DSA layers' decode queries, their attention's
#                   end, their first GEMV and their top-k, K31_DSA_CHAIN),
#                   libpromptplan.so (a prompt chunk's plan, K31_PROMPT_STATIC),
#                   libi8tc.so (the int8 layers' calls of more than 8 rows on the tensor cores, K31_I8_TC),
#                   libcpumerge.so (promotions' rows on the Grace cores, K31_MERGE_CPU),
#                   libk31host.so (the plan hash's loop on the host, K31_FNV_NATIVE),
#                   libcpustage.so (the Grace pool, g++; build/pool/ gets its self-test and benches),
#                   liblate.so (the late tier's send / landing, K31_LATE)
#   build/sidecar/  the RTX band sidecar's libraries: librtxband.so, librtxband_svc.so (RTX PRO 6000, sm_120a; and
#                   librtxband_k2.so, librtxband_svc_k2.so for hi2-k2 record stores), libbandhost.so,
#                   librtxband_gb300.so
# usage: ./build.sh            (IMG overrides the image; CPUS=4-11: the cores the build container may use)
set -eu
REPO=$(cd "$(dirname "$0")" && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
mkdir -p "$REPO/engine/band" "$REPO/build/sidecar" "$REPO/build/k31i8" "$REPO/build/inc"
docker run --rm --network none ${CPUS:+--cpuset-cpus $CPUS} --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO":/repo -w /repo \
  --entrypoint bash "$IMG" -c '
set -eu
GB="-gencode arch=compute_103a,code=sm_103a"
echo "sidecar libraries"
sidecar/build.sh all /repo/build/sidecar
cp build/sidecar/librtxband_gb300.so build/sidecar/libbandhost.so engine/band/
echo "fused band kernels"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/librtxband_fused_v4.so sidecar/band/rtxband_fused.cu
cp engine/band/librtxband_fused_v4.so engine/band/librtxband_fused_j.so   # the name the profiles use since 1.5
echo "router"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libk31route.so engine/k31_engine/csrc/k31route.cu
echo "routing front (K31_NOPREP_FRONT; no fast math: vLLM'"'"'s top-k arithmetic)"
nvcc -O3 -std=c++20 $GB -I sidecar/band -shared -Xcompiler -fPIC -o engine/band/libk31front.so engine/k31_engine/csrc/k31front.cu
echo "router GEMV (K31_ROUTER_V2)"
nvcc -O2 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libk31rt.so engine/k31_engine/csrc/k31rt.cu
echo "KDA core (K31_KDA_CORE)"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libkdacore.so engine/k31_engine/csrc/kdacore.cu
echo "DSA decode chain (K31_DSA_CHAIN)"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libdsaq.so engine/k31_engine/csrc/dsaq.cu
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libdsar.so engine/k31_engine/csrc/dsar.cu -ldl
nvcc -O3 -std=c++20 $GB -shared -Xcompiler -fPIC -o engine/band/libi8one.so engine/k31_engine/csrc/i8one.cu -ldl
nvcc -O3 -std=c++20 $GB -shared -Xcompiler -fPIC -o engine/band/libdsas.so engine/k31_engine/csrc/dsas.cu
echo "wide int8 GEMV (K31_I8_WIDE)"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libi8rows.so engine/k31_engine/csrc/i8rows.cu
echo "experts of a decode call (K31_DECMOE; the tensor-core descriptors of the image'"'"'s cute headers)"
nvcc -O3 -std=c++17 $GB -I /usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include -shared -Xcompiler -fPIC \
  -o engine/band/libdecmoe.so engine/k31_engine/csrc/decmoe.cu
echo "the KDA input projection by heads (K31_MXPROJ)"
nvcc -O3 -std=c++17 $GB -I /usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include -shared -Xcompiler -fPIC \
  -o engine/band/libmxproj.so engine/k31_engine/csrc/mxproj.cu
echo "a captured wait for an event recorded outside the graph (K31_COMMIT_SPLIT)"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libxwait.so engine/k31_engine/csrc/xwait.cu
echo "int8 GEMV of 9 - 24 rows (K31_I8_MANY)"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libi8many.so engine/k31_engine/csrc/i8many.cu -ldl
echo "KDA state commit (K31_COMMIT_CUDA)"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libkdacommit.so engine/k31_engine/csrc/kdacommit.cu
echo "prompt chunk plan (K31_PROMPT_STATIC)"
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libpromptplan.so engine/k31_engine/csrc/promptplan.cu
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libdraftcand.so engine/k31_engine/csrc/draftcand.cu
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libverify1.so engine/k31_engine/csrc/verify1.cu
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libdraftlin.so engine/k31_engine/csrc/draftlin.cu -ldl
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libdraftatt.so engine/k31_engine/csrc/draftatt.cu
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libctxwait.so engine/k31_engine/csrc/ctxwait.cu
echo "int8 layers on the tensor cores (K31_I8_TC)"
nvcc -O3 -std=c++17 $GB -I /usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include -shared -Xcompiler -fPIC -o engine/band/libi8tc.so engine/k31_engine/csrc/i8tc.cu -ldl
echo "late tier (K31_LATE)"
engine/k31_engine/csrc/build_late.sh engine/band/liblate.so
nvcc -O3 -std=c++17 $GB -shared -Xcompiler -fPIC -o engine/band/libbandbulk.so engine/k31_engine/csrc/bandbulk.cu
echo "int8 GEMV (torch extension)"
# torch'"'"'s CUDA headers include cusparse.h / cusolverDn.h: take only those from pip'"'"'s CUDA include directory
cp /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusparse*.h \
   /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/cusolver*.h /repo/build/inc/
K31I8_INC=/repo/build/inc python3 engine/csrc/k31i8/build.py /repo/build/k31i8 > /repo/build/k31i8/build.log 2>&1 \
  || { tail -20 /repo/build/k31i8/build.log; exit 1; }
cp build/k31i8/k31i8.so engine/band/
echo "promotions on the Grace cores (K31_MERGE_CPU)"
g++ -O3 -mcpu=neoverse-v2 -shared -fPIC -o engine/band/libcpumerge.so engine/k31_engine/csrc/cpumerge.cc
echo "host helpers (K31_FNV_NATIVE: the plan hash)"
g++ -O2 -std=c++17 -Wall -Wextra -shared -fPIC -o engine/band/libk31host.so engine/k31_engine/csrc/k31host.cc
echo "Grace pool (g++, Neoverse V2)"
engine/pool/build.sh /repo/build/pool
ls -la engine/band build/sidecar
echo "device code (tools/devhash.sh: the window scripts compare these between the stations)"
bash tools/devhash.sh engine/band/*.so build/sidecar/*.so
'
echo "built"
