#!/bin/bash
# Run duo/bsvc.py (B's service) on this station's GB300 in the serving image, with the engine, duo's sources and
# build, the stripped checkpoint, the record store and the fork's MegaMoE headers (mounted over the image's two files,
# as k31.sh mounts them); the host's network (RoCE GIDs, the control socket), both RDMA devices, unlimited locked
# memory, no core dumps; the JIT caches (DeepGEMM, Triton, torch extensions) kept in STATE across runs; the fast
# profile's settings for the dense kernels (the shared chain's formats).
#   GPU=GPU-... MODEL=/data/models/k31-stripped HI2=/data/models/k31-hi2-k2 STATE=~/duo/svc-state PLAN=DIR WING=FILE
#   OUTDIR=DIR [NAME=duo-bsvc] [CPUS=0-47] duo/svc.sh [bsvc.py options]
# ENGINE=1: the engine-facing mode (bsvc.py --engine; no PLAN or WING)
set -eu
TREE=$(cd "$(dirname "$0")/.." && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
if [ "${ENGINE:-0}" = 1 ]; then
  : "${GPU:?}" "${MODEL:?}" "${HI2:?}" "${STATE:?}" "${OUTDIR:?}"
  PLAN=$OUTDIR WING=/dev/null
  set -- --engine "$@"
else
  : "${GPU:?}" "${MODEL:?}" "${HI2:?}" "${STATE:?}" "${PLAN:?}" "${WING:?}" "${OUTDIR:?}"
  set -- --plan /plan --wing /wing.json "$@"
fi
FORK_INC=$TREE/engine/overlay/megamoe_k31/include/deep_gemm
DG=/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm
mkdir -p "$STATE" "$OUTDIR"
envs=()
while IFS= read -r kv; do envs+=(-e "$kv"); done < <(bash -c ". '$TREE/engine/profiles/fast.env' > /dev/null 2>&1
  for v in K31_W8A16_CFG K31_MARLIN_TABLE K31_W8_MARLIN K31_W8A16_OVERRIDE K31_PDL K31_I8_PDL; do echo \"\$v=\${!v}\"; done")
exec docker run --rm --name "${NAME:-duo-bsvc}" --network host --ulimit core=0 --ulimit memlock=-1:-1 \
  --device /dev/infiniband/uverbs0 --device /dev/infiniband/uverbs1 --device "nvidia.com/gpu=$GPU" \
  ${CPUS:+--cpuset-cpus $CPUS} --memory ${MEM:-96g} --shm-size 8g --user "$(id -u):$(id -g)" \
  -e HOME=/state -e TORCH_EXTENSIONS_DIR=/state/torch_ext -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e ENGINE=/engine -e DUO_LIB=/duo "${envs[@]}" \
  -v "$TREE/engine:/engine:ro" -v "$TREE/duo:/src:ro" -v "$TREE/build/duo:/duo:ro" -v "$MODEL:/model:ro" \
  -v "$HI2:/hi2:ro" -v "$STATE:/state" -v "$OUTDIR:/out" -v "$PLAN:/plan:ro" -v "$WING:/wing.json:ro" \
  -v "$FORK_INC/impls/sm100_fp8_fp4_mega_moe_situ.cuh:$DG/impls/sm100_fp8_fp4_mega_moe_situ.cuh:ro" \
  -v "$FORK_INC/scheduler/mega_moe.cuh:$DG/scheduler/mega_moe.cuh:ro" \
  --entrypoint python3 "$IMG" -I /src/bsvc.py --model /model --store /hi2 --out /out "$@"
