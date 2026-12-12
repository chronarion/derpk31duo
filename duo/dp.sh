#!/bin/bash
# Run build/duo/duo_ping in the serving image: both RDMA devices, the host's network (RoCE GIDs and the control
# socket), unlimited locked memory, no core dumps; the GPU by CDI name when GPU is set (none for --host and self).
#   GPU=GPU-... NAME=duo-ping CPUS=4-11 NICE=19 OUTDIR=/path duo/dp.sh one --out /out/one.jsonl
set -eu
TREE=$(cd "$(dirname "$0")/.." && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
OUTDIR=${OUTDIR:-$PWD}
args=(--rm --name "${NAME:-duo-ping}" --network host --ulimit core=0 --ulimit memlock=-1:-1
      --device /dev/infiniband/uverbs0 --device /dev/infiniband/uverbs1
      --user "$(id -u):$(id -g)" -v "$TREE/build/duo:/duo:ro" -v "$OUTDIR:/out")
if [ -n "${GPU:-}" ]; then args+=(--device "nvidia.com/gpu=$GPU"); fi
if [ -n "${CPUS:-}" ]; then args+=(--cpuset-cpus "$CPUS"); fi
exec docker run "${args[@]}" --entrypoint nice "$IMG" -n "${NICE:-0}" /duo/duo_ping "$@"
