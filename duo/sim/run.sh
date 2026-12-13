#!/bin/bash
# The whole serving path without a GPU: vLLM's real API server, engine core and scheduler twice, with a stand-in for
# the GPU (site/k31sim/exec.py), the lockstep's admission and mode switches (engine/k31_engine/lsadmit.py, duomode.py)
# and the real front (duo/front.py); then duo/lcfront.py's clients against it, and sim.py's own checks. CPU only.
#   bash duo/sim/run.sh [PHASES]      (default: all; OUT=dir for the logs, default out/sim; CPUS=60-63; TIMES=x;
#                                      NAME: the container's name, default k31duo-sim, so that two simulations can run at once)
#   SIM_CMD="..." bash duo/sim/run.sh  another client instead, with the front at $URL (SIM_ENV: more docker arguments)
# Needs the stripped checkpoint's configuration and tokenizer (MODEL) and the drafter's configuration (DRAFT) from
# config.env, and the driver's libcuda (vLLM's modules link to it; no GPU is passed in).
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
[ -f "${CONF:-$REPO/config.env}" ] && . "${CONF:-$REPO/config.env}"
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
OUT=${OUT:-$REPO/out/sim}
mkdir -p "$OUT"
LC=$(readlink -f "$(ldconfig -p | awk '/libcuda\.so\.1 / {print $NF; exit}')")
[ -f "$LC" ] || { echo "no libcuda.so.1 on this host"; exit 1; }
rm -f "$OUT"/*.log "$OUT"/kill "$OUT"/kill.front "$OUT"/linkfail "$OUT"/*.json
exec docker run --rm --name ${NAME:-k31duo-sim} --network none --ulimit core=0 ${CPUS:+--cpuset-cpus $CPUS} --cpu-shares 64 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 ${SIM_RANKS:+-e SIM_RANKS} ${SIM_KILL:+-e SIM_KILL} ${SIM_LINK_FAIL:+-e SIM_LINK_FAIL} ${SIM_ENV:-} ${SIM_CMD:+-e SIM_CMD} -v "$LC:/usr/lib/aarch64-linux-gnu/libcuda.so.1:ro" \
  -v "$REPO:/r:ro" -v "$OUT:/out" -v "$(readlink -f "$MODEL"):/model:ro" -v "$(readlink -f "$DRAFT"):/draft:ro" \
  --entrypoint nice $IMG -n 19 python3 -I /r/duo/sim/sim.py ${1:-all}
