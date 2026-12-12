#!/bin/bash
# B's engine mode against the engine's requester on this station's GB300 (both processes on it: a function check, the
# times mean nothing): bsvc.py --engine in the background (svc.sh ENGINE=1), then test_engine_mode.py in a second
# container of the serving image with the same mounts; B stopped at the end.
#   GPU=GPU-... MODEL=... HI2=... STATE=... OUTDIR=... duo/test_engine_mode.sh [ADDR]     (ADDR: this station's cable
#   address, default: found on the RDMA ports)                                -> "ENGINE MODE: ALL PASS"
# WING=1: the wing instead (B with the wing map's banks of layers 1-3; test_wing_mode.py)   -> "WING MODE: ALL PASS"
# PEER_FIRST=1: B's wing graphs answer the peer rows before the shared gate projection (K31_DUO_PEER_FIRST)
# Then the clock map of the test's pings (clockmap.py --same-station: one station, so B's clock is A's)
#                                                                                             -> "CLOCK MAP: ALL PASS"
set -u
TREE=$(cd "$(dirname "$0")/.." && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
ADDR=${1:-$(python3 -I "$(dirname "$0")/rdmaaddr.py" --pick | cut -d" " -f5)}
: "${GPU:?}" "${MODEL:?}" "${HI2:?}" "${STATE:?}" "${OUTDIR:?}"
mkdir -p "$OUTDIR"
TESTPY=test_engine_mode.py BARGS=()
if [ "${WING:-0}" = 1 ]; then
  TESTPY=test_wing_mode.py BARGS=(--wing /engine/profiles/vtest/wing-14240.json --wing-layers 1,2,3)
fi
(cd $TREE && ENGINE=1 NAME=duo-bsvc-test timeout -s KILL 1200 bash duo/svc.sh --bind $ADDR --port 18829 --core 6 --core2 7 \
  --accept-s 600 "${BARGS[@]}") < /dev/null > $OUTDIR/b.out 2>&1 &
BPID=$!
trap 'docker kill duo-bsvc-test duo-eng-test > /dev/null 2>&1' EXIT
for i in $(seq 1 120); do grep -q "engine mode ready" $OUTDIR/b.out 2> /dev/null && break; kill -0 $BPID 2> /dev/null || break; sleep 5; done
grep -q "engine mode ready" $OUTDIR/b.out || { echo "B did not start: $(tail -3 $OUTDIR/b.out)"; exit 1; }
envs=()
while IFS= read -r kv; do envs+=(-e "$kv"); done < <(bash -c ". '$TREE/engine/profiles/fast.env' > /dev/null 2>&1
  for v in K31_W8A16_CFG K31_MARLIN_TABLE K31_W8_MARLIN K31_W8A16_OVERRIDE K31_PDL K31_I8_PDL; do echo \"\$v=\${!v}\"; done")
timeout -s KILL 1200 docker run --rm --name duo-eng-test --network host --ulimit core=0 --ulimit memlock=-1:-1 \
  --device /dev/infiniband/uverbs0 --device /dev/infiniband/uverbs1 --device "nvidia.com/gpu=$GPU" --cpuset-cpus 8-31 \
  --user "$(id -u):$(id -g)" -e HOME=/state -e TORCH_EXTENSIONS_DIR=/state/torch_ext -e PYTHONUNBUFFERED=1 \
  -e ENGINE=/engine -e K31_DUO_PEER=$ADDR:18829 -e K31_DUO_CORE=12 -e K31_DUO_PMAP=/engine/profiles/vtest/wing-14240.json \
  -e K31_DUO_PEER_FIRST=${PEER_FIRST:-0} \
  "${envs[@]}" \
  -v "$TREE/engine:/engine:ro" -v "$TREE/duo:/src:ro" -v "$TREE/build/duo:/duo:ro" -v "$TREE/duo:/duo-src:ro" \
  -v "$MODEL:/model:ro" -v "$STATE:/state" -v "$OUTDIR:/out" --entrypoint python3 "$IMG" -I /src/$TESTPY \
  > $OUTDIR/test.out 2>&1
rc=$?
for i in $(seq 1 30); do grep -q "connection 1 closed" $OUTDIR/b.out 2> /dev/null && break; sleep 2; done   # B's records
docker kill duo-bsvc-test > /dev/null 2>&1
wait $BPID 2> /dev/null
if [ $rc = 0 ]; then
  timeout -s KILL 300 docker run --rm --network none --ulimit core=0 --cpuset-cpus 8-31 --user "$(id -u):$(id -g)" \
    -v "$TREE/duo:/src:ro" -v "$OUTDIR:/out" --entrypoint python3 "$IMG" -I /src/clockmap.py --a /out/a-dump.json \
    --b /out/b-stamps-1-1.npy --same-station > $OUTDIR/clock.out 2>&1
  rc=$?
fi
grep -E "^PASS|^FAIL|ENGINE MODE|WING MODE|Error|error" $OUTDIR/test.out | tail -12
grep -E "^PASS|^FAIL|CLOCK MAP" $OUTDIR/clock.out 2> /dev/null
grep -E "connection [0-9]+ closed" $OUTDIR/b.out | cut -c1-300
exit $rc
