#!/bin/bash
# Every test that needs no GPU, each in the vLLM image (CPU only, no network), one after another; the one that needs rsync
# (duo/test_datasync_cpu.py) on this machine. Ends with one line:
#   CPU TESTS: ALL PASS (N passed, M skipped: reasons)      or      CPU TESTS: K FAILED: names (their output: out/cpu-tests/)
# A test whose library is not built says so and is skipped (BUILD=1 builds them first: ./build.sh, about 5 minutes).
#   bash duo/run_cpu_tests.sh [PATTERN]      (only the tests whose names hold PATTERN; CPUS=60-63: the cores they may
#                                             use; JOBS=4: that many at once; IMG: another image)
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
OUT=$REPO/out/cpu-tests
JOBS=${JOBS:-1}
mkdir -p "$OUT"
cd "$REPO"
if [ "${BUILD:-0}" = 1 ]; then
  echo "building the native libraries (./build.sh) ..."
  bash build.sh > "$OUT/build.out" 2>&1 || { echo "CPU TESTS: the build failed (see $OUT/build.out)"; exit 1; }
  docker run --rm --network none --ulimit core=0 ${CPUS:+--cpuset-cpus $CPUS} --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$REPO":/w -w /w --entrypoint bash "$IMG" -c 'engine/k31_engine/csrc/build_late.sh emu' >> "$OUT/build.out" 2>&1 \
    || { echo "CPU TESTS: the late tier's host build failed (see $OUT/build.out)"; exit 1; }
fi
TESTS=$(ls engine/tests/test_*_cpu*.py duo/test_*_cpu*.py 2> /dev/null | grep -- "${1:-}")
[ -n "$TESTS" ] || { echo "CPU TESTS: no test matches '${1:-}'"; exit 1; }
one() {   # one test: its output in $OUT/NAME.out, its exit status in $OUT/NAME.rc
  local t=$1 n
  n=$(basename "$t" .py)
  if [ "$n" = test_datasync_cpu ]; then          # (needs rsync, which the image has not)
    if command -v rsync > /dev/null && command -v python3 > /dev/null; then
      timeout 900 python3 -I "$t" > "$OUT/$n.out" 2>&1
    else
      echo "DATASYNC CPU: SKIPPED (no rsync or python3 on this machine)" > "$OUT/$n.out"; true
    fi
  else
    timeout 1800 docker run --rm --ulimit core=0 --network none ${CPUS:+--cpuset-cpus $CPUS} --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e PYTHONPATH=/w/engine -v "$REPO:/w" -v "$REPO/engine:/engine" -w /w --entrypoint nice "$IMG" -n 19 \
      python3 "$t" > "$OUT/$n.out" 2>&1
  fi
  echo $? > "$OUT/$n.rc"
}
t0=$(date +%s)
k=0
for t in $TESTS; do
  one "$t" &
  k=$((k + 1))
  [ $((k % JOBS)) = 0 ] && wait
done
wait
pass=0; skip=(); fail=()
for t in $TESTS; do
  n=$(basename "$t" .py)
  rc=$(cat "$OUT/$n.rc" 2> /dev/null || echo 1)
  last=$(grep -v '^\s*$' "$OUT/$n.out" 2> /dev/null | tail -1)
  if [ "$rc" = 0 ] && [[ "$last" == *SKIPPED* ]]; then
    skip+=("$n: $(sed -n 's/.*SKIPPED *(\(.*\)).*/\1/p' <<< "$last" | cut -c1-120)")
    echo "skip  $n: ${last:0:150}"
  elif [ "$rc" = 0 ]; then
    pass=$((pass + 1)); echo "pass  $n"
  else
    fail+=("$n"); echo "FAIL  $n (exit $rc): ${last:0:150}"
  fi
done
secs=$(( $(date +%s) - t0 ))
if [ ${#fail[@]} = 0 ]; then
  if [ ${#skip[@]} = 0 ]; then echo "CPU TESTS: ALL PASS ($pass passed, $((secs / 60)) min)"
  else printf 'CPU TESTS: ALL PASS (%d passed, %d skipped: %s; %d min)\n' $pass ${#skip[@]} "$(printf '%s; ' "${skip[@]}" | sed 's/; $//')" $((secs / 60))
  fi
  exit 0
fi
echo "CPU TESTS: ${#fail[@]} FAILED: ${fail[*]} (their output: $OUT/)"
exit 1
