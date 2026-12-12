#!/bin/bash
# The speeds in README.md, measured through the running service (start it with ./duo.sh up; nothing else may use it):
#   lil     lil-bench's standard profile: one conversation, prompts of 32K and 128K tokens (about 20 minutes)
#   many    1, 2, 3 and 4 conversations at once, two rounds of 1,024 tokens each (about 5 minutes)
#   long    a 32K and a 128K prompt of real source code, read once each (about 3 minutes)
# usage, on the station the service runs on: tools/bench/duo_speed.sh [lil] [many] [long]     (default: lil many)
# Results: state/speed/<time>/.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO" || exit 1
[ -f pair.env ] && . ./pair.env
PORT=${SERVE_PORT:-8113}
URL=http://127.0.0.1:$PORT
METRICS=http://${LINK_HERE:?set LINK_HERE in pair.env}:${ENGINE_PORT:-18114}
curl -s -m 5 "$URL/duo/health" | grep -q '"ready": true' || { echo "the service is not running on $URL (./duo.sh status)"; exit 1; }
OUT=$REPO/state/speed/$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
[ $# -gt 0 ] || set -- lil many
rc=0
for w in "$@"; do
  case $w in
    lil) NAME=derpk31duo PORT=$PORT STATE=$REPO/state tools/bench/lil_bench.sh 2>&1 | tee "$OUT/lil.log"; [ "${PIPESTATUS[0]}" = 0 ] || rc=1;;
    many) python3 -I duo/lcbench.py "$URL" decode "$OUT/many.json" --cells 1,2,3,4 --metrics "$METRICS" 2>&1 | tee "$OUT/many.log"
          [ "${PIPESTATUS[0]}" = 0 ] || rc=1;;
    long) python3 -I duo/lcbench.py "$URL" prompt "$OUT/long.json" --lengths 32768,131072 --reps 1 --tag "$RANDOM" 2>&1 | tee "$OUT/long.log"
          [ "${PIPESTATUS[0]}" = 0 ] || rc=1;;
    *) echo "$w: lil, many or long"; exit 1;;
  esac
done
./duo.sh status
echo "results in $OUT"
exit $rc
