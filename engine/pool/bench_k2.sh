#!/bin/bash
# The Grace pool on hi2-k1 against hi2-k2 records (packed block scales, cpustage_k2.h): the same experts in both
# formats, the hi2-k2 ones read in place and unpacked first. A load-window measurement, as bench_pool.sh: run it with
# the engine and the band sidecar down (it spins the pool's cores plus one poster core, about four minutes).
#   engine/pool/bench_k2.sh [LOG]              (LOG default: build/pool/bench-k2-<date>.log)
# Env: POOL_CORE0 (24), THREADS ("48 32": the pool sizes to time, each from POOL_CORE0), POSTER (POOL_CORE0 - 1), HI2 (a
# hi2-k1 record file: real records, converted in memory; default synthetic), N (500 jobs per case), RECORDS (96: cold
# records), ROUNDS (3: the formats are interleaved in each round, so drift shows as a spread, not as a difference), IMG;
# EXC ("FILE:N ...": hi2-k1 files in HI2's directory and a record number each, for the self-test on experts whose
# scales need exception entries, three records from N on).
# It runs, in the vLLM image:
#   1. the self-test's hi2-k2 section on these cores (real NEON code, both builds): every job bit-equal to hi2-k1's
#   2. per round and pool size: --bench-late with --fmt k1, k2 (in place), k2u (unpacked first): late jobs of 1 / 3 /
#      5 / 7 / 8 records x 5 rows, back to back and in pairs
# and prints one table: microseconds per record (median of the rounds' medians) by format, pool size and job size, and
# hi2-k2 relative to hi2-k1. Read "5 records, 2 rows per record, back to back" first: the late tier's usual job.
set -u
D=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$D/../.." && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
C0=${POOL_CORE0:-24}
THREADS=${THREADS:-48 32}
NTMAX=0; for nt in $THREADS; do [ "$nt" -gt "$NTMAX" ] && NTMAX=$nt; done
POSTER=${POSTER:-$((C0 - 1))}
N=${N:-500}
RECORDS=${RECORDS:-96}
ROUNDS=${ROUNDS:-3}
LOG=${1:-$REPO/build/pool/bench-k2-$(date +%Y%m%d-%H%M%S).log}
mkdir -p "$(dirname "$LOG")"
MNT=()
HARG=""
if [ -n "${HI2:-}" ]; then
  MNT=(-v "$(dirname "$HI2")":/hi2:ro)
  HARG="--hi2 /hi2/$(basename "$HI2")"
fi
if docker ps --format '{{.Names}}' | grep -q .; then
  echo "note: containers are running (the bench wants a quiet host):"
  docker ps --format '  {{.Names}} {{.Status}}'
fi
echo "Grace pool, hi2-k1 against hi2-k2: pools of $THREADS threads from core $C0, poster on $POSTER, $N jobs per case, $ROUNDS rounds, log $LOG"
docker run --rm --name k31-pool-bench-k2 --network none --ulimit core=0 --cpuset-cpus "$POSTER,$C0-$((C0 + NTMAX - 1))" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO":/repo "${MNT[@]}" -w /repo --entrypoint bash "$IMG" -c "
set -u
engine/pool/build.sh /repo/build/pool > /dev/null || exit 2
B=/repo/build/pool
rc=0
echo '== 1. self-test, hi2-k2 section'; date
for b in cpustage_test cpustage_test_sdot; do
  \$B/\$b --k2-only $HARG | grep -E 'build:|pool of|jobs on one thread|scale words|records \(|PASS|FAIL' || rc=1
  [ \${PIPESTATUS[0]} = 0 ] || rc=1
done
for x in ${EXC:-}; do
  echo \"== 1. self-test, hi2-k2 section, records of \$x\"
  \$B/cpustage_test --k2-only --hi2 /hi2/\${x%%:*} --hi2-first \${x##*:} | grep -E 'records \\(|jobs on one thread|scale words|PASS|FAIL' || rc=1
  [ \${PIPESTATUS[0]} = 0 ] || rc=1
done
[ \$rc = 0 ] || { echo 'the hi2-k2 self-test FAILED: no bench'; exit 1; }
for round in \$(seq 1 $ROUNDS); do
  for nt in $THREADS; do
    for fmt in k1 k2 k2u; do
      echo \"== 2. round \$round, \$nt threads, fmt \$fmt\"; date
      \$B/cpustage_test --bench-late \$nt $C0 $N --poster $POSTER --records $RECORDS --fmt \$fmt $HARG || rc=1
    done
  done
done
date
exit \$rc" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
# the table: median over the rounds of each case's median microseconds per record
python3 -I - "$LOG" <<'PY' | tee -a "$LOG"
import re, sys, statistics
cur, rows = None, {}
for line in open(sys.argv[1]):
    m = re.match(r"== 2\. round (\d+), (\d+) threads, fmt (\w+)", line)
    if m:
        cur = (int(m.group(2)), m.group(3))
        continue
    m = re.match(r"(back-to-back|pairs \(/2\))\s+(\d+)\s+(\d+)\s+\|\s+([0-9.]+)\s.*\|\s+([0-9.]+)\s+\|\s+([0-9.]+)\s*$", line)
    if m and cur:
        rows.setdefault((cur[0], m.group(1), int(m.group(2)), int(m.group(3))), {}).setdefault(cur[1], []).append(
            (float(m.group(6)), float(m.group(5))))
if not rows:
    print("bench_k2: no result lines")
    sys.exit(0)
print("== 3. microseconds per record (median of the rounds; in brackets: the rounds' range), hi2-k2 over hi2-k1")
print("threads mode          records rows/rec |   hi2-k1          |   hi2-k2 in place          |   hi2-k2 unpacked")
for key in sorted(rows):
    r = rows[key]
    if "k1" not in r:
        continue
    def cell(f):
        v = [x[0] for x in r.get(f, [])]
        return (statistics.median(v), min(v), max(v)) if v else None
    a, b, c = cell("k1"), cell("k2"), cell("k2u")
    s = f"{key[0]:7d} {key[1]:13s} {key[2]:7d} {key[3]:8d} | {a[0]:6.1f} [{a[1]:.1f}, {a[2]:.1f}]"
    for x in (b, c):
        s += f" | {x[0]:6.1f} [{x[1]:.1f}, {x[2]:.1f}] x{x[0] / a[0]:.3f}" if x else " | -"
    print(s)
PY
exit $rc
