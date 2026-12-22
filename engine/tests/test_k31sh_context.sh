#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: CONTEXT and KV_FORMAT (docs/long-context.md). Unset (and
# CONTEXT=256K, KV_FORMAT=fp8): the docker commands byte for byte those of the k31.sh in git's HEAD (profiles fast,
# default, duo). CONTEXT=1M: --max-model-len 1048576, K31_DRAFT_KV_HOST=1 in the engine's environment, the engine's
# memory limit grown by the drafter's host region (kv_layout: the duo's 20 GiB with images = 77 blocks x 335,544,320 B
# = 24.06 -> 25 GiB: 420g -> 445g) and one line saying so; a MAXLEN in the environment wins. Too little KV memory
# for 1M (fast's 16 GiB): the profile's KV_BYTES raised to what fits (19 GiB), one line; a KV_BYTES given in the
# environment that is too small: refused before anything starts, the line names the KV_BYTES that fits. K31_DRAFT_KV_HOST=1 alone at 256K (capacity): the switch and the limit, MAXLEN kept. KV_FORMAT=fp8i4: vLLM's MXFP4 index keys
# (--attention-config). CONTEXT or KV_FORMAT values not built or not known: refused before anything starts. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_context.sh [WORKDIR]      (K31SH_BASE=REV: compare with that revision's k31.sh, default HEAD)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
config() { { echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "DRAFT=$W/draft"
             echo "MEANS_DIR=$W/means"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"
             echo "KV_HOST_GB=0"; echo "KDA_RECOVER=0"; } > "$W/$1/config.env"; }
cat > "$W/bin/docker" <<'EOF'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
[ "$1" = run ] && echo "env K31_DRAFT_KV_HOST=${K31_DRAFT_KV_HOST:-}" >> "$STUB_LOG"
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; esac
exit 0
EOF
printf '#!/bin/bash\ncase "$*" in *http_code*) printf 200 ;; *) echo "{}" ;; esac\n' > "$W/bin/curl"
cat > "$W/bin/nvidia-smi" <<'EOF'
#!/bin/bash
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
EOF
chmod +x "$W/bin/"*
printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $((494 << 20)) $((100 << 20)) > "$W/meminfo"
FAIL=0
run() { local case=$1 tree=$2 prof=$3; shift 3; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/$tree/engine/k31.sh" up "$prof" 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"
  ENVL=$(grep '^env ' "$STUB_LOG" | tail -1); }
host_on() { case "$RUN" in *"-e K31_DRAFT_KV_HOST "*) [ "$ENVL" = "env K31_DRAFT_KV_HOST=1" ];; *) return 1;; esac; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

config repo
BASE=${K31SH_BASE:-HEAD}
if git -C "$SRC" cat-file -e "$BASE:engine/k31.sh" 2>/dev/null; then
  mkdir -p "$W/head/engine" "$W/head/tools/runner/universes"
  git -C "$SRC" show "$BASE:engine/k31.sh" > "$W/head/engine/k31.sh"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/head/engine/"
  config head
  for p in fast default duo; do
    run h-$p head $p; A=$(echo "$RUN" | sed "s#$W/head#TREE#g")
    run n-$p repo $p; B=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    run c-$p repo $p CONTEXT=256K KV_FORMAT=fp8; C=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    { [ -n "$A" ] && [ "$A" = "$B" ] && [ "$A" = "$C" ]; } \
      && pass "profile $p, CONTEXT and KV_FORMAT unset, and CONTEXT=256K KV_FORMAT=fp8: docker commands byte for byte those of $BASE's k31.sh" \
      || fail "$p differs: $(diff <(echo "$A" | tr ' ' '\n') <(echo "$B" | tr ' ' '\n') | head -6 | tr '\n' ' ')"
  done
else
  echo "SKIP the comparison with git's HEAD (no git here)"
fi
run duo1m repo duo CONTEXT=1M
{ [ "$RC" = 0 ] && has "--max-model-len 1048576" && host_on && has "--kv-cache-memory-bytes 21474836480" \
  && has "--memory 445g" && ! has '"kv_cache_dtype":"fp8"' \
  && said "the drafter's keys and values in host memory (K31_DRAFT_KV_HOST=1): 25 GiB pinned; the engine's memory limit 445g before the KV store"; } \
  && pass "profile duo, CONTEXT=1M (as in 1.3): MAXLEN 1,048,576, 22 GiB (20 of KV beside the images), the BF16 drafter in host memory (77 blocks: 25 GiB, the limit 445g), one line" \
  || fail "duo1m (rc $RC): $(echo "$OUT" | grep -iE 'drafter|CONTEXT' | head -2 | tr '\n' ' ')"
run duo1m0 repo duo CONTEXT=1M VISION=0
{ [ "$RC" = 0 ] && has "--max-model-len 1048576" && has "--kv-cache-memory-bytes 23622320128" && has "--memory 447g"; } \
  && pass "profile duo, CONTEXT=1M VISION=0: 22 GiB of KV, 84 blocks: the limit + 27 GiB (BF16 drafter, as in 1.3)" || fail "duo1m0 (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run mx repo duo CONTEXT=1M MAXLEN=500000
{ [ "$RC" = 0 ] && has "--max-model-len 500000" && host_on; } \
  && pass "CONTEXT=1M with MAXLEN=500000 in the environment: MAXLEN 500,000, the drafter still in host memory" || fail "mx (rc $RC)"
run f1m repo fast CONTEXT=1M
{ [ "$RC" = 0 ] && has "--max-model-len 1048576" && has "--kv-cache-memory-bytes 20401094656" \
  && said "CONTEXT=1M: KV_BYTES raised from the profile's 16 GiB to 19 GiB"; } \
  && pass "profile fast (16 GiB), CONTEXT=1M: the profile's KV_BYTES raised to the 19 GiB one 1M request needs, one line" \
  || fail "f1m (rc $RC): $(echo "$OUT" | grep CONTEXT | tail -1)"
run f1mk repo fast CONTEXT=1M KV_BYTES=17179869184
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "set KV_BYTES=20401094656 (19 GiB)"; } \
  && pass "profile fast, CONTEXT=1M with KV_BYTES=16 GiB given: refused before anything starts, names 19 GiB" \
  || fail "f1mk (rc $RC): $(echo "$OUT" | tail -1)"
run f1m19 repo fast CONTEXT=1M KV_BYTES=20401094656
{ [ "$RC" = 0 ] && has "--max-model-len 1048576" && has "--kv-cache-memory-bytes 20401094656" && ! said "raised"; } \
  && pass "profile fast, CONTEXT=1M KV_BYTES=19 GiB: starts at 1,048,576 as given" || fail "f1m19 (rc $RC): $(echo "$OUT" | tail -1)"
run f1mv repo fast CONTEXT=1M VISION=1
{ [ "$RC" = 0 ] && has "--kv-cache-memory-bytes 20401094656" && has "--max-model-len 1048576" \
  && said "raised from the profile's 16 GiB to 21 GiB (19 GiB beside the images' 2)"; } \
  && pass "profile fast, CONTEXT=1M VISION=1: 16 GiB raised to 21 (19 beside the images' 2)" || fail "f1mv (rc $RC): $(echo "$OUT" | grep CONTEXT | tail -1)"
run f1mvk repo fast CONTEXT=1M VISION=1 KV_BYTES=20401094656
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "beside the images' 2 GiB: set KV_BYTES=22548578304 (21 GiB)"; } \
  && pass "profile fast, CONTEXT=1M VISION=1 with 19 GiB given: refused, names 21 GiB (the images' 2 counted)" || fail "f1mvk (rc $RC): $(echo "$OUT" | tail -1)"
run h256 repo duo
{ [ "$RC" = 0 ] && has "--max-model-len 262144" && host_on && has "--kv-cache-memory-bytes 16213082112" && has "--memory 482g" \
  && has '"kv_cache_dtype":"fp8"' && said "10 GiB pinned; the engine's memory limit 430g"; } \
  && pass "profile duo (1.4): the FP8 drafter in host memory at 256K, 17,510 MiB (15,462 of KV beside the images: 58 blocks, 10 GiB pinned, the limit 430g; 482g with 1.6's lo2 shelf)" \
  || fail "h256 (rc $RC): $(echo "$OUT" | grep -i drafter | tail -1)"
run d12 repo duo K31_DRAFT_KV_HOST=0 KV_DRAFT=bf16 KV_BYTES=23622320128
{ [ "$RC" = 0 ] && has "--max-model-len 262144" && ! host_on && has "--kv-cache-memory-bytes 21474836480" \
  && ! has '"kv_cache_dtype":"fp8"' && has "--memory 472g" && grep -q -- "--hbm-map /engine/profiles/hbm-map-duo.json " "$STUB_LOG"; } \
  && pass "profile duo with 1.3's settings given (K31_DRAFT_KV_HOST=0 KV_DRAFT=bf16 KV_BYTES=22 GiB; the profile's map is 1.2's): no host region, 20 GiB of KV (the limit 420g; 472g with 1.6's lo2 shelf)" \
  || fail "d12 (rc $RC)"
run i4 repo duo CONTEXT=1M KV_FORMAT=fp8i4
{ [ "$RC" = 0 ] && has '--attention-config {"indexer_kv_dtype":"mxfp4"}' && has "--max-model-len 1048576" && has "--memory 447g"; } \
  && pass "profile duo, CONTEXT=1M KV_FORMAT=fp8i4: vLLM's MXFP4 index keys, MAXLEN 1M, 84 blocks of 253,231,104 B: the limit + 27 GiB (BF16 drafter)" \
  || fail "i4 (rc $RC): $(echo "$OUT" | grep -iE 'drafter|format' | tail -2 | tr '\n' ' ')"
run dr repo duo KV_DRAFT=fp8
{ [ "$RC" = 0 ] && has '"kv_cache_dtype":"fp8"' && has "--max-model-len 262144" && has "--kv-cache-memory-bytes 16213082112" \
  && host_on; } \
  && pass "profile duo, KV_DRAFT=fp8 given (the 1.4 default): the speculative config's kv_cache_dtype fp8, MAXLEN and KV as the profile has them" \
  || fail "dr (rc $RC)"
run dr1m repo duo CONTEXT=1M KV_DRAFT=fp8
{ [ "$RC" = 0 ] && has '"kv_cache_dtype":"fp8"' && host_on && has "--memory 433g" \
  && said "the drafter's keys and values in host memory (K31_DRAFT_KV_HOST=1): 13 GiB pinned"; } \
  && pass "profile duo, CONTEXT=1M KV_DRAFT=fp8 given: the drafter's host region halves (77 x 167,772,160 B: 13 GiB, the limit 433g)" \
  || fail "dr1m (rc $RC): $(echo "$OUT" | grep -i drafter | tail -1)"
for bad in "CONTEXT=2M" "CONTEXT=512K" "KV_FORMAT=fp4" "KV_FORMAT=bf16" "KV_FORMAT=int3" "KV_DRAFT=fp4" "KV_DRAFT=int8"; do
  run bad repo duo $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-90))" \
    || fail "$bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH CONTEXT: ALL PASS" || echo "K31SH CONTEXT: FAILED"
exit $FAIL
