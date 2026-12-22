#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: K31_PROMPT_PIECE (engine/profiles/duo.env, docs/prefill.md).
# Unset: 8,192-row pieces joined with a rest of up to 4,096 rows (K31_PROMPT_JOIN=4096, duo.env's default since 1.5:
# vLLM's --max-num-batched-tokens, the exchange's prompt slots K31_LS_TBIG and the RTX band's bulk request
# K31_BAND_BULK_ROWS at 12,288, MegaMoE's 8,192-row buffer: K31_MEGAMOE_ROWS=8192). 16384: 16,384 for the first
# three, MegaMoE's 8,192-row buffer kept (K31_MEGAMOE_ROWS=8192; a K31_MEGAMOE_ROWS given by the caller wins); with
# CONTEXT=1M refused since 1.5. Any other value: refused before anything starts. The engine and the band sidecar get the
# same values. K31_INDEXER_LOGITS_MB (the index branch's score budget): unset, duo.env's 2048 since 1.5; a number of
# MiB: -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB with it; anything else refused. K31_PROMPT_JOIN=N: vLLM, the exchange's
# slots and the band's request at 8,192 + N rows; above 8191, with leading zeros or with 16,384-row pieces refused.
# K31_PROMPT_TAIL: off (the default; the same command as unset); split (not offered in 1.5) and other values refused.
# K31_WARM_SIZES: row counts
# separated by commas, passed to the engine; anything else refused. Nothing starts: the stubs log their arguments and
# their values.
#   engine/tests/test_k31sh_piece.sh [WORKDIR]
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
{ echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "DRAFT=$W/draft"
  echo "MEANS_DIR=$W/means"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"
  echo "KV_HOST_GB=0"; echo "KDA_RECOVER=0"; } > "$W/repo/config.env"
cat > "$W/bin/docker" <<'EOF'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
if [ "$1" = run ]; then
  case "$*" in *band.sidecar*) k=band;; *) k=engine;; esac
  echo "env $k TBIG=${K31_LS_TBIG:-} BULK=${K31_BAND_BULK_ROWS:-} MEGAMOE=${K31_MEGAMOE_ROWS:-} PIECE=${K31_PROMPT_PIECE:-}" >> "$STUB_LOG"
fi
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
run() { local case=$1; shift; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up duo 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); BAND=$(grep '^env band ' "$STUB_LOG" | tail -1); }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

run p8
{ [ "$RC" = 0 ] && has "--max-num-batched-tokens 12288 " && [ "$ENG" = "env engine TBIG=12288 BULK=12288 MEGAMOE=8192 PIECE=" ] \
  && [ "$BAND" = "env band TBIG=12288 BULK=12288 MEGAMOE=8192 PIECE=" ]; } \
  && pass "profile duo, K31_PROMPT_PIECE unset: 8,192-row pieces with the 1.5 join (vLLM, TBIG and the band's bulk 12288, MegaMoE's 8,192-row buffer)" \
  || fail "p8 (rc $RC): $(echo "$RUN" | grep -o -- '--max-num-batched-tokens [0-9]*'); $ENG; $BAND"
run p16 K31_PROMPT_PIECE=16384
{ [ "$RC" = 0 ] && has "--max-num-batched-tokens 16384 " && has "-e K31_PROMPT_PIECE " \
  && [ "$ENG" = "env engine TBIG=16384 BULK=16384 MEGAMOE=8192 PIECE=16384" ] \
  && [ "$BAND" = "env band TBIG=16384 BULK=16384 MEGAMOE=8192 PIECE=16384" ] \
  && grep -- '-m band.sidecar' "$STUB_LOG" | grep -q -- "-e K31_BAND_BULK_ROWS=16384 "; } \
  && pass "K31_PROMPT_PIECE=16384: vLLM 16384, TBIG 16384, the band's bulk 16384 (engine and sidecar), MegaMoE's buffer kept at 8,192" \
  || fail "p16 (rc $RC): $(echo "$RUN" | grep -o -- '--max-num-batched-tokens [0-9]*'); $ENG; $BAND"
run p16m K31_PROMPT_PIECE=16384 K31_MEGAMOE_ROWS=0
{ [ "$RC" = 0 ] && has "--max-num-batched-tokens 16384 " && [ "$ENG" = "env engine TBIG=16384 BULK=16384 MEGAMOE=0 PIECE=16384" ]; } \
  && pass "K31_PROMPT_PIECE=16384 with K31_MEGAMOE_ROWS=0 given: the caller's 0 (one MegaMoE call, the larger buffer)" \
  || fail "p16m (rc $RC): $ENG"
run p16c K31_PROMPT_PIECE=16384 CONTEXT=1M
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && [[ "$OUT" == *"not offered with CONTEXT=1M"* ]]; } \
  && pass "K31_PROMPT_PIECE=16384 with CONTEXT=1M: refused before anything starts (since 1.5; test_k31sh_15.sh)" \
  || fail "p16c (rc $RC): $(echo "$OUT" | tail -1 | cut -c1-120)"
run p8c CONTEXT=1M
{ [ "$RC" = 0 ] && has "--max-num-batched-tokens 8192 " && [ "$ENG" = "env engine TBIG=8192 BULK=8192 MEGAMOE=0 PIECE=" ]; } \
  && pass "CONTEXT=1M alone: 8,192-row pieces" || fail "p8c (rc $RC): $ENG"
for bad in 12288 32768 4096 x; do
  run bad K31_PROMPT_PIECE=$bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ] && [[ "$OUT" == *"8192 (the default) or 16384"* ]]; } \
    && pass "K31_PROMPT_PIECE=$bad: refused before anything starts" || fail "K31_PROMPT_PIECE=$bad (rc $RC): $(echo "$OUT" | tail -1)"
done
run j4 K31_PROMPT_JOIN=4096
{ [ "$RC" = 0 ] && has "--max-num-batched-tokens 12288 " && has "-e K31_PROMPT_JOIN " \
  && [ "$ENG" = "env engine TBIG=12288 BULK=12288 MEGAMOE=8192 PIECE=" ] \
  && grep -- '-m band.sidecar' "$STUB_LOG" | grep -q -- "-e K31_BAND_BULK_ROWS=12288 "; } \
  && pass "K31_PROMPT_JOIN=4096: vLLM 12288, TBIG and the band's bulk 12288, MegaMoE's 8,192-row buffer kept" \
  || fail "j4 (rc $RC): $(echo "$RUN" | grep -o -- '--max-num-batched-tokens [0-9]*'); $ENG"
for bad in "K31_PROMPT_JOIN=9000" "K31_PROMPT_JOIN=x" "K31_PROMPT_JOIN=04096" "K31_PROMPT_JOIN=4096 K31_PROMPT_PIECE=16384"; do
  run jbad $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-80))" \
    || fail "$bad (rc $RC)"
done
run w1 K31_WARM_SIZES=64,768,7168
{ [ "$RC" = 0 ] && has "-e K31_WARM_SIZES " && has "--max-num-batched-tokens 12288 "; } \
  && pass "K31_WARM_SIZES=64,768,7168: the engine gets it, the pieces as without it" || fail "w1 (rc $RC)"
for bad in "K31_WARM_SIZES=64,x" "K31_WARM_SIZES=064" "K31_WARM_SIZES=64,,768"; do
  run wbad $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts" || fail "$bad (rc $RC)"
done
run tbad K31_PROMPT_TAIL=1
{ [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "K31_PROMPT_TAIL=1: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-60))" \
  || fail "tbad (rc $RC)"
run t1 K31_PROMPT_TAIL=split
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && [[ "$OUT" == *"is not offered"* ]]; } \
  && pass "K31_PROMPT_TAIL=split: refused before anything starts (not offered in 1.5)" || fail "t1 (rc $RC)"
run t0 K31_PROMPT_TAIL=off
T0=$RUN; run td
{ [ -n "$T0" ] && [ "$T0" = "$RUN" ]; } && pass "K31_PROMPT_TAIL=off and unset (the default): the same engine command" \
  || fail "t0: $(diff <(echo "$T0" | tr ' ' '\n') <(echo "$RUN" | tr ' ' '\n') | head -4 | tr '\n' ' ')"
run i0 CONTEXT=1M
{ [ "$RC" = 0 ] && has "-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=2048 "; } \
  && pass "K31_INDEXER_LOGITS_MB unset: duo.env's 2,048 MiB since 1.5 (-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=2048)" || fail "i0 (rc $RC)"
run i2 CONTEXT=1M K31_INDEXER_LOGITS_MB=2048
{ [ "$RC" = 0 ] && has "-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=2048 " && has "--max-model-len 1048576"; } \
  && pass "K31_INDEXER_LOGITS_MB=2048: -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=2048 in the engine's command" \
  || fail "i2 (rc $RC): $(echo "$RUN" | grep -o -- '-e VLLM_SPARSE[^ ]*')"
for bad in 2g 0 0512 -1; do
  run ibad K31_INDEXER_LOGITS_MB=$bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ] && [[ "$OUT" == *"a number of MiB"* ]]; } \
    && pass "K31_INDEXER_LOGITS_MB=$bad: refused before anything starts" || fail "K31_INDEXER_LOGITS_MB=$bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH PIECE: ALL PASS" || echo "K31SH PIECE: FAILED"
exit $FAIL
