#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: 1.5's prompt settings in engine/profiles/duo.env (section 0;
# design review 17 section 2). By default each prompt piece's residency decision from its own scores
# (K31_RES_PROMPT_NOW=1) and the index budget of 2,048 MiB (-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=2048), with CONTEXT=1M
# too; the rows split with two cables (K31_LS_DEV2 set, as duo.sh and lc.sh set it): since 1.7 the sparse and the KDA
# layers (K31_PROMPT_ROWS_SPLIT=1, window RS4's rule), the sparse layers alone with CONTEXT=1M (dsa, with a line);
# off with one. Opt-ins taken: 16,384-row pieces, more promotions at 262,144 tokens, NB's per-token budget (no more
# promotions) with CONTEXT=1M, the split off, the budget at vLLM's 512, N off with 8,192-row pieces. Refused before
# anything starts: the split dsa or 1 on one cable; the KDA layers alone (kda); other split values; 16,384-row pieces with
# CONTEXT=1M, with more promotions or with N off; more promotions with CONTEXT=1M; a promotion flight that is not a number.
# Since window PFT: the join (its cases); the tail split not offered since window P15b (off by default and with
# CONTEXT=1M, off taken, split and other values refused). Since window U15: NB's budget per token by default at 262,144 tokens, 1.2's with CONTEXT=1M;
# K31_RES_PROMPT_NB=0 or the four values given turn it off. No refusal points at a document outside the public tree.
#   engine/tests/test_k31sh_15.sh [WORKDIR]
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
  echo "late $k TAIL=${K31_PROMPT_TAIL-unset} JOIN=${K31_PROMPT_JOIN-unset} WARM=${K31_WARM_SIZES-unset} SHX=${K31_PROMPT_SHX-unset} KDA=${K31_PROMPT_ROWS_KDA_ALIGN-}/${K31_PROMPT_ROWS_KDA_LEAD-}/${K31_PROMPT_ROWS_KDA_SIZES-}" >> "$STUB_LOG"
  echo "nb $k F=${K31_RES_PROMPT_FLIGHT-} R=${K31_RES_PROMPT_ROUNDS-} S=${K31_RES_PROMPT_SUB-} L=${K31_RES_PROMPT_LAG-}" >> "$STUB_LOG"
  echo "env $k NOW=${K31_RES_PROMPT_NOW:-} SPLIT=${K31_PROMPT_ROWS_SPLIT:-} PIECE=${K31_PROMPT_PIECE:-} FLIGHT=${K31_PROMOTE_FLIGHT:-}" >> "$STUB_LOG"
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
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); LATE=$(grep '^late engine ' "$STUB_LOG" | tail -1); NBL=$(grep '^nb engine ' "$STUB_LOG" | tail -1); BAND=$(grep '^env band ' "$STUB_LOG" | tail -1); }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

two() { run "$@" K31_LS_DEV2=mlx5_0 K31_LS_GID2=5; }
ok() {      # ok NAME WANT_ENV [MORE WORDS IN THE COMMAND]: started (rc 0), the engine's values as WANT_ENV
  local n=$1 want=$2; shift 2; local w
  [ "$RC" = 0 ] || { fail "$n: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  [ "$ENG" = "env engine $want" ] || { fail "$n: $ENG (want env engine $want)"; return; }
  for w in "$@"; do has "$w" || { fail "$n: no '$w' in the engine's command"; return; }; done
  pass "$n"
}
no() {      # no NAME WORDS: refused before anything starts, saying WORDS
  local n=$1 w=$2
  { [ "$RC" != 0 ] && [ -z "$RUN" ] && [[ "$OUT" == *"$w"* ]]; } && pass "$n: refused before anything starts" \
    || fail "$n (rc $RC): $(echo "$OUT" | tail -1 | cut -c1-140)"
}
B="-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=2048 "
late() {    # late NAME WORDS...: started, and every word in the late line
  local n=$1 w; shift
  [ "$RC" = 0 ] || { fail "$n: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  for w in "$@"; do [[ " $LATE " == *" $w"* ]] || { fail "$n: no '$w' in: $LATE"; return; }; done
  pass "$n"
}
two d2;  ok "the default, two cables: N on, the sparse and the KDA layers split, the index budget 2,048 MiB" "NOW=1 SPLIT=1 PIECE= FLIGHT=96" "$B" "--max-num-batched-tokens 12288 "
two d2k; late "the default, two cables: RS4's KDA rule (cut on 128, lead 256, the sizes from 2,048)" "KDA=128/256/2048,2112"
[[ "$LATE" == *",5504,5824,"*",16384" ]] && pass "the KDA sizes: 5,568-5,760 left out, up to 16,384" || fail "the KDA sizes: $LATE"
run d1;  ok "the default, one cable: N on, the split off, the index budget 2,048 MiB" "NOW=1 SPLIT=0 PIECE= FLIGHT=96" "$B"
two c2 CONTEXT=1M; ok "CONTEXT=1M, two cables: N on, the index budget, the sparse layers split (the KDA layers not measured there)" "NOW=1 SPLIT=dsa PIECE= FLIGHT=96" "$B" "--max-model-len 1048576"
[[ "$OUT" == *"K31_PROMPT_ROWS_SPLIT=dsa with CONTEXT=1M"* ]] && pass "CONTEXT=1M: a line says the KDA layers' split is off there" || fail "CONTEXT=1M: no line about the rows split"
two c3 CONTEXT=1M K31_PROMPT_ROWS_SPLIT=1; ok "CONTEXT=1M with K31_PROMPT_ROWS_SPLIT=1: taken, as asked" "NOW=1 SPLIT=1 PIECE= FLIGHT=96" "$B"
two sd K31_PROMPT_ROWS_SPLIT=dsa; ok "K31_PROMPT_ROWS_SPLIT=dsa with two cables: the sparse layers alone, as asked" "NOW=1 SPLIT=dsa PIECE= FLIGHT=96" "$B"
two ka K31_PROMPT_ROWS_KDA_ALIGN=64; late "K31_PROMPT_ROWS_KDA_ALIGN=64 given: the caller's value" "KDA=64/256/"
two s0 K31_PROMPT_ROWS_SPLIT=0; ok "K31_PROMPT_ROWS_SPLIT=0 with two cables: the split off" "NOW=1 SPLIT=0 PIECE= FLIGHT=96" "$B"
two p16 K31_PROMPT_PIECE=16384; ok "K31_PROMPT_PIECE=16384 (opt-in): N on" "NOW=1 SPLIT=1 PIECE=16384 FLIGHT=96" "--max-num-batched-tokens 16384 "
two pm K31_PROMOTE_FLIGHT=192 K31_PROMOTE_WORKERS=48 K31_RES_PROMPT_FLIGHT=1536 K31_RES_PROMPT_ROUNDS=20
ok "more promotions at 262,144 tokens (opt-in): taken" "NOW=1 SPLIT=1 PIECE= FLIGHT=192"
two nb CONTEXT=1M K31_RES_PROMPT_FLIGHT=1536 K31_RES_PROMPT_ROUNDS=20 K31_RES_PROMPT_SUB=2 K31_RES_PROMPT_LAG=4
ok "NB's per-token budget (no more promotions) with CONTEXT=1M: taken" "NOW=1 SPLIT=dsa PIECE= FLIGHT=96" "$B"
two i5 K31_INDEXER_LOGITS_MB=512; ok "K31_INDEXER_LOGITS_MB=512: vLLM's own budget, as asked" "NOW=1 SPLIT=1 PIECE= FLIGHT=96" "-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512 "
two n0 K31_RES_PROMPT_NOW=0; ok "K31_RES_PROMPT_NOW=0 with 8,192-row pieces: N off, as asked" "NOW=0 SPLIT=1 PIECE= FLIGHT=96"
run r1 K31_PROMPT_ROWS_SPLIT=dsa;                           no "the split dsa on one cable" "needs the second cable"
run r2 K31_PROMPT_ROWS_SPLIT=1;                             no "the split 1 on one cable" "K31_PROMPT_ROWS_SPLIT=1 needs the second cable"
two r3 K31_PROMPT_ROWS_SPLIT=kda;                           no "K31_PROMPT_ROWS_SPLIT=kda" "(the KDA layers alone) is not offered"
two r4 K31_PROMPT_ROWS_SPLIT=yes;                           no "K31_PROMPT_ROWS_SPLIT=yes" "0 (off), 1 (the sparse and the KDA layers) or dsa"
two r5 K31_PROMPT_PIECE=16384 CONTEXT=1M;                   no "16,384-row pieces with CONTEXT=1M" "not offered with CONTEXT=1M"
two r6 K31_PROMPT_PIECE=16384 K31_PROMOTE_FLIGHT=192;       no "16,384-row pieces with more promotions" "not offered with more promotions"
two r7 K31_PROMPT_PIECE=16384 K31_RES_PROMPT_NOW=0;         no "16,384-row pieces with N off" "needs K31_RES_PROMPT_NOW=1"
two r8 CONTEXT=1M K31_PROMOTE_FLIGHT=192;                   no "more promotions with CONTEXT=1M" "(more promotions) is not offered with CONTEXT=1M"
two r9 K31_PROMOTE_FLIGHT=lots;                             no "K31_PROMOTE_FLIGHT=lots" "a number of promotions in flight"
# PFT's defaults (late15.py pft)
two pt0; late "P15b: K31_PROMPT_TAIL=off by default" "TAIL=off"
two pt1 K31_PROMPT_TAIL=split; no "P15b: K31_PROMPT_TAIL=split" "the tail split (a prompt's last 33 to 64 tokens as answer steps) is not offered"
two pt2 CONTEXT=1M; late "P15b: K31_PROMPT_TAIL=off by default with CONTEXT=1M too" "TAIL=off"
two pt3 K31_PROMPT_TAIL=1; no "P15b: K31_PROMPT_TAIL=1" "K31_PROMPT_TAIL=1: off (the default)"
two pt4 K31_PROMPT_TAIL=off; late "P15b: K31_PROMPT_TAIL=off taken" "TAIL=off"
two pj0; late "PFT: K31_PROMPT_JOIN=4096 by default" "JOIN=4096"; has "--max-num-batched-tokens 12288 " || fail "PFT: no --max-num-batched-tokens 12288"
two pj1 K31_PROMPT_PIECE=16384; late "PFT: no join with 16,384-row pieces" "JOIN=unset"
two pj2 CONTEXT=1M; late "PFT: no join with CONTEXT=1M" "JOIN=unset"
two pj3 K31_PROMPT_JOIN=0; late "PFT: K31_PROMPT_JOIN=0 taken (off)" "JOIN=0"
two pj4 CONTEXT=1M K31_PROMPT_JOIN=4096; no "PFT: a join with CONTEXT=1M" "not offered with CONTEXT=1M"
# NB (window U15's arm NB): the prompt plan's budget per token by default at 262,144 tokens, 1.2's with CONTEXT=1M
nbis() {    # nbis NAME WANT: started, and the engine's budget as WANT (F flight, R rounds, S sub-ticks, L lag)
  [ "$RC" = 0 ] || { fail "$1: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  [ "$NBL" = "nb engine $2" ] && pass "$1" || fail "$1: $NBL (want nb engine $2)"
}
two nb0; nbis "NB by default at 262,144 tokens: 1,536 pending, 20 rounds, sub-ticks every 2 layers, the host 4 ahead" "F=1536 R=20 S=2 L=4"
two nb1 K31_RES_PROMPT_NB=0; nbis "K31_RES_PROMPT_NB=0: 1.2's budget" "F=768 R=10 S=4 L=2"
two nb2 K31_RES_PROMPT_FLIGHT=768 K31_RES_PROMPT_ROUNDS=10 K31_RES_PROMPT_SUB=4 K31_RES_PROMPT_LAG=2
nbis "the four values given: taken (the caller's win)" "F=768 R=10 S=4 L=2"
two nb3 CONTEXT=1M; nbis "CONTEXT=1M: 1.2's budget (NB not measured there)" "F=768 R=10 S=4 L=2"
two nb4 CONTEXT=1M K31_RES_PROMPT_NB=1; nbis "CONTEXT=1M with K31_RES_PROMPT_NB=1: NB, as asked" "F=1536 R=20 S=2 L=4"
two nb5 K31_RES_PROMPT_NB=yes; no "K31_RES_PROMPT_NB=yes" "1 (the default; 0 with CONTEXT=1M) or 0"
# the refusals point users at the public documents only
if grep -nE 'echo ".*(docs/(prefill|prompt-rows|long-context|residency-plan)\.md|unit U[0-9])' "$SRC/engine/profiles/duo.env"; then
  fail "a refusal in duo.env points at a document outside the public tree"
else
  pass "no refusal in duo.env points at a document outside the public tree"
fi
two r5d K31_PROMPT_PIECE=16384 CONTEXT=1M;                  no "16,384-row pieces with CONTEXT=1M: the settings' page named" "(docs/configuration.md)"
[ $FAIL = 0 ] && echo "K31SH 1.5: ALL PASS" || echo "K31SH 1.5: FAILED"
exit $FAIL
