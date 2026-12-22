#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: the ring as one word (1.6; engine/profiles/duo.env,
# docs/word-ring.md). Since 1.9 K31_LS_WORD is 2 and K31_LS_RECV_NOFENCE 1 by default (the receivers' fence follows word
# mode: 0 when K31_LS_WORD=0), except in quality mode or with K31_LATE, which keep both off (1.9.1: the late tier is validated without word mode; K31_LATE with K31_LS_WORD=1 or 2 is refused before anything starts); 0, 1 and 2 reach the engine, other
# values are refused before anything starts; both together.
#   engine/tests/test_k31sh_word.sh [WORKDIR]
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
  echo "word $k W=${K31_LS_WORD-unset} F=${K31_LS_RECV_NOFENCE-unset}" >> "$STUB_LOG"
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
  WRD=$(grep '^word engine ' "$STUB_LOG" | tail -1); ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); LATE=$(grep '^late engine ' "$STUB_LOG" | tail -1); NBL=$(grep '^nb engine ' "$STUB_LOG" | tail -1); BAND=$(grep '^env band ' "$STUB_LOG" | tail -1); }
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
word() {      # word NAME W F: started, the engine's K31_LS_WORD and K31_LS_RECV_NOFENCE as W and F (unset: not given)
  [ "$RC" = 0 ] && [ -n "$RUN" ] || { fail "$1: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  [ "$WRD" = "word engine W=$2 F=$3" ] && pass "$1" || fail "$1: $WRD (want W=$2 F=$3)"
}
run w0;                                     word "the default (1.9): word mode 2, no receiver fence" 2 1
two w0b;                                    word "the default with two cables: the same" 2 1
run wq K31_DUO_MODE=quality;                word "quality mode (1.9.1): word mode and the receivers' fence off with the late tier" 0 0
run lw K31_LATE=1 K31_LS_WORD=2;              no "K31_LATE=1 with K31_LS_WORD=2" "the late tier runs without word mode"
run wz K31_LS_WORD=0;                       word "K31_LS_WORD=0: taken (off), the receivers' fence with it" 0 0
run w1 K31_LS_WORD=1;                       word "K31_LS_WORD=1 reaches the engine" 1 1
run w2 K31_LS_WORD=2;                       word "K31_LS_WORD=2 reaches the engine" 2 1
two w2c CONTEXT=1M K31_LS_WORD=2;           word "K31_LS_WORD=2 with CONTEXT=1M and two cables" 2 1
run w3 K31_LS_WORD=3;                       no "K31_LS_WORD=3" "K31_LS_WORD=3: 0 (off), 1 or 2"
run wy K31_LS_WORD=yes;                     no "K31_LS_WORD=yes" "K31_LS_WORD=yes: 0 (off), 1 or 2"
run f0 K31_LS_RECV_NOFENCE=0;               word "K31_LS_RECV_NOFENCE=0: taken (the fence kept)" 2 0
run f1 K31_LS_RECV_NOFENCE=1;               word "K31_LS_RECV_NOFENCE=1 reaches the engine" 2 1
run f2 K31_LS_RECV_NOFENCE=2;               no "K31_LS_RECV_NOFENCE=2" "K31_LS_RECV_NOFENCE=2: 0 (off) or 1"
run wf K31_LS_WORD=2 K31_LS_RECV_NOFENCE=1; word "both" 2 1
[ $FAIL = 0 ] && echo "K31SH WORD: ALL PASS" || echo "K31SH WORD: FAILED"
exit $FAIL
