#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: the between-forwards switches of 1.6 (engine/profiles/duo.env).
# K31_COMMIT_SPLIT (a layer number) and K31_DRAFT_CTX_FORK (head or end): 4 and end by default since 1.9, unset in quality
# mode (K31_DUO_MODE=quality, duo-quality.env); K31_DRAFT_KV8 (0 or 1): unset by default; their values reach the engine,
# other values are refused before anything starts.
#   engine/tests/test_k31sh_btw.sh [WORKDIR]
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$W/repo/engine/"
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
  echo "word $k CS=${K31_COMMIT_SPLIT-unset} FORK=${K31_DRAFT_CTX_FORK-unset} KV8=${K31_DRAFT_KV8-unset}" >> "$STUB_LOG"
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
word() {      # word NAME CS [FORK KV8]: started, the engine's K31_COMMIT_SPLIT, K31_DRAFT_CTX_FORK, K31_DRAFT_KV8 (unset: not given)
  [ "$RC" = 0 ] && [ -n "$RUN" ] || { fail "$1: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  local want="word engine CS=$2 FORK=${3:-unset} KV8=${4:-unset}"
  [ "$WRD" = "$want" ] && pass "$1" || fail "$1: $WRD (want $want)"
}
run c0;                          word "the default (1.9): K31_COMMIT_SPLIT=4, K31_DRAFT_CTX_FORK=end" 4 end
two c0b;                         word "the default with two cables: the same" 4 end
run cq K31_DUO_MODE=quality;     word "quality mode: neither given (as the late tier was measured)" unset unset
run cz K31_COMMIT_SPLIT=0;       word "K31_COMMIT_SPLIT=0: taken (off)" 0 end
run c4 K31_COMMIT_SPLIT=4;       word "K31_COMMIT_SPLIT=4 reaches the engine" 4 end
two c4c CONTEXT=1M K31_COMMIT_SPLIT=4; word "K31_COMMIT_SPLIT=4 with CONTEXT=1M and two cables" 4 end
run cx K31_COMMIT_SPLIT=four;    no "K31_COMMIT_SPLIT=four" "K31_COMMIT_SPLIT=four: 0 (off) or the first KDA layer"
run cm K31_COMMIT_SPLIT=-1;      no "K31_COMMIT_SPLIT=-1" "K31_COMMIT_SPLIT=-1: 0 (off) or the first KDA layer"
run fe K31_DRAFT_CTX_FORK=end;   word "K31_DRAFT_CTX_FORK=end reaches the engine" 4 end
run fh K31_DRAFT_CTX_FORK=head;  word "K31_DRAFT_CTX_FORK=head: taken" 4 head
run fx K31_DRAFT_CTX_FORK=early; no "K31_DRAFT_CTX_FORK=early" "K31_DRAFT_CTX_FORK=early: head (quality mode's) or end"
run k1 K31_DRAFT_KV8=1;          word "K31_DRAFT_KV8=1 reaches the engine" 4 end 1
run k2 K31_DRAFT_KV8=2;          no "K31_DRAFT_KV8=2" "K31_DRAFT_KV8=2: 0 (off, the default) or 1"
two all K31_COMMIT_SPLIT=4 K31_DRAFT_CTX_FORK=end K31_DRAFT_KV8=1; word "the three together, two cables" 4 end 1
[ $FAIL = 0 ] && echo "K31SH BTW: ALL PASS" || echo "K31SH BTW: FAILED"
exit $FAIL
