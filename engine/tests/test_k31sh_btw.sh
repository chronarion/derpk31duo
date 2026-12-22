#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: the between-forwards switches of 1.6 (engine/profiles/duo.env).
# K31_COMMIT_SPLIT (a layer number) and K31_DRAFT_CTX_FORK (head or end): 4 and end by default since 1.9 (quality mode: 0 and end since 2.0), in quality
# mode too since 1.9.1 (K31_DUO_MODE=quality, duo-quality.env); K31_DRAFT_KV8 (0 or 1): unset by default; their values reach the engine,
# other values are refused before anything starts. Since 2.0 the residency's decision tick too: K31_RES_SCORE_WAIT (early or late),
# K31_RES_TICK_BATCH and K31_FNV_NATIVE (0 or 1): late, 1, 1 with the late tier (quality mode, or K31_LATE on), late, 1, 1 by default;
# K31_RES_SCORE_AGE stays unset (the engine's 1) in both. And K31_HQ_EARLY_DSA (0 or 1): 1 in both modes since 2.1. Switches with
# one value a mode (quality / default): K31_RES_SPLIT 1 / 0 (2.1), K31_FRONT_EARLY 0 / 0, K31_BAND_ROWS_EARLY 0 / 0
# (0 or 1; the other value given: taken; other values refused). MegaMoE's two trims of 2.1 (K31_MM_LEAN, K31_MM_GATE_LATE): 1 and 1 in both
# modes, 0 with K31_MM_K2D=0; the pool's row weights (K31_LATE_ROWW) in quality mode's profile alone.
#   engine/tests/test_k31sh_btw.sh [WORKDIR]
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
  echo "word $k CS=${K31_COMMIT_SPLIT-unset} FORK=${K31_DRAFT_CTX_FORK-unset} KV8=${K31_DRAFT_KV8-unset}" >> "$STUB_LOG"
  echo "tick $k SW=${K31_RES_SCORE_WAIT-unset} TB=${K31_RES_TICK_BATCH-unset} FN=${K31_FNV_NATIVE-unset} AGE=${K31_RES_SCORE_AGE-unset}" >> "$STUB_LOG"
  echo "hqd $k EDSA=${K31_HQ_EARLY_DSA-unset} EARLY=${K31_HQ_EARLY-unset} CHAIN=${K31_DSA_CHAIN-unset}" >> "$STUB_LOG"
  echo "rsp $k SPLIT=${K31_RES_SPLIT-unset} FE=${K31_FRONT_EARLY-unset} BRE=${K31_BAND_ROWS_EARLY-unset}" >> "$STUB_LOG"
  echo "mmt $k LEAN=${K31_MM_LEAN-unset} LATE=${K31_MM_GATE_LATE-unset} ROWW=${K31_LATE_ROWW-unset}" >> "$STUB_LOG"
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
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up ${PROF:-duo} 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"
  RSP=$(grep '^rsp engine ' "$STUB_LOG" | tail -1); MMT=$(grep '^mmt engine ' "$STUB_LOG" | tail -1); HQD=$(grep '^hqd engine ' "$STUB_LOG" | tail -1); TCK=$(grep '^tick engine ' "$STUB_LOG" | tail -1); WRD=$(grep '^word engine ' "$STUB_LOG" | tail -1); ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); LATE=$(grep '^late engine ' "$STUB_LOG" | tail -1); NBL=$(grep '^nb engine ' "$STUB_LOG" | tail -1); BAND=$(grep '^env band ' "$STUB_LOG" | tail -1); }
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
run cq K31_DUO_MODE=quality;     word "quality mode (2.0): K31_COMMIT_SPLIT=0 (window CFG1a), the default's fork" 0 end
run cq4 K31_DUO_MODE=quality K31_COMMIT_SPLIT=4; word "quality mode with K31_COMMIT_SPLIT=4 given: taken" 4 end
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
tick() {      # tick NAME SW TB FN [AGE]: started, the engine's K31_RES_SCORE_WAIT, K31_RES_TICK_BATCH, K31_FNV_NATIVE, K31_RES_SCORE_AGE
  [ "$RC" = 0 ] && [ -n "$RUN" ] || { fail "$1: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  local want="tick engine SW=$2 TB=$3 FN=$4 AGE=${5:-unset}"
  [ "$TCK" = "$want" ] && pass "$1" || fail "$1: $TCK (want $want)"
}
run t0;                          tick "the default (2.0): the decision tick's default column (late, 1, 1), the score age unset" late 1 1
two t0b;                         tick "the default with two cables: the same" late 1 1
run tq K31_DUO_MODE=quality;     tick "quality mode (2.0): the late wait, one launch a tick, the native hash (window RESTK2)" late 1 1
two tqb K31_DUO_MODE=quality;    tick "quality mode with two cables: the same" late 1 1
run tl K31_LATE=1;               tick "the late tier in the default profile (K31_LATE=1): quality mode's tick" late 1 1
run tq0 K31_DUO_MODE=quality K31_RES_TICK_BATCH=0; tick "quality mode with K31_RES_TICK_BATCH=0 given: taken, the others kept" late 0 1
run tqe K31_DUO_MODE=quality K31_RES_SCORE_WAIT=early K31_FNV_NATIVE=0; tick "quality mode with 1.9.1's tick given: taken" early 1 0
run tqa K31_DUO_MODE=quality K31_RES_SCORE_AGE=2; tick "quality mode with K31_RES_SCORE_AGE=2 given: it reaches the engine" late 1 1 2
run td K31_RES_SCORE_WAIT=late K31_RES_TICK_BATCH=1 K31_FNV_NATIVE=1; tick "the default with the three given: taken" late 1 1
run td0 K31_RES_SCORE_WAIT=early K31_RES_TICK_BATCH=0 K31_FNV_NATIVE=0; tick "the default with 1.9.1's tick given: taken" early 0 0
run tx K31_RES_TICK_BATCH=2;     no "K31_RES_TICK_BATCH=2" "K31_RES_TICK_BATCH=2: 0 (1.9.1's) or 1"
run tw K31_DUO_MODE=quality K31_RES_SCORE_WAIT=soon; no "K31_RES_SCORE_WAIT=soon" "K31_RES_SCORE_WAIT=soon: early (1.9.1's) or late"
run tf K31_FNV_NATIVE=yes;       no "K31_FNV_NATIVE=yes" "K31_FNV_NATIVE=yes: 0 (1.9.1's) or 1"
hqd() {       # hqd NAME EDSA: started, the engine's K31_HQ_EARLY_DSA with the routing front's early start and the DSA chain on
  [ "$RC" = 0 ] && [ -n "$RUN" ] || { fail "$1: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  local want="hqd engine EDSA=$2 EARLY=1 CHAIN=1"
  [ "$HQD" = "$want" ] && pass "$1" || fail "$1: $HQD (want $want)"
}
run h0;                          hqd "the default (2.1): K31_HQ_EARLY_DSA=1" 1
run hq K31_DUO_MODE=quality;     hqd "quality mode: the same" 1
two hqb K31_DUO_MODE=quality;    hqd "quality mode with two cables: the same" 1
run h1 K31_HQ_EARLY_DSA=1;       hqd "K31_HQ_EARLY_DSA=1 given: taken (the full-attention layers mark their routing front)" 1
run hq1 K31_DUO_MODE=quality K31_HQ_EARLY_DSA=1; hqd "quality mode with K31_HQ_EARLY_DSA=1 given: taken" 1
run hz K31_HQ_EARLY_DSA=0;       hqd "K31_HQ_EARLY_DSA=0 given: taken (as 1.9.1)" 0
run hx K31_HQ_EARLY_DSA=2;       no "K31_HQ_EARLY_DSA=2" "K31_HQ_EARLY_DSA=2: 0 (as up to 2.0) or 1"
rsp() {       # rsp NAME SPLIT FE BRE: started, the engine's K31_RES_SPLIT, K31_FRONT_EARLY, K31_BAND_ROWS_EARLY
  [ "$RC" = 0 ] && [ -n "$RUN" ] || { fail "$1: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  local want="rsp engine SPLIT=$2 FE=$3 BRE=$4"
  [ "$RSP" = "$want" ] && pass "$1" || fail "$1: $RSP (want $want)"
}
run r0;                          rsp "the default (2.0): K31_RES_SPLIT 0, K31_FRONT_EARLY 0, K31_BAND_ROWS_EARLY 0" 0 0 0
two r0b;                         rsp "the default with two cables: the same" 0 0 0
run rq K31_DUO_MODE=quality;     rsp "quality mode (2.1): K31_RES_SPLIT 1, K31_FRONT_EARLY 0, K31_BAND_ROWS_EARLY 0" 1 0 0
run rl K31_LATE=1;               rsp "the late tier in the default profile: quality mode's column" 1 0 0
run rq0 K31_DUO_MODE=quality K31_RES_SPLIT=0; rsp "quality mode with K31_RES_SPLIT=0 given (as up to 2.0): taken" 0 0 0
run r1 K31_RES_SPLIT=1;          rsp "K31_RES_SPLIT=1 given: taken" 1 0 0
run rq1 K31_DUO_MODE=quality K31_RES_SPLIT=1; rsp "quality mode with K31_RES_SPLIT=1 given: taken" 1 0 0
run rf K31_FRONT_EARLY=1 K31_BAND_ROWS_EARLY=1; rsp "K31_FRONT_EARLY=1 and K31_BAND_ROWS_EARLY=1 given: taken" 0 1 1
run rx K31_RES_SPLIT=2;          no "K31_RES_SPLIT=2" "K31_RES_SPLIT=2: 0 (the decision at its own tick) or 1"
run fx2 K31_FRONT_EARLY=yes;     no "K31_FRONT_EARLY=yes" "K31_FRONT_EARLY=yes: 0 (off) or 1"
run bx K31_BAND_ROWS_EARLY=2;    no "K31_BAND_ROWS_EARLY=2" "K31_BAND_ROWS_EARLY=2: 0 (off) or 1"
mmt() {       # mmt NAME LEAN LATE ROWW BUILD: started, the engine's MegaMoE trims and row weights, the headers that its MegaMoE compiles from
  [ "$RC" = 0 ] && [ -n "$RUN" ] || { fail "$1: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  local want="mmt engine LEAN=$2 LATE=$3 ROWW=$4"
  [ "$MMT" = "$want" ] || { fail "$1: $MMT (want $want)"; return; }
  has "$5/impls/sm100_fp8_fp4_mega_moe_situ.cuh:" && pass "$1" || fail "$1: not the headers of $5"
}
WT=1,0.665,0.432,0.266,0.18 KD=$W/state/megamoe_k2d_g1_l KO=$W/repo/engine/overlay/megamoe_k31_k2d/include/deep_gemm
run m0;                          mmt "the default (2.1): MegaMoE's lean start and late gate on, no row weights" 1 1 unset $KD
PROF=duo-quality run mq;         mmt "quality mode's profile: the same trims, the pool's row weights" 1 1 $WT $KD
PROF=duo-quality run mq0 K31_LATE_ROWW= K31_MM_LEAN=0 K31_MM_GATE_LATE=0; mmt "quality mode as up to 2.0 (the three given): taken" 0 0 "" $KO
run m2 K31_MM_K2D=0;             mmt "K31_MM_K2D=0 given: both trims off with it" 0 0 unset $W/repo/engine/overlay/megamoe_k31_k2/include/deep_gemm
[ $FAIL = 0 ] && echo "K31SH BTW: ALL PASS" || echo "K31SH BTW: FAILED"
exit $FAIL
