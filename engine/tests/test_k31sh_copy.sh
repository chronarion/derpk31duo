#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: 1.8's copy drafts in engine/profiles/duo.env (docs/copy-drafts.md,
# docs/configuration.md). On by default: DRAFTS=7, the table 7,3,4,3,2,2,2,2, K31_COPY=1, K31_DRAFTS_PLAIN=4 and
# K31_DRAFTS_SEG=1 handed to the engine. K31_COPY=0: 1.7.1's drafts (4, the table 4,3,4,3,2,2,2,2, none of the switches);
# a DRAFTS given other than 7 (or empty): as asked, no copies; CONTEXT=1M: off with a plain line, K31_COPY=1 takes them;
# K31_COPY_MANY=1 handed on; K31_COPY=2 and K31_COPY=1 with DRAFTS=4 refused before anything starts. The trio profile
# (three stations) refuses DRAFTS=7, K31_COPY=1, K31_DRAFTS_SEG=1 and a table above 4 before anything starts.
# Nothing starts: the stubs log their arguments and the values the engine would get.
#   engine/tests/test_k31sh_copy.sh [WORKDIR]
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
  echo "env $k COPY=${K31_COPY-unset} PLAIN=${K31_DRAFTS_PLAIN-unset} SEG=${K31_DRAFTS_SEG-unset} MANY=${K31_COPY_MANY-unset} BY=${K31_DRAFTS_BY-unset}" >> "$STUB_LOG"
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
run() { local case=$1 prof=$2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up $prof 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
ON="env engine COPY=1 PLAIN=4 SEG=1 MANY=unset BY=7,3,4,3,2,2,2,2"

run c1 duo
{ [ "$RC" = 0 ] && has '"num_speculative_tokens":7,' && has '"num_speculative_tokens_per_batch_size":[[1,1,7],[2,2,3],[3,3,4],[4,4,3],[5,5,2]' \
  && [ "$ENG" = "$ON" ] && has "-e K31_COPY " && has "-e K31_DRAFTS_SEG "; } \
  && pass "profile duo: copy drafts by default (DRAFTS=7, the table 7,3,4,3,2,2,2,2, K31_COPY=1, K31_DRAFTS_PLAIN=4, K31_DRAFTS_SEG=1)" \
  || fail "c1 (rc $RC): $ENG"
run c0 duo K31_COPY=0
{ [ "$RC" = 0 ] && has '"num_speculative_tokens":4,' && has '"num_speculative_tokens_per_batch_size":[[1,1,4],[2,2,3]' \
  && [ "$ENG" = "env engine COPY=0 PLAIN=unset SEG=unset MANY=unset BY=4,3,4,3,2,2,2,2" ]; } \
  && pass "K31_COPY=0: 1.7.1's drafts (4, the table 4,3,4,3,2,2,2,2, no segment rows)" || fail "c0 (rc $RC): $ENG"
run d4 duo DRAFTS=4
{ [ "$RC" = 0 ] && has '"num_speculative_tokens":4,' && [ "$ENG" = "env engine COPY=unset PLAIN=unset SEG=unset MANY=unset BY=4,3,4,3,2,2,2,2" ]; } \
  && pass "DRAFTS=4 given: as asked, without copies" || fail "d4 (rc $RC): $ENG"
run d0 duo DRAFTS=
{ [ "$RC" = 0 ] && ! has '--speculative-config' && case "$ENG" in "env engine COPY=unset PLAIN=unset SEG=unset"*) true;; *) false;; esac; } \
  && pass "DRAFTS= (empty: no drafter): no copies" || fail "d0 (rc $RC): $ENG"
run m1 duo CONTEXT=1M
{ [ "$RC" = 0 ] && has '"num_speculative_tokens":4,' && case "$ENG" in "env engine COPY=unset"*) true;; *) false;; esac \
  && said "copy drafts: off with CONTEXT=1M (not measured there; K31_COPY=1 takes them)"; } \
  && pass "CONTEXT=1M: off with a plain line (not measured there)" || fail "m1 (rc $RC): $ENG"
run m2 duo CONTEXT=1M K31_COPY=1
{ [ "$RC" = 0 ] && has '"num_speculative_tokens":7,' && [ "$ENG" = "$ON" ]; } \
  && pass "CONTEXT=1M K31_COPY=1: taken" || fail "m2 (rc $RC): $ENG"
run many duo K31_COPY_MANY=1
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine COPY=1 PLAIN=4 SEG=1 MANY=1 BY=7,3,4,3,2,2,2,2" ]; } \
  && pass "K31_COPY_MANY=1: handed to the engine (copies with two or more conversations, opt-in)" || fail "many (rc $RC): $ENG"
for bad in "K31_COPY=2" "K31_COPY=yes" "DRAFTS=4 K31_COPY=1" "DRAFTS= K31_COPY=1"; do
  run bad duo $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "profile duo, $bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-80))" \
    || fail "$bad (rc $RC)"
done
for bad in "DRAFTS=7" "K31_COPY=1" "K31_DRAFTS_SEG=1" "K31_DRAFTS_PLAIN=4" "K31_DRAFTS_BY=7,3,4,3,2,2,2,2"; do
  run bad trio $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ] && said "two stations only"; } \
    && pass "profile trio, $bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-80))" || fail "trio $bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH COPY: ALL PASS" || { echo "K31SH COPY: FAILED"; exit 1; }
