#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: K31_KDA_TAIL_ONCE (engine/profiles/duo.env, since 1.7.1;
# docs/configuration.md, docs/kda-heads.md). 1 by default (the engine gets -e K31_KDA_TAIL_ONCE with 1), 0 taken (as up
# to 1.7), any other value refused before anything starts; the pieces' sizes as without it (vLLM's budget 12,288).
# Nothing starts: the stubs log their arguments and the value the engine would get.
#   engine/tests/test_k31sh_tailonce.sh [WORKDIR]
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
  echo "env $k ONCE=${K31_KDA_TAIL_ONCE-unset}" >> "$STUB_LOG"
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
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

run o1
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine ONCE=1" ] && has "-e K31_KDA_TAIL_ONCE " && has "--max-num-batched-tokens 12288 "; } \
  && pass "profile duo: K31_KDA_TAIL_ONCE=1 by default, handed to the engine, the pieces as before" \
  || fail "o1 (rc $RC): $ENG"
run o1x K31_KDA_TAIL_ONCE=1
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine ONCE=1" ]; } && pass "K31_KDA_TAIL_ONCE=1: taken" || fail "o1x (rc $RC): $ENG"
run o0 K31_KDA_TAIL_ONCE=0
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine ONCE=0" ] && has "--max-num-batched-tokens 12288 "; } \
  && pass "K31_KDA_TAIL_ONCE=0: taken (as up to 1.7)" || fail "o0 (rc $RC): $ENG"
for bad in "K31_KDA_TAIL_ONCE=2" "K31_KDA_TAIL_ONCE=yes" "K31_KDA_TAIL_ONCE=01" "K31_KDA_TAIL_ONCE=on"; do
  run bad $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-80))" \
    || fail "$bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH TAIL ONCE: ALL PASS" || { echo "K31SH TAIL ONCE: FAILED"; exit 1; }
