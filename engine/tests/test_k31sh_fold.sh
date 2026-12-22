#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: K31_PROMPT_FOLD (engine/profiles/duo.env, docs/prefill.md
# "Saving the state inside the last piece", docs/configuration.md). Since 1.9 1 by default (the engine gets
# -e K31_PROMPT_FOLD with 1); 0 with CONTEXT=1M and with 16,384-row pieces, where the start says so in one line, and a 1
# given there is taken; 0 taken (as up to 1.8); 1 refused with K31_PROMPT_TAIL=split (a window's _tail_split=1 aside:
# the profile refuses the tail split first); any other value refused, each refusal before anything starts. 1.7.1's
# K31_KDA_TAIL_ONCE stays 1 beside it (its own cases: tests/test_k31sh_tailonce.sh); the pieces' sizes as without the
# fold (vLLM's budget 12,288).
#   engine/tests/test_k31sh_fold.sh [WORKDIR]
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
  echo "env $k FOLD=${K31_PROMPT_FOLD-unset} ONCE=${K31_KDA_TAIL_ONCE-unset} TAIL=${K31_PROMPT_TAIL-unset}" >> "$STUB_LOG"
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

note() { case "$OUT" in *"the prompt fold (a prompt's last 1-64 tokens read with its last piece): off with $1"*) return 0;; esac; return 1; }
run f0
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=1 ONCE=1 TAIL=off" ] && has "-e K31_PROMPT_FOLD " && has "-e K31_KDA_TAIL_ONCE " \
  && has "--max-num-batched-tokens 12288 " && ! note ""; } \
  && pass "profile duo: K31_PROMPT_FOLD=1 by default since 1.9 (1.7.1's K31_KDA_TAIL_ONCE=1 beside it), handed to the engine, the pieces as before, no line" \
  || fail "f0 (rc $RC): $ENG"
run f00 K31_PROMPT_FOLD=0
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=0 ONCE=1 TAIL=off" ] && ! note ""; } \
  && pass "K31_PROMPT_FOLD=0: taken (as up to 1.8), no line" || fail "f00 (rc $RC): $ENG"
run f1m CONTEXT=1M
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=0 ONCE=1 TAIL=off" ] && note "CONTEXT=1M"; } \
  && pass "CONTEXT=1M: off by default, with one line ($(echo "$OUT" | grep -o "the prompt fold.*" | head -1 | cut -c1-80))" \
  || fail "f1m (rc $RC): $ENG"
run f1m1 CONTEXT=1M K31_PROMPT_FOLD=1
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=1 ONCE=1 TAIL=off" ] && ! note ""; } \
  && pass "CONTEXT=1M with K31_PROMPT_FOLD=1: taken" || fail "f1m1 (rc $RC): $ENG"
run f16k K31_PROMPT_PIECE=16384
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=0 ONCE=1 TAIL=off" ] && note "K31_PROMPT_PIECE=16384"; } \
  && pass "16,384-row pieces: off by default, with one line" || fail "f16k (rc $RC): $ENG"
run f1 K31_PROMPT_FOLD=1
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine FOLD=1 ONCE=1 TAIL=off" ] && has "--max-num-batched-tokens 12288 "; } \
  && pass "K31_PROMPT_FOLD=1: taken, the pieces' budget unchanged" || fail "f1 (rc $RC): $ENG"
run ft K31_PROMPT_FOLD=1 K31_PROMPT_TAIL=split
{ [ "$RC" != 0 ] && [ -z "$RUN" ]; } \
  && pass "K31_PROMPT_FOLD=1 with K31_PROMPT_TAIL=split: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-90))" \
  || fail "ft (rc $RC)"
for bad in "K31_PROMPT_FOLD=2" "K31_PROMPT_FOLD=on" "K31_PROMPT_FOLD=01"; do
  run bad $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-80))" \
    || fail "$bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH FOLD: ALL PASS" || { echo "K31SH FOLD: FAILED"; exit 1; }
