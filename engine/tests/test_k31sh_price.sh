#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: prompt promotions by price (K31_RES_PROMPT_PRICE, 1.6) with the
# duo's profile (engine/profiles/duo.env). Not given: on at 262,144 tokens with 8,192-token pieces (the engine gets
# /engine/profiles/price-prompt-2bit.json, with K31_RES_PROMPT_NB=0 too), off with CONTEXT=1M or 16,384-token pieces with
# one plain line at the start of up (not for `k31.sh port`); a table given there is used; empty or 0 given: passed as
# given (residency takes both as off: test_plan_price_cpu). Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_price.sh [WORKDIR]
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
{ echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "DRAFT=$W/draft"
  echo "MEANS_DIR=$W/means"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"; echo "KV_HOST_GB=0"
  echo "KDA_RECOVER=0"; } > "$W/repo/config.env"
cat > "$W/bin/docker" <<'EOF'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
if [ "$1" = run ]; then
  case "$*" in *band.sidecar*) k=band;; *) k=engine;; esac
  echo "env $k PRICE=${K31_RES_PROMPT_PRICE-unset} NB=${K31_RES_PROMPT_FLIGHT:-}" >> "$STUB_LOG"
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
run() { local case=$1 cmd=$2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" $cmd duo 2>&1); RC=$?
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); echo "$OUT" > "$W/$case.out"; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
ok() {      # ok NAME WANT_ENV [LINE]: started, the engine's values as WANT_ENV; LINE said (or no price line at all)
  local n=$1 want=$2 line=${3:-}
  [ "$RC" = 0 ] || { fail "$n: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  [ "$ENG" = "env engine $want" ] || { fail "$n: $ENG (want env engine $want)"; return; }
  if [ -n "$line" ]; then said "$line" || { fail "$n: no '$line'"; return; }
  else ! said "prompt promotions by price" || { fail "$n: a price line: $(echo "$OUT" | grep 'by price')"; return; }
  fi
  pass "$n"
}
T=/engine/profiles/price-prompt-2bit.json
[ -f "$SRC/engine/profiles/price-prompt-2bit.json" ] && pass "the default table is in the profiles" || fail "no $T in the profiles"
run d up;                          ok "262,144 tokens, 8,192-token pieces: on by default" "PRICE=$T NB=1536"
run nb0 up K31_RES_PROMPT_NB=0;    ok "K31_RES_PROMPT_NB=0 (1.2's budget, the one the price was measured with): on" "PRICE=$T NB=768"
run c1m up CONTEXT=1M;             ok "CONTEXT=1M: off, one line" "PRICE=unset NB=768" "prompt promotions by price: off with CONTEXT=1M (not measured there)"
run p16 up K31_PROMPT_PIECE=16384; ok "16,384-token pieces: off, one line" "PRICE=unset NB=1536" "prompt promotions by price: off with K31_PROMPT_PIECE=16384 (not measured there)"
run c1mt up CONTEXT=1M K31_RES_PROMPT_PRICE=$T; ok "CONTEXT=1M with the table given: used, no line" "PRICE=$T NB=768"
run empty up K31_RES_PROMPT_PRICE=; ok "empty given: passed empty (off)" "PRICE= NB=1536"
run zero up K31_RES_PROMPT_PRICE=0; ok "0 given: passed as 0 (off in residency)" "PRICE=0 NB=1536"
run port port CONTEXT=1M
{ [ "$RC" = 0 ] && ! said "by price"; } && pass "k31.sh port with CONTEXT=1M: no price line (up only)" || fail "port (rc $RC): $OUT"
[ $FAIL = 0 ] && echo "K31SH PRICE: ALL PASS" || { echo "K31SH PRICE: FAIL"; exit 1; }
