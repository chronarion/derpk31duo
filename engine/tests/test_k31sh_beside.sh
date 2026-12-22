#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: the prompt landings beside the next layer's attention
# (K31_RES_PROMPT_BESIDE) and the cap a sub-tick (K31_RES_PROMPT_SUB_LAND), 1.8's defaults in engine/profiles/duo.env
# (window LB). Not given: the engine gets 1 and 40, with a line each; with CONTEXT=1M, 16,384-row pieces or
# K31_RES_PROMPT_NB=0 neither (not measured there), with one plain line; values given are passed as given (0 turns either
# off; the cap follows the landings when it is not given). Refused before anything starts: other values than 0 / 1 or a
# whole number; either given without the prompt's sub-ticks (a profile without them, or K31_RES_PROMPT_SUB=0); the
# landings given without the residency's stream (K31_RES_STREAM=0) or with K31_MERGE_CPU=1. Where the profile's defaults
# cannot run (a caller's K31_RES_PROMPT_SUB=0, K31_RES_STREAM=0 or K31_MERGE_CPU=1) both are off, with a line, and up
# goes on. The trio profile (three stations) refuses either before anything starts. Nothing starts: the stubs log their
# arguments and the values the engine would get.
#   engine/tests/test_k31sh_beside.sh [WORKDIR]
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
printf 'export K31_MODE=staged\n' > "$W/repo/engine/profiles/nosub.env"        # (a profile without the prompt's sub-ticks)
{ echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "DRAFT=$W/draft"
  echo "MEANS_DIR=$W/means"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"; echo "KV_HOST_GB=0"
  echo "KDA_RECOVER=0"; } > "$W/repo/config.env"
cat > "$W/bin/docker" <<'EOF'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
if [ "$1" = run ]; then
  case "$*" in *band.sidecar*) k=band;; *) k=engine;; esac
  echo "env $k BESIDE=${K31_RES_PROMPT_BESIDE-unset} CAP=${K31_RES_PROMPT_SUB_LAND-unset}" >> "$STUB_LOG"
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
run() { local case=$1 prof=$2 dev2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  dev2="K31_LS_DEV2=mlx5_0 K31_LS_GID2=5"
  [ "$prof" = trio ] && dev2="K31_LS_RANKS=3"                                   # (three stations: no second cable)
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" $dev2 "$@" \
    bash "$W/repo/engine/k31.sh" up "$prof" 2>&1); RC=$?
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); echo "$OUT" > "$W/$case.out"; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
started() {   # started NAME WANT_ENV LINE...: up started the engine with these values and said every LINE
  local n=$1 want=$2; shift 2
  [ "$RC" = 0 ] || { fail "$n: rc $RC ($(echo "$OUT" | tail -1 | cut -c1-140))"; return; }
  [ "$ENG" = "env engine $want" ] || { fail "$n: $ENG (want env engine $want)"; return; }
  for l in "$@"; do said "$l" || { fail "$n: no '$l'"; return; }; done
  pass "$n"
}
silent() {    # silent NAME TEXT...: up said none of TEXT
  local n=$1 t; shift
  for t in "$@"; do said "$t" && { fail "$n: said '$t'"; return; }; done
  pass "$n"
}
refused() {   # refused NAME LINE: nothing started, LINE said
  local n=$1 l=$2
  [ "$RC" != 0 ] && [ -z "$ENG" ] && said "$l" && pass "$n" || fail "$n: rc $RC, engine '${ENG}', $(echo "$OUT" | tail -1 | cut -c1-160)"
}
BESIDE_LINE="prompt landings beside the next layer's attention (K31_RES_PROMPT_BESIDE=1)"
CAP_LINE="at most 40 promotions land at a prompt sub-tick (K31_RES_PROMPT_SUB_LAND)"
run d duo
started "the duo, neither given: 1.8's defaults, the landings beside and the cap 40, a line each" "BESIDE=1 CAP=40" \
  "$BESIDE_LINE" "$CAP_LINE"
silent "  ... and no 'off' line" "not measured there" "off (the profile's default"
for c in "CONTEXT=1M:CONTEXT=1M" "K31_PROMPT_PIECE=16384:K31_PROMPT_PIECE=16384" "K31_RES_PROMPT_NB=0:K31_RES_PROMPT_NB=0"; do
  run off duo ${c%%:*}
  started "the duo with ${c%%:*}: neither (not measured there), one plain line" "BESIDE=unset CAP=unset" \
    "prompt landings beside the attention, at most 40 a point: off with ${c##*:} (not measured there)"
  silent "  ... ${c%%:*}: no landings line" "$BESIDE_LINE" "promotions land at a prompt sub-tick"
done
run m1 duo CONTEXT=1M K31_RES_PROMPT_BESIDE=1
started "CONTEXT=1M with K31_RES_PROMPT_BESIDE=1 given: taken, the cap follows it" "BESIDE=1 CAP=40" "$BESIDE_LINE" "$CAP_LINE"
run b0 duo K31_RES_PROMPT_BESIDE=0
started "K31_RES_PROMPT_BESIDE=0: 1.7.1's landings, no cap" "BESIDE=0 CAP=unset"
silent "  ... and no landings line" "$BESIDE_LINE" "promotions land at a prompt sub-tick"
run c0 duo K31_RES_PROMPT_SUB_LAND=0
started "K31_RES_PROMPT_SUB_LAND=0: the landings beside without the cap" "BESIDE=1 CAP=0" "$BESIDE_LINE"
silent "  ... and no cap line" "promotions land at a prompt sub-tick"
run c24 duo K31_RES_PROMPT_SUB_LAND=24
started "K31_RES_PROMPT_SUB_LAND=24: passed as given" "BESIDE=1 CAP=24" "$BESIDE_LINE" \
  "at most 24 promotions land at a prompt sub-tick (K31_RES_PROMPT_SUB_LAND)"
run b0c duo K31_RES_PROMPT_BESIDE=0 K31_RES_PROMPT_SUB_LAND=40
started "K31_RES_PROMPT_BESIDE=0 with the cap 40 given: passed as given" "BESIDE=0 CAP=40" "$CAP_LINE"
for c in "K31_RES_PROMPT_SUB=0" "K31_RES_STREAM=0" "K31_MERGE_CPU=1"; do
  run sa duo $c
  started "the duo with $c: the profile's defaults off (they cannot run), one line, up goes on" "BESIDE=0 CAP=0" \
    "prompt landings beside the attention and their cap: off (the profile's default"
done
run b2 duo K31_RES_PROMPT_BESIDE=2
refused "K31_RES_PROMPT_BESIDE=2: refused" "K31_RES_PROMPT_BESIDE=2: 1 (on, the duo profile's default) or 0 (off: 1.7.1's landings)"
run cx duo K31_RES_PROMPT_SUB_LAND=x4
refused "K31_RES_PROMPT_SUB_LAND=x4: refused" "K31_RES_PROMPT_SUB_LAND=x4: a whole number of promotions a sub-tick"
run ns nosub K31_RES_PROMPT_BESIDE=1
refused "a profile without the prompt's sub-ticks, K31_RES_PROMPT_BESIDE=1: refused" "K31_RES_PROMPT_BESIDE=1 needs the prompt's sub-ticks"
run ns0 duo K31_RES_PROMPT_SUB=0 K31_RES_PROMPT_BESIDE=1
refused "the duo with K31_RES_PROMPT_SUB=0, K31_RES_PROMPT_BESIDE=1 given: refused" "K31_RES_PROMPT_BESIDE=1 needs the prompt's sub-ticks"
run nsc nosub K31_RES_PROMPT_SUB_LAND=40
refused "a profile without the prompt's sub-ticks, the cap 40 given: refused" "K31_RES_PROMPT_SUB_LAND=40 needs the prompt's sub-ticks"
run rs duo K31_RES_STREAM=0 K31_RES_PROMPT_BESIDE=1
refused "the duo with K31_RES_STREAM=0, K31_RES_PROMPT_BESIDE=1 given: refused" "K31_RES_PROMPT_BESIDE=1 needs K31_RES_STREAM=1 or 2"
run mc duo K31_MERGE_CPU=1 K31_RES_PROMPT_BESIDE=1
refused "the duo with K31_MERGE_CPU=1, K31_RES_PROMPT_BESIDE=1 given: refused" "K31_RES_PROMPT_BESIDE=1 is not offered with K31_MERGE_CPU=1"
for c in "K31_RES_PROMPT_BESIDE=1" "K31_RES_PROMPT_SUB_LAND=40"; do
  run tr trio $c
  refused "the trio profile (three stations), $c: refused" "for two stations only (measured there)"
done
[ $FAIL = 0 ] && echo "K31SH BESIDE: ALL PASS" || echo "K31SH BESIDE: FAIL"
exit $FAIL
