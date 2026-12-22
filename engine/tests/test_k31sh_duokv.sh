#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: KV_HOST_GB with the duo's profile (engine/profiles/duo.env). No
# KV store in CPU memory with two stations yet, so the engine starts with it off when KV_HOST_GB is unset, 0 or empty,
# and any other value from the environment (k31.sh applies its caller's settings again after the profile) is refused
# before anything starts: nothing reaches docker, curl or nvidia-smi. A config file's value stays ignored (the profile's
# 0 overrides it), also when the environment's value differs from it either way.
#   engine/tests/test_k31sh_duokv.sh [WORKDIR]
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
cfg() {     # cfg [LINE]: config.env, with LINE added
  { echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "DRAFT=$W/draft"
    echo "MEANS_DIR=$W/means"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"; echo "KDA_RECOVER=0"
    [ -n "${1:-}" ] && echo "$1"; } > "$W/repo/config.env"
}
for t in docker curl nvidia-smi; do      # every stub logs that it ran
  printf '#!/bin/bash\necho "%s $*" >> "$STUB_LOG"\n' "$t" > "$W/bin/$t"
done
cat >> "$W/bin/docker" <<'EOF'
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; esac
exit 0
EOF
printf 'case "$*" in *http_code*) printf 200 ;; *) echo "{}" ;; esac\n' >> "$W/bin/curl"
cat >> "$W/bin/nvidia-smi" <<'EOF'
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
EOF
chmod +x "$W/bin/"*
printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $((494 << 20)) $((100 << 20)) > "$W/meminfo"
FAIL=0
run() { local case=$1; shift; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up duo 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
ok() {      # ok NAME SHOWN: started, the store off (k31.sh's line names SHOWN), no offloading in the engine's command
  local n=$1 shown=$2
  [ "$RC" = 0 ] && [ -n "$RUN" ] || { fail "$n: not started (rc $RC: $(echo "$OUT" | tail -1 | cut -c1-120))"; return; }
  [[ "$OUT" == *"KV store in host memory: off (KV_HOST_GB=$shown)"* ]] || { fail "$n: no 'off (KV_HOST_GB=$shown)' line"; return; }
  [[ "$RUN" != *"--kv-offloading-size"* ]] || { fail "$n: the engine's command offloads the KV cache"; return; }
  pass "$n"
}
no() {      # no NAME VALUE: refused before anything starts (the stubs never ran), naming VALUE
  local n=$1 v=$2
  { [ "$RC" != 0 ] && [ ! -s "$STUB_LOG" ] \
    && [[ "$OUT" == *"KV_HOST_GB=$v: a KV store in CPU memory is not available with two stations yet"*"leave it unset"* ]]; } \
    && pass "$n: refused before anything starts" \
    || fail "$n (rc $RC, $(wc -l < "$STUB_LOG") stub calls): $(echo "$OUT" | tail -1 | cut -c1-160)"
}

cfg;                    run unset;               ok "unset: started, the store off" 0
cfg;                    run zero KV_HOST_GB=0;   ok "KV_HOST_GB=0: started, the store off" 0
cfg;                    run empty KV_HOST_GB=;   ok "KV_HOST_GB empty: started, the store off" "<empty>"
cfg;                    run n44 KV_HOST_GB=44;   no "KV_HOST_GB=44 from the environment" 44
cfg;                    run auto KV_HOST_GB=auto; no "KV_HOST_GB=auto from the environment" auto
cfg;                    run bad KV_HOST_GB=x1;   no "KV_HOST_GB=x1 from the environment" x1
cfg;                    run n00 KV_HOST_GB=00;   no "KV_HOST_GB=00 (not 0) from the environment" 00
cfg "KV_HOST_GB=44";    run cfg44;               ok "KV_HOST_GB=44 in config.env only: ignored, the store off" 0
cfg "KV_HOST_GB=0";     run cfg0env44 KV_HOST_GB=44; no "config.env's 0 under the environment's 44 (the environment's wins in k31.sh)" 44
cfg "KV_HOST_GB=44";    run cfg44env0 KV_HOST_GB=0;  ok "config.env's 44 under the environment's 0: started, the store off" 0
cfg "KV_HOST_GB=auto";  run cfgauto;             ok "KV_HOST_GB=auto in config.env only: ignored, the store off" 0
# other profiles keep the store as k31.sh has it (the refusal is the duo profile's)
cfg; export STUB_LOG=$W/fast.log; : > "$STUB_LOG"
OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" KV_HOST_GB=44 \
  bash "$W/repo/engine/k31.sh" up fast 2>&1); RC=$?
[[ "$OUT" != *"not available with two stations"* ]] && pass "the fast profile: no such refusal" \
  || fail "the fast profile refuses KV_HOST_GB: $(echo "$OUT" | grep 'two stations' | cut -c1-120)"
if grep -nE 'echo ".*KV_HOST_GB.*docs/' "$SRC/engine/profiles/duo.env"; then
  fail "the KV_HOST_GB refusal names a document"
else
  pass "the KV_HOST_GB refusal names no document"
fi
[ $FAIL = 0 ] && echo "K31SH DUO KV: ALL PASS" || { echo "K31SH DUO KV: FAIL"; exit 1; }
