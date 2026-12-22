#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: K31_EXACT_SRC. Unset (native): the docker commands are byte
# for byte those of the k31.sh in git's HEAD (the official checkpoint mounted at /native as before). store: NATIVE may
# be unset; no /native mount and no K31_NATIVE, K31_EXACT_SRC=store reaches the container (also when config.env sets it
# without export), one line says so; refused when the store lacks a lo2 file beside a hi2 file. NATIVE unset without
# store, or another value: refused with a plain line. RecoverSSM is off here (KDA_RECOVER=0): its warm-up is tested in
# test_k31sh_recover.sh. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_exactsrc.sh [WORKDIR]
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/hi2b" "$W/draft" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; : > "$W/hi2b/L$L.hi2"; done; : > "$W/hi2b/L01.lo2"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
config() { { echo "MODEL=$W/model"; echo "HI2_DIR=${HI:-$W/hi2}"; echo "DRAFT=$W/draft"; echo "STATE=$W/state"
             echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"; echo "KV_HOST_GB=0"; echo "KDA_RECOVER=0"; echo "${1:-}"; } > "$W/$2/config.env"; }
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;; esac
exit 0
EOS
printf '#!/bin/bash\ncase "$*" in *http_code*) printf 200 ;; *) echo "{}" ;; esac\n' > "$W/bin/curl"
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
EOS
chmod +x "$W/bin/"*
printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $((494 << 20)) $((100 << 20)) > "$W/meminfo"
FAIL=0
run() { local case=$1 tree=$2 prof=$3; shift 3; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/$tree/engine/k31.sh" up "$prof" 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

config "NATIVE=$W/native" repo
if git -C "$SRC" cat-file -e HEAD:engine/k31.sh 2>/dev/null; then
  mkdir -p "$W/head/engine" "$W/head/tools/runner/universes"
  git -C "$SRC" show HEAD:engine/k31.sh > "$W/head/engine/k31.sh"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/head/engine/"
  config "NATIVE=$W/native" head
  for p in fast default; do
    run h-$p head $p; A=$(echo "$RUN" | sed "s#$W/head#TREE#g")
    run n-$p repo $p; B=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    { [ -n "$A" ] && [ "$A" = "$B" ]; } && pass "profile $p, K31_EXACT_SRC unset: docker commands byte for byte those of git's HEAD" \
      || fail "$p differs: $(diff <(echo "$A" | tr ' ' '\n') <(echo "$B" | tr ' ' '\n') | head -6 | tr '\n' ' ')"
  done
else
  echo "SKIP the comparison with git's HEAD (no git here)"
fi
run nat repo fast
{ [ "$RC" = 0 ] && has "-v $W/native:/native:ro" && has "-e K31_NATIVE=/native" && ! has K31_EXACT_SRC; } \
  && pass "native (default): the checkpoint mounted, K31_NATIVE set" || fail "native (rc $RC)"
config "" repo
run nonat repo fast
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "set NATIVE" && said "K31_EXACT_SRC=store"; } \
  && pass "NATIVE unset without K31_EXACT_SRC=store: refused, the message names both" || fail "nonat (rc $RC): $(echo "$OUT" | tail -1)"
run store repo fast K31_EXACT_SRC=store
{ [ "$RC" = 0 ] && ! has /native && ! has K31_NATIVE && has "-e K31_EXACT_SRC " \
  && said "exact rows from the record store's hi2 + lo2 records (K31_EXACT_SRC=store)"; } \
  && pass "K31_EXACT_SRC=store, NATIVE unset: no checkpoint mount, the setting reaches the container, one line" \
  || fail "store (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
config "K31_EXACT_SRC=store" repo
run storecfg repo fast
{ [ "$RC" = 0 ] && ! has /native && has "-e K31_EXACT_SRC "; } \
  && pass "K31_EXACT_SRC=store in config.env (not exported): reaches the container" || fail "storecfg (rc $RC)"
HI=$W/hi2b config "K31_EXACT_SRC=store" repo
run nolo2 repo fast
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "needs a lo2 file beside every hi2 file"; } \
  && pass "K31_EXACT_SRC=store with lo2 files missing: refused before anything starts" || fail "nolo2 (rc $RC): $(echo "$OUT" | tail -1)"
config "NATIVE=$W/native" repo
run bogus repo fast K31_EXACT_SRC=both
{ [ "$RC" != 0 ] && said "K31_EXACT_SRC=both: native"; } && pass "another value: refused with a plain line" || fail "bogus (rc $RC)"
[ $FAIL = 0 ] && echo "K31SH EXACT_SRC: ALL PASS" || echo "K31SH EXACT_SRC: FAILED"
exit $FAIL
