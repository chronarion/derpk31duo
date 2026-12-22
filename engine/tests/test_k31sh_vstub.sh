#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: the timing-only switches K31_V_* (k31_engine/vstub.py). None
# set: the docker commands are byte for byte those of the k31.sh in git's HEAD. Set: refused on port 8113 and on a host
# other than 127.0.0.1 (nothing started, a plain line); on 127.0.0.1 and another port they reach the container. An
# empty value counts as unset. K31_DUO_SHARED (the duo's test switch): refused on 8113, and on another port the RDMA
# devices and the duo's build reach the container. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_vstub.sh [WORKDIR]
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
    { [ -n "$A" ] && [ "$A" = "$B" ]; } && pass "profile $p, no K31_V_*: docker commands byte for byte those of git's HEAD" \
      || fail "$p differs: $(diff <(echo "$A" | tr ' ' '\n') <(echo "$B" | tr ' ' '\n') | head -6 | tr '\n' ' ')"
  done
else
  echo "SKIP the comparison with git's HEAD (no git here)"
fi
config "NATIVE=$W/native
PORT=8113" repo
run p8113 repo fast K31_V_SHARED_OFF=1
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "refused on port 8113"; } && pass "a switch on port 8113: refused, nothing started" \
  || fail "p8113 (rc $RC): $(echo "$OUT" | tail -1)"
run p8113e repo fast K31_V_ROUTE=
{ [ "$RC" = 0 ] && [ -n "$RUN" ]; } && pass "an empty K31_V_ROUTE on port 8113: not a switch, starts" || fail "p8113e (rc $RC)"
config "NATIVE=$W/native
PORT=8114
HOST=0.0.0.0" repo
run h0 repo fast K31_V_ATTN65=1
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "host 0.0.0.0"; } && pass "a switch on host 0.0.0.0: refused" || fail "h0 (rc $RC): $(echo "$OUT" | tail -1)"
config "NATIVE=$W/native
PORT=8114" repo
run ok repo fast K31_V_SHARED_OFF=1 K31_V_ROUTE=/kl/v/route.pt
{ [ "$RC" = 0 ] && has "-e K31_V_SHARED_OFF " && has "-e K31_V_ROUTE "; } && pass "127.0.0.1:8114: the switches reach the container" \
  || fail "ok (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
# K31_DUO_SHARED (k31_engine/duo.py): refused on 8113; elsewhere the RDMA devices, build/duo and duo/ reach the container
mkdir -p "$W/repo/build/duo"; : > "$W/repo/build/duo/libduolink.so"; : > "$W/repo/build/duo/libduok.so"
run duo1 repo fast K31_DUO_SHARED=1
{ [ "$RC" = 0 ] && has "-e K31_DUO_SHARED " && has "--device /dev/infiniband/uverbs1" && has "$W/repo/build/duo:/duo:ro" \
  && has "$W/repo/duo:/duo-src:ro"; } && pass "K31_DUO_SHARED on 8114: the RDMA devices and the duo's build reach the container" \
  || fail "duo1 (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run duo3 repo fast K31_DUO_WING=1
{ [ "$RC" = 0 ] && has "-e K31_DUO_WING " && has "--device /dev/infiniband/uverbs0"; } \
  && pass "K31_DUO_WING on 8114: the RDMA devices reach the container" || fail "duo3 (rc $RC): $(echo "$OUT" | tail -1)"
config "NATIVE=$W/native
PORT=8113" repo
run duo4 repo fast K31_DUO_WING=1
{ [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "K31_DUO_WING on 8113: refused" || fail "duo4 (rc $RC): $(echo "$OUT" | tail -1)"
run duo2 repo fast K31_DUO_SHARED=1
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "refused on port 8113"; } && pass "K31_DUO_SHARED on 8113: refused" \
  || fail "duo2 (rc $RC): $(echo "$OUT" | tail -1)"
[ $FAIL = 0 ] && echo "K31SH VSTUB: ALL PASS" || echo "K31SH VSTUB: FAILED"
exit $FAIL
