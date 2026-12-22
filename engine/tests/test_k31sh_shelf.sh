#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed and a fake /proc/meminfo (MEMINFO): the lo2 shelf's setting
# (SHELF_GB, derpk31duo 1.6; k31_engine/shelf.py). The duo's profile: unset is auto (1.6's default) at 262,144 tokens
# with 8,192-token pieces, off with a plain line with CONTEXT=1M or 16,384-token pieces; 0: off, none of its flags.
# auto: K31_SHELF=1, K31_SHELF_AUTO=1 and K31_SHELF_GB = the most up to 52 GiB (K31_SHELF_AUTO_GB, the duo's profile
# and k31.sh's default) that the host has beside the engine's limit, which grows by that much and never past the host's
# memory (the duo profile on a stock 494-GiB station: 430g + 52 = 482g, and three lane buffers unless the caller sets
# K31_PROMPT_CELANE_BUFS; the default profile after its automatic KV store: 464g + 30); a SHELF_GB given with CONTEXT=1M
# or 16,384-token pieces is refused; no room (the default profile's automatic KV store fills a 464-GiB host): off, on
# the limit would pass the host's memory (naming the largest N that fits), with no limit and no 20 GiB to spare, or
# when N is not a whole number. Only the shelf's flags and the limit differ from the command line without it. After the
# start k31.sh repeats the engine's lines about the shelf (what it holds, and the plain line of a smaller automatic
# shelf). Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_shelf.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/native" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
printf 'export K31_MODE=staged\n' > "$W/repo/engine/profiles/nolimit.env"      # (a profile without a memory limit)
{ echo "NATIVE=$W/native"; echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "DRAFT=$W/draft"
  echo "MEANS_DIR=$W/means"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"; echo "KDA_RECOVER=0"; } \
  > "$W/repo/config.env"
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
if [ "$1" = run ]; then
  case "$*" in *band.sidecar*) k=band;; *) k=engine;; esac
  echo "env $k SHELF=${K31_SHELF:-} GB=${K31_SHELF_GB:-} AUTO=${K31_SHELF_AUTO:-}" >> "$STUB_LOG"
  echo "bufs $k ${K31_PROMPT_CELANE_BUFS:-}" >> "$STUB_LOG"
fi
case "$1" in run) echo fake-id;; inspect) if [ "${2:-}" = -f ]; then echo running; else exit 1; fi;;
  logs) echo "K31 lo2 shelf: 6,958 records of 9,289,728 bytes = 60.2 GiB pinned in 7.0 s (9.2 GB/s): layers 72-83, 84-92, 48-59, layer 60 in part (35 of 189) of the 45 shelf layers' 8,424 bank-only experts (72.9 GiB); sized automatically"
        [ "${STUB_SHORT:-0}" = 1 ] && echo "K31 lo2 shelf: 21.3 GiB of 52: layers 72-83, layer 84 in part; long prompts gain less closeness; free host memory for the full shelf, or SHELF_GB=0 turns it off";; esac
exit 0
EOS
printf '#!/bin/bash\ncase "$*" in *http_code*) printf 200 ;; *) echo "{}" ;; esac\n' > "$W/bin/curl"
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
EOS
chmod +x "$W/bin/"*
meminfo() { printf 'MemTotal:       %d kB\nMemFree:        1000 kB\nMemAvailable:   %d kB\n' $(($1 << 20)) $(($2 << 20)) > "$W/meminfo"; }
FAIL=0
run() { local case=$1 prof=$2; shift 2; export STUB_LOG=$W/$case.log; : > "$STUB_LOG"
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" MEMINFO="$W/meminfo" "$@" bash "$W/repo/engine/k31.sh" up "$prof" 2>&1); RC=$?
  RUN=$(grep '^docker run ' "$STUB_LOG" | grep -v -- '-m band.sidecar' || true); echo "$OUT" > "$W/$case.out"
  ENG=$(grep '^env engine ' "$STUB_LOG" | tail -1); BUFS=$(grep '^bufs engine ' "$STUB_LOG" | tail -1 | cut -d' ' -f3); }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
strip() { echo "$1" | sed 's/ -e K31_SHELF_AUTO_GB / /; s/ -e K31_SHELF_GB / /; s/ -e K31_SHELF_AUTO / /; s/ -e K31_SHELF / /; s/--memory [0-9]*g/--memory X/' | tr ' ' '\n' | grep -v '^$' | sort; }

meminfo 494 100
run zero duo SHELF_GB=0
OFF=$RUN
{ [ "$RC" = 0 ] && ! has K31_SHELF && [ "$ENG" = "env engine SHELF= GB= AUTO=" ] && has "--memory 430g " && ! said "lo2 shelf" \
  && [ "$BUFS" = 2 ]; } \
  && pass "duo, SHELF_GB=0: off, no shelf flag, --memory 430g, nothing said, two lane buffers" || fail "zero (rc $RC): $ENG bufs $BUFS $(echo "$OUT" | tail -1)"
run unset duo
UNSET=$RUN
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine SHELF=1 GB=52 AUTO=1" ] && has "-e K31_SHELF " && has "-e K31_SHELF_GB " \
  && has "-e K31_SHELF_AUTO " && has "--memory 482g " && [ "$BUFS" = 3 ] && said "lo2 shelf: automatic, up to 52 GiB (sized once the start-up is over); the engine's memory limit 430g + 52 GiB = 482g" \
  && said "lo2 shelf: 6,958 records of 9,289,728 bytes = 60.2 GiB pinned" && ! said "GiB of 52"; } \
  && pass "duo, SHELF_GB unset (1.6's default) on a 494-GiB station: auto up to 52 GiB, --memory 482g, three lane buffers, the engine's line repeated" \
  || fail "unset (rc $RC): $ENG $(echo "$OUT" | grep 'shelf' | tr '\n' ' ' | cut -c1-300)"
[ "$(strip "$OFF")" = "$(strip "$RUN")" ] && pass "  auto and off command lines differ only by the shelf's flags and the limit" \
  || fail "auto/off other differences: $(diff <(strip "$OFF") <(strip "$RUN")| head -6 | tr '\n' ' ')"
run auto duo SHELF_GB=auto
{ [ "$RC" = 0 ] && [ "$RUN" = "$UNSET" ]; } && pass "SHELF_GB=auto: the same command line as unset" || fail "auto (rc $RC): $ENG"
run short duo STUB_SHORT=1
{ [ "$RC" = 0 ] && said "lo2 shelf: 21.3 GiB of 52: layers 72-83, layer 84 in part; long prompts gain less closeness; free host memory for the full shelf, or SHELF_GB=0 turns it off"; } \
  && pass "a smaller automatic shelf: k31.sh repeats the engine's plain line" || fail "short (rc $RC): $(echo "$OUT" | grep 'shelf' | tail -1)"
run bufs2 duo K31_PROMPT_CELANE_BUFS=2
{ [ "$RC" = 0 ] && [ "$BUFS" = 2 ]; } && pass "the caller's K31_PROMPT_CELANE_BUFS=2 wins over the shelf's three" || fail "bufs2 (rc $RC): $BUFS"
run def1m duo CONTEXT=1M
{ [ "$RC" = 0 ] && [ -n "$RUN" ] && ! has K31_SHELF && [ "$ENG" = "env engine SHELF= GB= AUTO=" ] && [ "$BUFS" = 2 ] \
  && said "lo2 shelf: off with CONTEXT=1M (not measured there)"; } \
  && pass "duo with CONTEXT=1M, SHELF_GB unset: started with the shelf off, one plain line" || fail "def1m (rc $RC): $ENG $(echo "$OUT" | grep -i shelf | tail -1)"
run auto1m duo SHELF_GB=auto CONTEXT=1M
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "SHELF_GB=auto (the lo2 shelf) is not offered with CONTEXT=1M yet" && said "(docs/configuration.md)"; } \
  && pass "duo with CONTEXT=1M, SHELF_GB=auto given: refused before anything starts (GPU memory at a 1M prompt's peak)" || fail "auto1m (rc $RC): $(echo "$OUT" | tail -1)"
run def16 duo K31_PROMPT_PIECE=16384
{ [ "$RC" = 0 ] && [ -n "$RUN" ] && ! has K31_SHELF && [ "$BUFS" = 2 ] \
  && said "lo2 shelf: off with K31_PROMPT_PIECE=16384 (not measured there)"; } \
  && pass "duo with 16,384-token pieces, SHELF_GB unset: started with the shelf off, one plain line" || fail "def16 (rc $RC): $ENG $(echo "$OUT" | grep -i shelf | tail -1)"
run piece16 duo SHELF_GB=52 K31_PROMPT_PIECE=16384
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "is not offered with K31_PROMPT_PIECE=16384 yet" && said "(docs/configuration.md)"; } \
  && pass "duo with 16,384-token pieces, SHELF_GB=52 given: refused before anything starts" || fail "piece16 (rc $RC): $(echo "$OUT" | tail -1)"
run cap duo K31_SHELF_AUTO_GB=64
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine SHELF=1 GB=64 AUTO=1" ] && has "--memory 494g "; } \
  && pass "K31_SHELF_AUTO_GB=64 given: up to 64 GiB (all the room), --memory 494g" || fail "cap (rc $RC): $ENG"
run exact duo SHELF_GB=52
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine SHELF=1 GB=52 AUTO=0" ] && has "--memory 482g " \
  && said "lo2 shelf: SHELF_GB=52; the engine's memory limit 430g + 52 GiB = 482g"; } \
  && pass "SHELF_GB=52: exactly 52 GiB (K31_SHELF_AUTO=0), --memory 482g" || fail "exact (rc $RC): $ENG $(echo "$OUT" | grep shelf)"
run toobig duo SHELF_GB=70
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "SHELF_GB=70 does not fit" && said "SHELF_GB=64 or less fits beside it"; } \
  && pass "SHELF_GB=70 beside 430g on a 494-GiB host: refused before anything starts, naming 64" || fail "toobig (rc $RC): $(echo "$OUT" | tail -1)"
run words duo SHELF_GB=lots
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "SHELF_GB=lots: a whole number of GiB, auto"; } && pass "SHELF_GB=lots: refused" || fail "words (rc $RC)"
run kv default SHELF_GB=auto
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine SHELF=1 GB=30 AUTO=1" ] && has "--kv-offloading-size 44 " && has "--memory 494g "; } \
  && pass "the default profile: the KV store's 44 GiB first (464g), then the shelf up to 30 GiB, --memory 494g" \
  || fail "kv (rc $RC): $ENG $(echo "$RUN" | grep -o -- '--memory [^ ]*')"
meminfo 464 60
run noroom default SHELF_GB=auto
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine SHELF= GB= AUTO=" ] && has "--memory 464g " && said "lo2 shelf: off. The engine's memory limit (464g) leaves no room"; } \
  && pass "the default profile on a 464-GiB host, SHELF_GB=auto: the KV store takes the room, the shelf is off with one line" \
  || fail "noroom (rc $RC): $ENG $(echo "$OUT" | grep shelf)"
meminfo 494 100
run nolimit nolimit SHELF_GB=auto
{ [ "$RC" = 0 ] && [ "$ENG" = "env engine SHELF=1 GB=52 AUTO=1" ] && ! has "--memory "; } \
  && pass "no engine limit, SHELF_GB=auto: up to 52 GiB (k31.sh's default cap), no --memory" || fail "nolimit (rc $RC): $ENG"
run nolimit2 nolimit SHELF_GB=480
{ [ "$RC" != 0 ] && [ -z "$RUN" ] && said "SHELF_GB=480 does not fit in this host's 494 GiB with 20 GiB to spare"; } \
  && pass "no engine limit, SHELF_GB=480 on a 494-GiB host: refused" || fail "nolimit2 (rc $RC): $(echo "$OUT" | tail -1)"
[ $FAIL = 0 ] && echo "K31SH SHELF: ALL PASS" || echo "K31SH SHELF: SOME FAILED"
exit $FAIL
