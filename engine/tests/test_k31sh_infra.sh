#!/bin/bash
# engine/k31.sh's start-up additions of round 32 (A2) with docker, curl, nvidia-smi and python3 stubbed (python3 only
# records that it was called: none of these paths may call it): the start-up timeline at ready (engine/startline.awk over
# the container's log; TIMELINE=0: none; nothing without the engine's lines), the health poll (HEALTH_S, 2 s by default)
# and its ready line, and JIT_CACHE=1 (a folder per image under STATE/jitcache, or JIT_CACHE_DIR, mounted at /jitcache
# with CuTe DSL's and FlashAttention's cache settings, the files counted at ready; a relative folder is refused and the
# engine starts without it; unset: no mount, no line); and 2.0's K31_API_CPUS (at ready, engine/apipin.py run inside the
# container by docker exec, its line said; unset: no exec; not a core list: refused before anything starts). A minimal
# profile (no policy file, no images, no drafts). Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_infra.sh [WORKDIR]     (WORKDIR: an empty folder; default mktemp)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine/profiles" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/state"
for L in 01 02; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
cp "$SRC/engine/k31.sh" "$SRC/engine/startline.awk" "$SRC/engine/apipin.py" "$W/repo/engine/"
printf 'export K31_MODE=staged\n' > "$W/repo/engine/profiles/mini.env"
{ echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"
  echo "PORT=8199"; echo "KDA_RECOVER=0"; echo "KV_HOST_GB=0"; } > "$W/repo/config.env"
# the engine's log as docker logs -t gives it: the markers of a two-station start (B's of 12-19 16:35, shortened)
cat > "$W/server.log" <<'EOS'
2026-12-20T00:35:30.396198194Z (EngineCore pid=405) INFO 12-20 00:35:30 [core.py:146] Initializing a V1 LLM engine (v0.1.dev24216+g266e88c05) with config: model='/model'
2026-12-20T00:37:06.202200632Z (EngineCore pid=405) INFO 12-20 00:37:06 [default_loader.py:506] Loading weights took 81.63 seconds
2026-12-20T00:37:10.225127474Z (EngineCore pid=405) INFO 12-20 00:37:10 [default_loader.py:506] Loading weights took 2.10 seconds
2026-12-20T00:37:11.626418527Z (EngineCore pid=405) INFO 12-20 00:37:11 [model_runner.py:430] Model loading took 55.35 GiB memory and 90.084260 seconds
2026-12-20T00:38:06.769596856Z K31 ACTIVE mode staged: 92 MoE layers, 9354 resident expert rows in HBM (162 GB)
2026-12-20T00:40:59.437473879Z K31 K31_LS=B: the sharded lockstep's MoE exchange (2 ranks) with 192.0.2.1:18830 (92 layers); connected in 135.3 s; proxy on core 20
2026-12-20T00:41:25.738083275Z (EngineCore pid=405) INFO 12-20 00:41:25 [kv_cache_utils.py:1147] GPU KV cache size: 691,106 tokens, Maximum concurrency for 262,144 tokens per request: 2.64x
2026-12-20T00:41:57.777082432Z (EngineCore pid=405) INFO 12-20 00:41:57 [kernel_warmup.py:232] JIT kernel warmup finished in 31.55s.
2026-12-20T00:42:08.052568459Z (EngineCore pid=405) INFO 12-20 00:42:08 [kernel_warmup.py:317] Skipping FlashInfer autotune because it is disabled.
2026-12-20T00:43:56.611429080Z K31 DSA upstream indexer (K31_DSA_UPSTREAM): 24 DSA layers, shapes (rows, q) [(2, 2)], scratch 36.5 MiB shared (after the KV cache), built in 83.6 s
2026-12-20T00:44:34.637451156Z K31 K31_DSA_CHAIN: 24 DSA layers, shapes (rows, q) [(2, 2)], parts QXKRUV; MLA pages of 16384 tokens, built in 38.0 s
2026-12-20T00:46:05.325502934Z (EngineCore pid=405) INFO 12-20 00:46:05 [model_runner.py:1197] Graph capturing finished in 91 secs, took 1.12 GiB
EOS
cat > "$W/bin/docker" <<'EOS'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in
  run) echo fake-id ;;
  image) echo "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" ;;
  inspect) case "$*" in *StartedAt*) echo "2026-12-20T00:35:00.500000000Z" ;; *-f*) echo running ;; *) exit 1 ;; esac ;;
  logs) [ "${STUB_NOLOG:-0}" = 1 ] || cat "$STUB_SERVER_LOG" ;;
esac
exit 0
EOS
cat > "$W/bin/curl" <<'EOS'
#!/bin/bash
n=$(( $(cat "$STUB_CURLS" 2> /dev/null || echo 0) + 1 )); echo $n > "$STUB_CURLS"
case "$*" in *http_code*) [ $n -ge "${STUB_READY_AT:-1}" ] && printf 200 || printf 000 ;; *) echo "{}" ;; esac
EOS
cat > "$W/bin/nvidia-smi" <<'EOS'
#!/bin/bash
echo "GPU-00000000-0000-0000-0000-000000000060, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
echo "GPU-00000000-0000-0000-0000-0000000000b3, NVIDIA GB300"
EOS
printf '#!/bin/bash\necho "python3 $*" >> "$STUB_PY"\nexit 1\n' > "$W/bin/python3"
chmod +x "$W/bin/"*
FAIL=0
run() { local case=$1; shift; export STUB_LOG=$W/$case.log STUB_CURLS=$W/$case.curls STUB_PY=$W/$case.py
  : > "$STUB_LOG"; rm -f "$STUB_CURLS" "$STUB_PY"
  local t0=$(date +%s)
  OUT=$(env -i HOME="$HOME" PATH="$W/bin:/usr/bin:/bin" STUB_LOG="$STUB_LOG" STUB_CURLS="$STUB_CURLS" STUB_PY="$STUB_PY" \
        STUB_SERVER_LOG="$W/server.log" "$@" bash "$W/repo/engine/k31.sh" up mini 2>&1); RC=$?
  SECS=$(( $(date +%s) - t0 ))
  RUN=$(grep '^docker run ' "$STUB_LOG" || true); echo "$OUT" > "$W/$case.out"; }
has() { case "$RUN" in *"$1"*) return 0;; esac; return 1; }
said() { case "$OUT" in *"$1"*) return 0;; esac; return 1; }
nopy() { [ ! -s "$STUB_PY" ]; }
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }

TL="start-up timeline (s): total "
run plain
{ [ "$RC" = 0 ] && said "ready on :8199 after " && said "$TL" && said "start 41, load 90 (weights 82), banks 55, setup 37, connect 135, kv 26, warm-ups 42 (JIT 31.6), forwards 25, DSA indexer 84, DSA chain 38, graphs 91, api " \
  && ! has "/jitcache" && ! has "CUTE_DSL_CACHE_DIR" && ! said "JIT cache" && nopy; } \
  && pass "default: the ready line, then the timeline from the log's markers (B's of 12-19: as round 32's table 1.4); no JIT cache, no python3" \
  || fail "plain (rc $RC): $(echo "$OUT" | grep -E 'ready|timeline|JIT' | tr '\n' ' ' | cut -c1-400) py: $(cat "$STUB_PY" 2> /dev/null | head -2)"
l=$(echo "$OUT" | grep -n "ready on :8199" | cut -d: -f1); m=$(echo "$OUT" | grep -n "start-up timeline" | cut -d: -f1)
[ -n "$l" ] && [ -n "$m" ] && [ "$m" = $((l + 1)) ] && pass "  the timeline is the line after the ready line" || fail "timeline order: ready $l, timeline $m"
run notl TIMELINE=0
{ [ "$RC" = 0 ] && said "ready on :8199" && ! said "start-up timeline"; } && pass "TIMELINE=0: no timeline line" || fail "notl (rc $RC)"
run nolog STUB_NOLOG=1
{ [ "$RC" = 0 ] && said "ready on :8199" && ! said "start-up timeline"; } && pass "no engine lines: no timeline line, the start goes on" || fail "nolog (rc $RC)"
run jit JIT_CACHE=1
JD=$W/state/jitcache/0123456789ab
{ [ "$RC" = 0 ] && has "-v $JD:/jitcache " && has "-e CUTE_DSL_CACHE_DIR=/jitcache/cute " && has "-e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 " \
  && has "-e FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/jitcache/fa4 " && [ -d "$JD/cute" ] && [ -d "$JD/fa4" ] \
  && said "JIT cache (JIT_CACHE=1): $JD, 0 files, at /jitcache" && said "JIT cache: 0 files in $JD (0 before this start)" && nopy; } \
  && pass "JIT_CACHE=1: STATE/jitcache/IMAGE (12 hex) mounted at /jitcache with the DSL's and FlashAttention's settings; files counted" \
  || fail "jit (rc $RC): $(echo "$RUN" | grep -o -- '-v [^ ]*jitcache[^ ]*' | head -2) $(echo "$OUT" | grep 'JIT' | tr '\n' ' ')"
mkdir -p "$JD/fa4"; : > "$JD/fa4/0abc.o"; : > "$JD/fa4/0abc.lock"
run jit2 JIT_CACHE=1
said "JIT cache (JIT_CACHE=1): $JD, 1 files, at /jitcache" && pass "  a second start sees the files (lock files not counted)" || fail "jit2: $(echo "$OUT" | grep 'JIT' | tr '\n' ' ')"
run jitdir JIT_CACHE=1 JIT_CACHE_DIR=$W/jc-cold
{ [ "$RC" = 0 ] && has "-v $W/jc-cold:/jitcache " && [ -d "$W/jc-cold/fa4" ]; } && pass "JIT_CACHE_DIR: that folder instead" || fail "jitdir (rc $RC)"
run jitrel JIT_CACHE=1 JIT_CACHE_DIR=relative/dir
{ [ "$RC" = 0 ] && ! has "/jitcache" && said "JIT cache (JIT_CACHE=1): no folder ('relative/dir'" && ! said "JIT cache: "; } \
  && pass "a relative JIT_CACHE_DIR: refused with a line, the engine starts without it" || fail "jitrel (rc $RC): $(echo "$OUT" | grep 'JIT' | tr '\n' ' ')"
run poll STUB_READY_AT=3 HEALTH_S=1
{ [ "$RC" = 0 ] && said "ready on :8199 after " && [ "$(cat "$STUB_CURLS")" = 3 ] && [ "$SECS" -ge 2 ] && [ "$SECS" -le 6 ]; } \
  && pass "HEALTH_S=1: ready at the third poll after about 2 s ($SECS s)" || fail "poll (rc $RC): $(cat "$STUB_CURLS") polls in $SECS s"
run poll2 STUB_READY_AT=2
{ [ "$RC" = 0 ] && [ "$SECS" -ge 2 ] && [ "$SECS" -le 6 ]; } && pass "the default poll: every 2 s ($SECS s to the second)" || fail "poll2 (rc $RC): $SECS s"
grep -q '^docker exec' "$W/plain.log" && fail "plain: a docker exec without K31_API_CPUS" || pass "K31_API_CPUS unset: no docker exec"
run api K31_API_CPUS=56-69
{ [ "$RC" = 0 ] && grep -qE '^docker exec -i [^ ]+ python3 -I - 56-69$' "$STUB_LOG" && said "K31_API_CPUS=56-69: no answer from the container" && nopy; } \
  && pass "K31_API_CPUS=56-69: at ready, engine/apipin.py inside the container (docker exec), its line said; no host python3" \
  || fail "api (rc $RC): $(grep '^docker exec' "$STUB_LOG" | head -2 | tr '\n' ' ') $(echo "$OUT" | grep 'K31_API_CPUS' | tr '\n' ' ')"
l=$(echo "$OUT" | grep -n "start-up timeline" | cut -d: -f1); m=$(echo "$OUT" | grep -n "K31_API_CPUS=56-69: " | cut -d: -f1)
[ -n "$l" ] && [ -n "$m" ] && [ "$m" -gt "$l" ] && pass "  its line after the timeline" || fail "api order: timeline $l, pin $m"
run apibad K31_API_CPUS=all
{ [ "$RC" != 0 ] && said "K31_API_CPUS=all: a list of cores" && [ -z "$RUN" ] && ! grep -q '^docker exec' "$STUB_LOG"; } \
  && pass "K31_API_CPUS=all: refused before anything starts" || fail "apibad (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
[ $FAIL = 0 ] && echo "K31SH INFRA: ALL PASS" || echo "K31SH INFRA: FAILED"
exit $FAIL
