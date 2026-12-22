#!/bin/bash
# engine/k31.sh with docker, curl and nvidia-smi stubbed: images (VISION). Unset or 0: the docker commands are byte for
# byte those of the k31.sh in git's HEAD (text only: --language-model-only). VISION=1: no --language-model-only, the
# images a request (VISION_IMAGES, default 8) as --limit-mm-per-prompt, VISION_GB (default 2) GiB taken from KV_BYTES
# and MAXLEN shrunk to what the rest holds (16 GiB: 262,144 tokens) in whole 16,384-token blocks, one plain line;
# VISION_PATCHES: the checkpoint's preprocessor_config.json with in_patch_limit changed (everything else kept), mounted
# over the checkpoint's own. The duo profile turns images on (duo.env's VISION=1, since 1.1); VISION=0 turns them off
# there. Other values of VISION, VISION_GB, VISION_IMAGES or VISION_PATCHES, or a VISION_GB that
# leaves under 4 GiB of keys and values: refused before anything starts. Nothing starts: the stubs log their arguments.
#   engine/tests/test_k31sh_vision.sh [WORKDIR]       (K31SH_BASE=REV: compare with that revision's k31.sh, default HEAD)
set -u
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W/bin" "$W/repo/engine" "$W/repo/tools/runner/universes" "$W/model" "$W/hi2" "$W/draft" "$W/means" "$W/state"
for L in 01 02 03; do : > "$W/hi2/L$L.hi2"; : > "$W/hi2/L$L.lo2"; done
printf '{\n "media_proc_cfg": {"in_patch_limit": 65536, "patch_size": 14, "merge_kernel_size": 2},\n "auto_map": {"AutoProcessor": "x"}\n}\n' > "$W/model/preprocessor_config.json"
cp "$SRC/engine/k31.sh" "$W/repo/engine/"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/repo/engine/"
config() { { echo "MODEL=$W/model"; echo "HI2_DIR=$W/hi2"; echo "K31_EXACT_SRC=store"; echo "DRAFT=$W/draft"
             echo "MEANS_DIR=$W/means"; echo "STATE=$W/state"; echo "KLD_DIR=$W/state/kl"; echo "PORT=8199"
             echo "KV_HOST_GB=0"; echo "KDA_RECOVER=0"; } > "$W/$1/config.env"; }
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

config repo
BASE=${K31SH_BASE:-HEAD}
if git -C "$SRC" cat-file -e "$BASE:engine/k31.sh" 2>/dev/null; then
  mkdir -p "$W/head/engine" "$W/head/tools/runner/universes"
  git -C "$SRC" show "$BASE:engine/k31.sh" > "$W/head/engine/k31.sh"; cp -r "$SRC/engine/profiles" "$SRC/engine/overlay" "$W/head/engine/"
  config head
  for p in fast default; do
    run h-$p head $p; A=$(echo "$RUN" | sed "s#$W/head#TREE#g")
    run n-$p repo $p; B=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    run z-$p repo $p VISION=0; C=$(echo "$RUN" | sed "s#$W/repo#TREE#g")
    { [ -n "$A" ] && [ "$A" = "$B" ] && [ "$A" = "$C" ]; } \
      && pass "profile $p, VISION unset and VISION=0: docker commands byte for byte those of $BASE's k31.sh" \
      || fail "$p differs: $(diff <(echo "$A" | tr ' ' '\n') <(echo "$B" | tr ' ' '\n') | head -6 | tr '\n' ' ')"
  done
else
  echo "SKIP the comparison with git's HEAD (no git here)"
fi
run off repo fast
{ [ "$RC" = 0 ] && has "--language-model-only" && ! has "--limit-mm-per-prompt" && has "--kv-cache-memory-bytes 17179869184" \
  && has "--max-model-len 262144" && ! has "--quantization-config" && ! said "images on"; } \
  && pass "text only by default: --language-model-only, the profile's KV and MAXLEN, no quantization config" \
  || fail "off (rc $RC)"
run on repo fast VISION=1
{ [ "$RC" = 0 ] && ! has "--language-model-only" && has '--limit-mm-per-prompt {"image":8}' \
  && has "--kv-cache-memory-bytes 15032385536" && has "--max-model-len 229376" && ! has preprocessor_config \
  && has '--quantization-config {"ignore":["vision_tower.*","mm_projector.*"]}' \
  && said "images on (VISION=1): up to 8 a request; 2 GiB"; } \
  && pass "VISION=1: no --language-model-only, 8 images a request, 2 GiB from the keys and values (16 -> 14 GiB), MAXLEN 262,144 -> 229,376, the vision tower and projector left out of the FP8 quantization, one line" \
  || fail "on (rc $RC): $(echo "$OUT" | grep -i image | head -2 | tr '\n' ' ')"
run big repo fast VISION=1 KV_BYTES=23622320128
{ [ "$RC" = 0 ] && has "--kv-cache-memory-bytes 21474836480" && has "--max-model-len 262144"; } \
  && pass "VISION=1 with 22 GiB (the duo's): 20 GiB left, MAXLEN kept" || fail "big (rc $RC)"
run opts repo fast VISION=1 VISION_GB=3 VISION_IMAGES=2 VISION_PATCHES=16384
P=$W/state/vision/preprocessor_config.json
{ [ "$RC" = 0 ] && has '--limit-mm-per-prompt {"image":2}' && has "--kv-cache-memory-bytes 13958643712" \
  && has "--max-model-len 212992" && has "-v $P:/model/preprocessor_config.json:ro" \
  && python3 -I -c 'import json, sys; c = json.load(open(sys.argv[1])); m = c["media_proc_cfg"]
sys.exit(0 if m["in_patch_limit"] == 16384 and m["patch_size"] == 14 and c["auto_map"] == {"AutoProcessor": "x"} else 1)' "$P"; } \
  && pass "VISION_GB=3, VISION_IMAGES=2, VISION_PATCHES=16384: their flags, the patch limit in a copy of the checkpoint's settings mounted over them" \
  || fail "opts (rc $RC)"
run qc repo fast VISION=1 'QUANT_CONFIG={"ignore":["lm_head"]}'
{ [ "$RC" = 0 ] && has '--quantization-config {"ignore":["lm_head","vision_tower.*","mm_projector.*"]}'; } \
  && pass "VISION=1 with a QUANT_CONFIG of its own: the two vision patterns added to its ignore list" || fail "qc (rc $RC)"
run duo repo duo
{ [ "$RC" = 0 ] && ! has "--language-model-only" && has '--limit-mm-per-prompt {"image":8}' && said "images on (VISION=1)" \
  && has "--kv-cache-memory-bytes 16213082112" && has "--max-model-len 262144"; } \
  && pass "profile duo: images on by default (duo.env's VISION=1), 17,510 -> 15,462 MiB of keys and values (1.4), MAXLEN kept" || fail "duo (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
run duo0 repo duo VISION=0
{ [ "$RC" = 0 ] && has "--language-model-only" && ! has "--limit-mm-per-prompt" && ! said "images on" \
  && has "--kv-cache-memory-bytes 18360565760"; } \
  && pass "profile duo with VISION=0: text only, all 17,510 MiB for keys and values" || fail "duo0 (rc $RC): $(echo "$OUT" | tail -2 | tr '\n' ' ')"
for bad in "VISION=2" "VISION=1 VISION_GB=x" "VISION=1 VISION_IMAGES=0" "VISION=1 VISION_PATCHES=lots" "VISION=1 VISION_GB=13"; do
  run bad repo fast $bad
  { [ "$RC" != 0 ] && [ -z "$RUN" ]; } && pass "$bad: refused before anything starts ($(echo "$OUT" | tail -1 | cut -c1-90))" \
    || fail "$bad (rc $RC)"
done
[ $FAIL = 0 ] && echo "K31SH VISION: ALL PASS" || echo "K31SH VISION: FAILED"
exit $FAIL
