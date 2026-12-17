#!/bin/bash
# derpk31duo / derpk31trio: Kimi K3.1 Pro on two or more DGX Stations that work as one. Run it on the coordinator.
#   ./duo.sh check                     is everything in place? (a few seconds; starts nothing)
#   ./duo.sh up                        start all engines and the service (10 to 15 minutes; the first time, 25)
#   ./duo.sh status                    what is running, on one station or all
#   ./duo.sh down                      stop everything, on all stations
#   ./duo.sh restart                   down, then up
#   ./duo.sh logs here|other|A|B|C|service [LINES]
#   ./duo.sh sync                      copy this code (and missing config.env) to remote stations, build on all
#   ./duo.sh sync --data [--pull]      copy model data over the cables (--to B,C; --pull --from B; --parallel N; --dry-run)
#   ./duo.sh net [--apply]             the cables' setup on all stations, as commands (--apply runs them, after asking)
# Settings: pair.env (2 stations; copy pair.example.env) or trio.env / CLUSTER_ENV (3+ stations; copy trio.example.env);
# config.env, where the model files are (sync copies it; config.local.env: one station's own); engine/profiles/duo.env
# or trio.env, how the engines run. See docs/operations.md, docs/configuration.md and docs/trio.md.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$REPO" || exit 1
# (the environment wins over pair.env / trio.env / CLUSTER_ENV)
_env=$(export -p | grep -E '^declare -x (OTHER|OTHER_DIR|LINK_HERE|LINK_OTHER|LINK2_HERE|LINK2_OTHER|ROLE|SERVE_HOST|SERVE_PORT|ALONE|ENGINE_PORT|SSH|VISION|VISION_GB|VISION_IMAGES|VISION_PATCHES|CONTEXT|KV_FORMAT|KV_DRAFT|SHELF_GB|DUO_TEST_SKEW|DUO_IMAGE_MAX_MB|DUO_IMAGE_FETCH_S|PROFILE|CLUSTER_ENV|STATIONS|SSH_[A-H]|DIR_[A-H]|LINK_[A-H]_[A-H])=' || true)
if [ -n "${CLUSTER_ENV:-}" ]; then
  _ce=$CLUSTER_ENV
  case "$_ce" in */*) ;; *) _ce="./$_ce";; esac
  [ -f "$_ce" ] || { echo "CLUSTER_ENV=$CLUSTER_ENV: file not found" >&2; exit 1; }
  . "$_ce"
elif [ "${PROFILE:-}" = trio ] && [ -f trio.env ]; then
  . ./trio.env
elif [ -f pair.env ]; then
  . ./pair.env
elif [ -f trio.env ]; then
  . ./trio.env
fi
eval "$_env"
PROFILE=${PROFILE:-duo}
STATIONS=${STATIONS:-}
is_mesh() {
  local _n=0 _r
  for _r in ${STATIONS//,/ }; do _n=$((_n + 1)); done
  [ "$_n" -ge 3 ]
}
OTHER=${OTHER:-} OTHER_DIR=${OTHER_DIR:-derpk31duo}
LINK_HERE=${LINK_HERE:-} LINK_OTHER=${LINK_OTHER:-}
LINK2_HERE=${LINK2_HERE:-} LINK2_OTHER=${LINK2_OTHER:-}         # (a second cable, if there is one)
[ -n "$LINK2_HERE" ] && [ -n "$LINK2_OTHER" ] || LINK2_HERE="" LINK2_OTHER=""
ROLE=${ROLE:-A}                                # this station's half of the experts; the other station has the other
SERVE_HOST=${SERVE_HOST:-127.0.0.1} SERVE_PORT=${SERVE_PORT:-8113}
if is_mesh; then ALONE=${ALONE:-all}; else ALONE=${ALONE:-both}; fi   # which stations may serve alone
ENGINE_PORT=${ENGINE_PORT:-18114}              # and the three above it: the engines' control port, two for meeting
CTL_PORT=$((ENGINE_PORT + 1)) MEET_PORT=$((ENGINE_PORT + 2))
NAME=derpk31duo
# images (VISION=1 in pair.env or the environment; docs/configuration.md, "Images"), the context (CONTEXT=1M), the
# KV cache's formats (KV_FORMAT, KV_DRAFT; docs/long-context.md) and the lo2 shelf (SHELF_GB; docs/prefill.md): both
# engines get the same settings
for _v in VISION VISION_GB VISION_IMAGES VISION_PATCHES CONTEXT KV_FORMAT KV_DRAFT SHELF_GB; do [ -n "${!_v:-}" ] && export "${_v?}"; done
# the engines' switches pair.env sets (K31_*): exported, so that this station's engine gets them and up passes them to
# the other station's (a plain NAME=value in pair.env stayed in this shell: neither engine got it). Not KV_HOST_GB: no
# KV store in CPU memory with two stations yet (duo.env refuses one from the environment)
for _v in $(compgen -v | grep -E '^K31_[A-Z0-9_]+$'); do export "${_v?}"; done
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
SSH=${SSH:-ssh -o BatchMode=yes -o ConnectTimeout=8}
STATE=$REPO/state
other_role() { [ "$ROLE" = A ] && echo B || echo A; }
say() { echo "$*"; }
die() { echo "$*" >&2; exit 1; }
there() { $SSH "$OTHER" "cd $(printf %q "$OTHER_DIR") && $*"; }

# ---------------------------------------------------------------------------------------------- one station's side
# (duo.sh runs these on this station, and on the other one over ssh)

code_hash() {   # everything both stations must have alike
  (cd "$REPO" && find build.sh duo.sh duo engine sidecar tools -type f ! -name '*.so' ! -name '*.pyc' ! -path '*/__pycache__/*' \
    ! -path 'duo/win/*' ! -path 'duo/sim/*' ! -path '*/tests/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
}
is_built() { [ "$(cat build/.duo-built 2> /dev/null)" = "$(code_hash)" ]; }
do_build() {
  is_built && return 0
  mkdir -p build
  { CPUS=${BUILD_CPUS:-} ./build.sh && CPUS=${BUILD_CPUS:-} duo/build.sh; } > build/build.log 2>&1 \
    || { tail -20 build/build.log; return 1; }
  code_hash > build/.duo-built
}
rdma_of() {     # rdma_of ADDRESS: "DEVICE PORT GID-INDEX INTERFACE ADDRESS" of the RoCE v2 port with this station's ADDRESS,
                # or of the local port that reaches the other station's ADDRESS (duo/rdmaaddr.py); nothing if none
  python3 -I "$REPO/duo/rdmaaddr.py" "$1"
}

direct_path() {   # whether the network card can read and write GPU memory directly (Data Direct); if not, says why
  local m5 r=${DUO_SYSROOT:-}                   # (DUO_SYSROOT: the tests' fake host)
  m5=$(readlink -f "$r/usr/lib/aarch64-linux-gnu/libmlx5.so.1" 2> /dev/null)
  [ -n "$m5" ] && grep -qa mlx5dv_get_data_direct_sysfs_path "$m5" || { echo "no rdma-core 54 or newer"; return 1; }
  grep -q 'config_acs=' "$r/proc/cmdline" || { echo "a PCI setting is missing from the kernel's command line"; return 1; }
}

station() {     # station LINK-ADDRESS PEER-ADDRESS [SECOND-CABLE'S TWO]: checks of the station this runs on: "ok ...", "note ...",
                # "warn ...", "PROBLEM ..." lines (duo/hostcheck.py full: the machine, the cable, the GPUs, the model data),
                # then "fact KEY VALUE" lines that check() compares between the two stations
  local link=$1 peer=$2 link2=${3:-} peer2=${4:-} busy=""
  command -v docker > /dev/null && docker image inspect "$IMG" > /dev/null 2>&1 && echo "ok the vLLM image $IMG is here" \
    || echo "PROBLEM docker cannot find the image $IMG (docker pull $IMG)"
  if docker inspect -f '{{.State.Running}}' $NAME 2> /dev/null | grep -q true; then
    echo "ok the engine is running"; busy=--engine-running
    local how; how=$(docker logs $NAME 2>&1 | dd_said)
    case "$how" in "Data Direct on all"*) echo "ok the engine's GPU memory crosses the cable by $how";;
      "WARNING MIXED"*) echo "warn the engine's GPU memory: $how";;
      "plain on all"*) echo "note the engine's GPU memory crosses the cable $how";; esac
  elif [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ]; then
    echo "PROBLEM the GPUs are in use ($(nvidia-smi --query-compute-apps=name --format=csv,noheader | sort -u | head -3 | tr '\n' ' '))"
    busy=--engine-running                        # (no read test of the drive while another program may use it)
  else
    echo "ok the GPUs are free"
  fi
  python3 -I "$REPO/duo/hostcheck.py" full --link "$link" --peer "$peer" ${link2:+--link2 "$link2" --peer2 "$peer2"} \
    --config "$REPO/config.env" --config "$REPO/config.local.env" $busy
  is_built && echo "ok built" || echo "note not built yet (or the code changed): up builds it"
  echo "fact role $ROLE"
  echo "fact vision $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; echo "${VISION:-1}"' 2> /dev/null)"
  echo "fact context $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; echo "${CONTEXT:-256K}"' 2> /dev/null)"
  echo "fact kv_format $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; echo "${KV_FORMAT:-fp8}"' 2> /dev/null)"
  echo "fact kv_draft $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; case "${CONTEXT:-}" in 1M|1m) d=bf16;; *) d=fp8;; esac; echo "${KV_DRAFT:-$d}"' 2> /dev/null)"   # (duo.env's default since 1.4: fp8, bf16 with CONTEXT=1M)
  # the KDA input projections' folder (K31_INPROJ_DIR, docs/inproj-file.md), as k31.sh resolves it: the environment's
  # or pair.env's value, else config.env's; unset (since 1.7): inproj/ beside the stripped model when it is there; empty
  # or 0: off. Both engines must load the same folder, or neither: check compares the manifests (fact inproj: a manifest,
  # off, absent: no folder at the default place, missing: none where one was named), and up turns the folder off on both
  # stations when only one of them has it (a missing folder never stops a start)
  local ipr ipw ipd ips
  ipr=$(K31_INPROJ_DIR_ENV="${K31_INPROJ_DIR-@unset@}" bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env
    v=$K31_INPROJ_DIR_ENV; [ "$v" = @unset@ ] && v=${K31_INPROJ_DIR-@unset@}
    if [ "$v" = @unset@ ]; then echo "default $(dirname "${MODEL:-/}")/inproj"; else echo "given $v"; fi' 2> /dev/null)
  ipw=${ipr%% *} ipd=${ipr#* }
  if [ "$ipw" = given ] && { [ -z "$ipd" ] || [ "$ipd" = 0 ]; }; then
    echo "ok the KDA input projections: the plain cast (K31_INPROJ_DIR off)"
    echo "fact inproj off"
  elif [ -f "$ipd/manifest.json" ] && ips=$(sha256sum "$ipd/manifest.json" 2> /dev/null | cut -c1-16) && [ -n "$ips" ]; then
    echo "ok the KDA input projections come from $ipd (manifest $ips)"
    echo "fact inproj $ips"
  elif [ "$ipw" = default ]; then
    echo "note no inproj/ beside the stripped model ($ipd): the KDA input projections' plain cast, as in 1.6. That folder brings answers closer to the official model at the same speed: hf download chronarion/Kimi-K3.1-Pro-derpk31pro --include \"inproj/*\" --local-dir $(dirname "$ipd")"
    echo "fact inproj absent"
  else
    echo "PROBLEM K31_INPROJ_DIR=$ipd: no readable manifest.json there. Put the folder there (the same on both stations), or set K31_INPROJ_DIR=0 for the plain cast"
    echo "fact inproj missing"
  fi
  echo "code $(code_hash)"
  echo "image $(docker image inspect -f '{{.Id}}' "$IMG" 2> /dev/null | cut -c8-19)"
}

engine() {      # engine up|down ROLE LINK PEER-LINK [SECOND-CABLE]: this station's engine (k31.sh with the pair's settings)
  local what=$1 role=$2 link=${3:-} peer=${4:-} link2=${5:-} r
  export NAME BAND_SEG=/dev/shm/$NAME-band
  if [ "$what" = down ]; then engine/k31.sh down; return; fi
  mkdir -p "$STATE/logs"
  local dev port gid nd
  read -r dev port gid nd _ <<< "$(rdma_of "$link")"
  [ -n "$gid" ] || die "no RDMA (RoCE v2) port here has the address $link"
  export K31_LS=$role K31_DUO_DEV=${K31_DUO_DEV:-$dev} K31_LS_VSPLIT_DEV=${K31_LS_VSPLIT_DEV:-$dev} K31_DUO_GID=${K31_DUO_GID:-$gid}
  local found="the cable: $link on $nd (RDMA device $K31_DUO_DEV, port $port, RoCE v2 GID index $K31_DUO_GID)"
  if [ -z "${K31_LS_DD:-}" ]; then direct_path > /dev/null && export K31_LS_DD=1 || export K31_LS_DD=0; fi
  if [ -n "$link2" ]; then
    read -r dev port gid nd _ <<< "$(rdma_of "$link2")"
    [ -n "$gid" ] || die "no RDMA (RoCE v2) port here has the second cable's address $link2"
    export K31_LS_DEV2=${K31_LS_DEV2:-$dev} K31_LS_GID2=${K31_LS_GID2:-$gid}
    found="$found; the second cable: $link2 on $nd (RDMA device $K31_LS_DEV2, GID index $K31_LS_GID2)"
  fi
  # the quick machine checks (files only, well under a second): their warnings go to the start's log and to
  # state/logs/hostcheck.txt, which up shows
  { echo "$found"
    python3 -I "$REPO/duo/hostcheck.py" quick --link "$link" ${link2:+--link2 "$link2"} --config "$REPO/config.env" \
      --config "$REPO/config.local.env" | grep -v '^fact '; } > "$STATE/logs/hostcheck.txt" 2>&1
  export K31_LS_PEER=$([ "$role" = B ] && echo "$link" || echo "$peer"):$MEET_PORT
  export K31_RANK=${K31_RANK:-/rank/rank-pass1-own-$role.json} K31_DUO_CTL=$link:$CTL_PORT HOST=$link PORT=$ENGINE_PORT
  echo starting > "$STATE/logs/engine.state"
  if { sed 's/^/[duo] /' "$STATE/logs/hostcheck.txt"; engine/k31.sh up "$PROFILE"; } > "$STATE/logs/engine-up.log" 2>&1; then echo up > "$STATE/logs/engine.state"; return 0; fi
  echo failed > "$STATE/logs/engine.state"
  return 1
}

# ---------------------------------------------------------------------------------------------- both
need_pair() {
  [ -n "$OTHER" ] && [ -n "$LINK_HERE" ] && [ -n "$LINK_OTHER" ] || die "set OTHER, LINK_HERE and LINK_OTHER in pair.env (copy pair.example.env)"
  case "$ROLE" in A|B) ;; *) die "ROLE=$ROLE in pair.env: A or B";; esac
  case "$ALONE" in both|here|other) ;; *) die "ALONE=$ALONE in pair.env: both, here or other";; esac
}
fact_of() { echo "$1" | awk -v k="$2" '$1 == "fact" && $2 == k {print $3; exit}'; }   # fact_of LINES KEY
check() {       # every check, on both stations at once, then the two compared; CODE=0 skips the comparison of the code
  need_pair
  local a b bad=0 l t0 t1 tb fa fb
  $SSH "$OTHER" true 2> /dev/null || die "cannot reach the other station: \`$SSH $OTHER\` must work without a password"
  there "test -f duo.sh" 2> /dev/null || { [ "${CODE:-1}" = 0 ] && return 0; die "the code is not on the other station yet (./duo.sh sync)"; }
  mkdir -p "$STATE"
  station "$LINK_HERE" "$LINK_OTHER" "$LINK2_HERE" "$LINK2_OTHER" > "$STATE/.check-here" 2>&1 & local p=$!
  b=$(there "ROLE=$(other_role)${CONTEXT:+ CONTEXT=$(printf %q "$CONTEXT")}${K31_INPROJ_DIR+ K31_INPROJ_DIR=$(printf %q "$K31_INPROJ_DIR")} ./duo.sh _station $LINK_OTHER $LINK_HERE $LINK2_OTHER $LINK2_HERE" 2>&1)   # (pair.env's CONTEXT and K31_INPROJ_DIR: the other's checks too, as its engine gets them)
  wait $p; a=$(cat "$STATE/.check-here"); rm -f "$STATE/.check-here"
  for l in "this station:$a" "the other station:$b"; do
    echo "${l%%:*}"
    echo "${l#*:}" | grep -vE '^(code|image|fact) ' | sed -e 's/^/  /'
    echo "${l#*:}" | grep -q '^PROBLEM' && bad=1
  done
  echo "both"
  [ "$(echo "$a" | grep '^image ')" = "$(echo "$b" | grep '^image ')" ] || { echo "  PROBLEM the two stations have different vLLM images: pull the same one on both"; bad=1; }
  if [ "${CODE:-1}" = 1 ] && [ "$(echo "$a" | grep '^code ')" != "$(echo "$b" | grep '^code ')" ]; then
    echo "  note the code differs between the stations: up copies this station's to the other"
  fi
  fa=$(fact_of "$a" driver) fb=$(fact_of "$b" driver)
  [ -n "$fa" ] && [ -n "$fb" ] && [ "$fa" != "$fb" ] && echo "  warn the stations run different NVIDIA drivers ($fa here, $fb there): both must compute the same bits; install the same driver on both"
  fa=$(fact_of "$a" dd) fb=$(fact_of "$b" dd)
  [ -n "$fa" ] && [ -n "$fb" ] && [ "$fa" != "$fb" ] && echo "  note only one station has Data Direct ($fa here, $fb there): the cable runs at the pace of the one without it"
  fa=$(fact_of "$a" vision) fb=$(fact_of "$b" vision)
  if [ -z "${VISION:-}" ] && [ -n "$fa" ] && [ -n "$fb" ] && [ "$fa" != "$fb" ]; then
    echo "  PROBLEM VISION differs between the stations' config.env ($fa here, $fb there): both engines must run the same. Set VISION in pair.env instead (duo.sh gives both the same)"; bad=1
  fi
  for _v in context:CONTEXT kv_format:KV_FORMAT kv_draft:KV_DRAFT; do
    fa=$(fact_of "$a" ${_v%%:*}) fb=$(fact_of "$b" ${_v%%:*})
    _n=${_v#*:}
    if [ -z "${!_n:-}" ] && [ -n "$fa" ] && [ -n "$fb" ] && [ "$fa" != "$fb" ]; then
      echo "  PROBLEM $_n differs between the stations' config.env ($fa here, $fb there): both engines must run the same. Set $_n in pair.env instead (duo.sh gives both the same)"; bad=1
    fi
  done
  fa=$(fact_of "$a" inproj) fb=$(fact_of "$b" inproj)
  INPROJ_ONE=""                                  # (set: up turns the folder off on both stations)
  case "$fa:$fb" in
    *missing*|:*|*:) ;;                          # (that station's own PROBLEM, or no fact)
    off:off|off:absent|absent:off|absent:absent) ;;   # (neither station: the plain cast on both, each one's line says why)
    off:*|absent:*)
      INPROJ_ONE=1
      echo "  warn the KDA input projections' folder is on the other station only (manifest $fb there, $fa here): both engines run the plain cast until both stations have it (./duo.sh sync --data copies a Hugging Face download's whole folder)" ;;
    *:off|*:absent)
      INPROJ_ONE=1
      echo "  warn the KDA input projections' folder is on this station only (manifest $fa here, $fb there): both engines run the plain cast until both stations have it (./duo.sh sync --data copies a Hugging Face download's whole folder)" ;;
    *) [ "$fa" = "$fb" ] || {
         echo "  PROBLEM the stations would load different KDA input projections (K31_INPROJ_DIR's manifest: $fa here, $fb there): both engines must load the same folder, or neither"; bad=1; } ;;
  esac
  fa=$(fact_of "$a" cable_mtu) fb=$(fact_of "$b" cable_mtu)
  [ -n "$fa" ] && [ -n "$fb" ] && [ "$fa" != "$fb" ] && echo "  warn the cable's two ends have different MTUs ($fa here, $fb there): set 9000 on both"
  # (a station whose record store holds only part of the experts must not serve alone; ALONE says which may)
  fa=$(fact_of "$a" store_whole) fb=$(fact_of "$b" store_whole)
  if [ -n "$fa" ] && [ -n "$fb" ]; then
    local fit=""
    case "$fa$fb" in yesyes) fit="";; yesno) fit=here;; noyes) fit=other;; *) fit=none;; esac
    if [ "$fit" = none ]; then
      echo "  PROBLEM neither station's record store holds every expert: if one station stopped, the other could not go on alone. Copy the whole store to one of them (./duo.sh sync --data)"; bad=1
    elif [ -n "$fit" ] && [ "$ALONE" != "$fit" ]; then
      echo "  PROBLEM ALONE=$ALONE in pair.env lets a station go on alone whose record store holds only part of the experts; set ALONE=$fit (the station with the whole store: $([ $fit = here ] && echo this one || echo the other one))"; bad=1
    elif [ -n "$fit" ]; then
      echo "  ok ALONE=$ALONE: only the station with the whole record store goes on alone"
    fi
  fi
  t0=$(date +%s.%N); tb=$(there "date +%s.%N" 2> /dev/null); t1=$(date +%s.%N)
  if [ -n "$tb" ]; then
    l=$(awk -v a="$t0" -v b="$tb" -v c="$t1" 'BEGIN { d = b - (a + c) / 2; if (d < 0) d = -d; printf "%.1f", d }')
    awk -v d="$l" 'BEGIN { exit !(d > 1.0) }' && echo "  warn the two stations' clocks are $l s apart: their logs will not line up (enable NTP on both: sudo timedatectl set-ntp true)"
  fi
  return $bad
}
sync() {
  need_pair
  local d=$(printf %q "$OTHER_DIR")
  say "copying the code to $OTHER:$OTHER_DIR and building on both stations (a few minutes the first time)"
  # (a folder that is neither new, empty nor ours is left alone: files in it that are not in the code would be deleted)
  $SSH "$OTHER" "[ -f $d/duo.sh ] || [ -z \"\$(ls -A $d 2> /dev/null)\" ]" \
    || die "$OTHER:$OTHER_DIR cannot be reached, or it holds something else: set OTHER_DIR in pair.env to a folder of its own"
  $SSH "$OTHER" "mkdir -p $d" || die "cannot make $OTHER_DIR on the other station"
  rsync -a --delete -e "$SSH" --exclude='/engine/band/*.so' --exclude='__pycache__/' duo engine sidecar tools third_party docs \
    "$OTHER:$OTHER_DIR/" && rsync -a -e "$SSH" duo.sh build.sh *.example.env *.md LICENSE NOTICE "$OTHER:$OTHER_DIR/" || die "rsync failed"
  # one config: this station's config.env goes to the other station when that one has none; one it has is never
  # replaced (settings for one station only go into its config.local.env)
  if [ -f config.env ]; then
    if there "test -f config.env" 2> /dev/null; then
      [ "$(there "cat config.env" 2> /dev/null)" = "$(cat config.env)" ] \
        || say "the other station keeps its own config.env (it differs from this one's)"
    else
      rsync -a -e "$SSH" config.env "$OTHER:$OTHER_DIR/" || die "could not copy config.env to the other station"
      say "copied config.env to the other station: the same paths there (a config.local.env there can change them)"
    fi
  fi
  there "./duo.sh _build" > "$STATE/build-other.log" 2>&1 & local p=$!
  do_build || { kill $p 2> /dev/null; die "the build failed here (build/build.log)"; }
  wait $p || { tail -20 "$STATE/build-other.log"; die "the build failed on the other station"; }
  say "both stations have the same code, built"
  fill_caches
}
state_dir() {   # this station's STATE folder (config.env's, or ./state), as a full path
  bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; s=${STATE:-./state}
           case "$s" in /*) ;; *) s="$PWD/${s#./}";; esac; echo "$s"' 2> /dev/null
}
fill_caches() { # the GPU programs a first start compiles (DeepGEMM's, Triton's, FlashInfer's, PyTorch extensions) are the
                # same on both stations (the same image and GPU; their caches are keyed by the programs' contents): a
                # station whose cache of one kind is empty gets the other's, so only one first start ever compiles them.
                # (vLLM's own compile cache stays apart: it is not keyed by the station's role.)
  local sh so d a b
  sh=$(state_dir) so=$(there "$(declare -f state_dir); state_dir" 2> /dev/null)
  [ -n "$sh" ] && [ -n "$so" ] || return 0
  for d in vllm/deep_gemm/cache triton flashinfer torch_ext; do
    a=$(find "$sh/$d" -type f 2> /dev/null | head -1 | wc -l)
    b=$(there "find $(printf %q "$so/$d") -type f 2> /dev/null | head -1 | wc -l" 2> /dev/null)
    if [ "$a" = 1 ] && [ "$b" = 0 ]; then
      $SSH "$OTHER" "mkdir -p $(printf %q "$so/$d")" 2> /dev/null && rsync -a -e "$SSH" "$sh/$d/" "$OTHER:$so/$d/" 2> /dev/null \
        && say "the other station got this one's compiled GPU programs ($d)" || say "note could not copy the compiled GPU programs ($d) to the other station: its first start compiles them"
    elif [ "$a" = 0 ] && [ "$b" = 1 ]; then
      mkdir -p "$sh/$d" 2> /dev/null && rsync -a -e "$SSH" "$OTHER:$so/$d/" "$sh/$d/" 2> /dev/null \
        && say "this station got the other one's compiled GPU programs ($d)" || say "note could not copy the other station's compiled GPU programs ($d): this station's first start compiles them"
    fi
  done
}
cable_ssh() {    # the ssh command for the cable's addresses: OTHER's (or $1's) user, port, keys and host key (ssh -G), no host
  local target=${1:-$OTHER} g u p a k="" f
  g=$(ssh -G "$target" 2> /dev/null)
  u=$(awk '$1 == "user" {print $2; exit}' <<< "$g"); p=$(awk '$1 == "port" {print $2; exit}' <<< "$g")
  a=$(awk '$1 == "hostkeyalias" {print $2; exit}' <<< "$g"); [ -n "$a" ] || a=$(awk '$1 == "hostname" {print $2; exit}' <<< "$g")
  for f in $(awk '$1 == "identityfile" {print $2}' <<< "$g"); do f=${f/#\~/$HOME}; [ -f "$f" ] && k="$k -i $f"; done
  echo "ssh -o BatchMode=yes -o ConnectTimeout=8 -o Compression=no -o Ciphers=aes128-gcm@openssh.com,aes256-gcm@openssh.com,chacha20-poly1305@openssh.com${a:+ -o HostKeyAlias=$a}${p:+ -p $p}${u:+ -l $u}$k"
}
cfg_paths() {   # the model paths that config.env (and config.local.env) set, as NAME=VALUE lines
  bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env
           for k in MODEL HI2_DIR DRAFT MEANS_DIR; do echo "$k=${!k:-}"; done' 2> /dev/null
}
sync_data() {   # sync_data [--pull] [--dry-run]: the model data to the other station over the cable (duo/datasync.py)
  need_pair
  local pull="" dry="" x k here other cs addr="" pairs=() man="" from to sm sh dm dh
  for x in "$@"; do case "$x" in --pull) pull=--pull;; --dry-run) dry=--dry-run;; *) die "sync --data [--pull] [--dry-run]";; esac; done
  [ -f config.env ] || die "no config.env here (copy config.example.env and set the paths)"
  there "true" 2> /dev/null || die "cannot reach the other station: \`$SSH $OTHER\` must work without a password"
  if ! there "test -f config.env" 2> /dev/null; then          # (the same paths there, as sync would copy)
    say "the other station has no config.env: this one's goes there (the same paths)"
    [ -n "$dry" ] || { $SSH "$OTHER" "mkdir -p $(printf %q "$OTHER_DIR")" && rsync -a -e "$SSH" config.env "$OTHER:$OTHER_DIR/"; } \
      || die "could not copy config.env"
  fi
  here=$(cfg_paths) other=$(there "$(declare -f cfg_paths); cfg_paths" 2> /dev/null)
  [ -n "$other" ] && grep -q '^MODEL=.' <<< "$other" || other=$here
  if [ -n "$pull" ]; then from=$other to=$here; else from=$here to=$other; fi
  val() { grep "^$1=" <<< "$2" | cut -d= -f2-; }
  sm=$(val MODEL "$from") sh=$(val HI2_DIR "$from") dm=$(val MODEL "$to") dh=$(val HI2_DIR "$to")
  # (the sending side's record store must hold every expert: a store of one half would make a half store there)
  x='import sys; sys.path.insert(0, sys.argv[1]); import hostcheck as h; l, f, n = h.store_fraction(sys.argv[2]); print(l, n)'
  if [ -n "$pull" ]; then x=$(there "python3 -I -c $(printf %q "$x") duo $(printf %q "$sh")" 2> /dev/null)
  else x=$(python3 -I -c "$x" "$REPO/duo" "$sh"); fi
  [ "$x" = "92 0" ] || die "the sending station's record store ($sh) is not whole (layers, files with holes: ${x:-unknown}): copy from the station that holds every expert (--pull takes the data from the other station)"
  # a Hugging Face download (stripped/ and store/ beside MANIFEST.sha256): its whole folder, then every sum checked
  if [ "$(dirname "$sm")" = "$(dirname "$sh")" ] && [ "$(dirname "$dm")" = "$(dirname "$dh")" ] \
     && [ "$(basename "$sm")" = "$(basename "$dm")" ] && [ "$(basename "$sh")" = "$(basename "$dh")" ] \
     && if [ -n "$pull" ]; then there "test -f $(printf %q "$(dirname "$sm")/MANIFEST.sha256")" 2> /dev/null
        else [ -f "$(dirname "$sm")/MANIFEST.sha256" ]; fi; then
    man="$(dirname "$sm")=$(dirname "$dm")"
    pairs+=(--pair "$man")
  else
    pairs+=(--pair "$sm=$dm" --pair "$sh=$dh")
  fi
  for k in DRAFT MEANS_DIR; do
    [ -n "$(val $k "$from")" ] && [ -n "$(val $k "$to")" ] && pairs+=(--pair "$(val $k "$from")=$(val $k "$to")") \
      || say "note $k is not set on both stations: not copied"
  done
  cs=$(cable_ssh)
  for x in "$LINK_OTHER" "$LINK2_OTHER"; do
    [ -n "$x" ] || continue
    if $cs "$x" true 2> /dev/null; then addr="$addr --addr $x"
    else say "note ssh over the cable to $x does not work (it uses $OTHER's user, key and host key): not used"; fi
  done
  if [ -z "$addr" ]; then
    say "warn ssh over the cable does not work: copying over the ordinary network to $OTHER instead, much slower"
    cs=$SSH addr="--addr $OTHER"
  fi
  # shellcheck disable=SC2086
  python3 -I "$REPO/duo/datasync.py" --ssh "$cs" $addr --other "$SSH $OTHER" "${pairs[@]}" ${man:+--manifest "$man"} \
    --streams "${SYNC_STREAMS:-8}" $pull $dry
}
net() {         # net [--apply]: the cable's setup on both stations as commands (duo/netplan.py), and Data Direct's one-time
                # steps where it is missing; --apply runs the commands, after asking (Data Direct's never: they need a reboot)
  need_pair
  local apply="" x here other ans
  case "${1:-}" in "") ;; --apply) apply=1;; *) die "net [--apply]";; esac
  there "test -f duo/netplan.py" 2> /dev/null || die "the code is not on the other station yet: ./duo.sh sync first"
  here=$(python3 -I "$REPO/duo/netplan.py" --link "$LINK_HERE" --peer "$LINK_OTHER" ${LINK2_HERE:+--link2 "$LINK2_HERE" --peer2 "$LINK2_OTHER"})
  other=$(there "python3 -I duo/netplan.py --link $LINK_OTHER --peer $LINK_HERE ${LINK2_OTHER:+--link2 $LINK2_OTHER --peer2 $LINK2_HERE}" 2>&1)
  for x in "this station:$here" "the other station:$other"; do
    echo "${x%%:*}"
    echo "${x#*:}" | sed -n -e 's/^say /  /p' -e 's/^run /  sudo /p'
  done
  echo "Data Direct (the network card reaching GPU memory directly; never changed by duo.sh: it needs a reboot)"
  python3 -I "$REPO/duo/hostcheck.py" quick --skip cable,gpus,host,data | grep -v '^fact ' | sed 's/^/  this station: /'
  there "python3 -I duo/hostcheck.py quick --skip cable,gpus,host,data" 2> /dev/null | grep -v '^fact ' | sed 's/^/  the other station: /'
  if [ -z "$apply" ]; then
    grep -q '^run ' <<< "$here"$'\n'"$other" && say "nothing was changed: ./duo.sh net --apply runs the commands above with sudo, after asking"
    return 0
  fi
  grep -q '^say PROBLEM' <<< "$here"$'\n'"$other" && die "fix the PROBLEM lines first"
  grep -q '^run ' <<< "$here"$'\n'"$other" || { say "nothing to change"; return 0; }
  read -r -p "Run the commands above with sudo, on both stations? [y/N] " ans
  case "$ans" in y|Y|yes) ;; *) die "nothing changed";; esac
  while read -r x; do [ -n "$x" ] && { eval "sudo $x" || die "failed on this station: sudo $x"; }; done < <(sed -n 's/^run //p' <<< "$here")
  while read -r x; do [ -n "$x" ] && { there "sudo -n $x" || die "failed on the other station (sudo there needs a password? run the commands there by hand): sudo $x"; }; done < <(sed -n 's/^run //p' <<< "$other")
  say "done: ./duo.sh check tests the cable"
}
same_code() {
  is_built && [ "$(there "./duo.sh _code" 2> /dev/null)" = "$(code_hash) built" ]
}
service_url() { echo "http://$([ "$SERVE_HOST" = 0.0.0.0 ] && echo 127.0.0.1 || echo "$SERVE_HOST"):$SERVE_PORT"; }
ok_url() { [ "$(curl -s -m 4 -o /dev/null -w '%{http_code}' "$1")" = 200 ]; }

up() {
  need_pair
  mkdir -p "$STATE/logs"
  ok_url "$(service_url)/duo/health" && die "already running ($(service_url)); ./duo.sh status"
  if ! CODE=0 check > "$STATE/check.log" 2>&1; then cat "$STATE/check.log"; die "fix the lines marked PROBLEM first"; fi
  same_code || sync
  check > "$STATE/check.log" 2>&1 || { cat "$STATE/check.log"; die "fix the lines marked PROBLEM first"; }
  warnings "$STATE/check.log"
  # the KDA input projections' folder on one station only (check's warn line): the plain cast on both, as their
  # handshake needs; K31_INPROJ_DIR=0 reaches both engines (exported: the other station's start takes the K31_ settings)
  if [ -n "${INPROJ_ONE:-}" ]; then export K31_INPROJ_DIR=0; fi
  local t0 p="" a="" b="" t st
  t0=$(date +%s)
  local ha="http://$LINK_HERE:$ENGINE_PORT/health" hb="http://$LINK_OTHER:$ENGINE_PORT/health"
  if ok_url $ha && ok_url $hb; then
    a=1 b=1                                      # (both engines run already: only the service is missing)
  else
    say "starting both engines (10 to 15 minutes: each reads about 550 GB into memory)"
    # engine settings in this environment go to both engines (they must run the same); the other station's start goes
    # on after this connection ends
    local fwd="" kv
    while IFS= read -r kv; do fwd="$fwd $(printf %q "$kv")"; done < <(env | grep -E '^(K31_[A-Z0-9_]+|PROFILE|CPUS|MAX_SEQS|MAXLEN|DRAFTS|KV_BYTES)=' \
      | grep -vE '^K31_(DUO_DEV|DUO_GID|LS_DEV2|LS_GID2|LS_VSPLIT_DEV)=')     # (each station's own RDMA port: found there)
    while IFS= read -r kv; do fwd="$fwd $(printf %q "$kv")"; done < <(env | grep -E '^(VISION|VISION_GB|VISION_IMAGES|VISION_PATCHES|CONTEXT|KV_FORMAT|KV_DRAFT|SHELF_GB)=')
    # (braces: in "cd DIR && CMD &" the shell forks for the whole list, and that fork keeps the ssh session's output
    #  open until the engine's start ends; the other station's start then waited for this one, which waited for ssh)
    there "{ nohup setsid env$fwd ./duo.sh _engine up $(other_role) $LINK_OTHER $LINK_HERE $LINK2_OTHER > /dev/null 2>&1 < /dev/null & } ; sleep 1; echo started" \
      > /dev/null || die "cannot start the other station's engine"
    "$REPO/duo.sh" _engine up "$ROLE" "$LINK_HERE" "$LINK_OTHER" "$LINK2_HERE" & p=$!
  fi
  while [ -z "$a" ] || [ -z "$b" ]; do
    sleep 5
    t=$(( $(date +%s) - t0 ))
    [ -n "$a" ] || { ok_url $ha && { a=1; say "  this station's engine is up ($t s)"; }; }
    [ -n "$b" ] || { ok_url $hb && { b=1; say "  the other station's engine is up ($t s)"; }; }
    if [ -z "$a" ] && ! kill -0 $p 2> /dev/null && ! ok_url $ha; then
      tail -15 "$STATE/logs/engine-up.log"; down > /dev/null 2>&1
      die "this station's engine did not start (state/logs/engine-up.log)"
    fi
    if [ -z "$b" ] && [ $((t % 20)) -lt 5 ] && [ "$(there "cat state/logs/engine.state" 2> /dev/null)" = failed ]; then
      st=$(there "tail -15 state/logs/engine-up.log" 2> /dev/null); down > /dev/null 2>&1
      echo "$st"; die "the other station's engine did not start (state/logs/engine-up.log there)"
    fi
    [ $t -lt 3600 ] || { down > /dev/null 2>&1; die "not up after an hour (state/logs/engine-up.log on both stations)"; }
    [ $((t % 120)) -lt 5 ] && [ $t -gt 60 ] && say "  $((t / 60)) minutes ..."
  done
  [ -n "$p" ] && wait $p 2> /dev/null
  front_up || die "the service did not start (./duo.sh logs service)"
  local t1; t1=$(date +%s)
  say "both engines are up; a few requests of the service's own now (the first time they compile GPU code for up to 15 minutes)"
  while [ $(( $(date +%s) - t1 )) -lt 1800 ]; do
    curl -s -m 4 "$(service_url)/duo/health" 2> /dev/null | grep -q '"ready": true' && {
      say "ready on $(service_url) after $(( ($(date +%s) - t0) / 60 )) min"; paths; shelves; return 0; }
    sleep 3
  done
  status
  die "the engines are up but not serving yet (./duo.sh logs service)"
}
warnings() {    # warnings FILE: the warn and note lines of a check's output, under their station's name
  awk '/^[a-z]/ && !/^  / {h = $0; next} /^  (warn|note) / {if (h != "") {print h; h = ""} print}' "$1"
}
dd_said() {     # dd_said < ENGINE-LOG: the engine's last line on how it registered its GPU memory for the cable, in plain
                # words: Data Direct on all N regions, plain on all N, or (never allowed: separate ordering domains) mixed
  local l n m
  l=$(grep -a 'GPU memory: K31_LS_DD=' | tail -1 | sed 's/^.*GPU memory: //')
  [ -n "$l" ] || { echo "not said yet"; return; }
  read -r n m <<< "$(sed -n 's/.* \([0-9][0-9]*\) region(s) through Data Direct, \([0-9][0-9]*\) plain dma-buf.*/\1 \2/p' <<< "$l")"
  if [ -z "$n" ] || [ -z "$m" ]; then echo "$l"
  elif [ "$n" = 0 ] && [ "$m" = 0 ]; then echo "no region registered yet"
  elif [ "$m" = 0 ]; then echo "Data Direct on all $n regions"
  elif [ "$n" = 0 ]; then echo "plain on all $m regions (through the CPU's PCIe link, about half the cable's speed; docs/operations.md, \"The direct path\")"
  else echo "WARNING MIXED: $n regions through Data Direct and $m plain; a station must use one path for all of them (the two are ordered apart): restart it with K31_LS_DD=0 and report this line: $l"
  fi
}
paths() {       # which path each engine took for its GPU memory (the engines' logs)
  say "  this station's engine:  $(docker logs $NAME 2>&1 | dd_said)"
  say "  the other station's:    $(there "docker logs $NAME 2>&1 | grep -a 'GPU memory: K31_LS_DD=' | tail -1" 2> /dev/null | dd_said)"
}
shelves() {     # the lo2 shelf: what each station's got (the engines' own lines; each station sizes its own)
  if [ -z "${SHELF_GB:-}" ]; then              # (not given: on by default, but for CONTEXT=1M and 16,384-row pieces)
    case "${CONTEXT:-}" in 1M|1m) return 0 ;; esac
    [ "${K31_PROMPT_PIECE:-8192}" = 8192 ] || return 0
  elif [ "$SHELF_GB" = 0 ]; then
    return 0
  fi
  local re='K31 lo2 shelf: [0-9,]+ records|K31 lo2 shelf: [0-9.]+ GiB of |K31 lo2 shelf: none of |K31_SHELF: '
  say "  lo2 shelf, this station:  $(docker logs $NAME 2>&1 | grep -aE "$re" | tail -1 | sed 's/^.*K31 //' | cut -c1-200)"
  say "  lo2 shelf, the other one: $(there "docker logs $NAME 2>&1 | grep -aE '$re' | tail -1" 2> /dev/null | sed 's/^.*K31 //' | cut -c1-200)"
}
front_up() {
  local homes
  case "$ALONE" in both) homes=AB;; here) homes=$ROLE;; other) homes=$(other_role);; esac
  local ua="http://$LINK_HERE" ub="http://$LINK_OTHER"
  [ "$ROLE" = B ] && { ua="http://$LINK_OTHER"; ub="http://$LINK_HERE"; }
  docker rm -f $NAME-front > /dev/null 2>&1
  docker run -d --name $NAME-front --restart on-failure:20 --network host --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp ${FRONT_CPUS:+--cpuset-cpus $FRONT_CPUS} ${DUO_TEST_SKEW:+-e DUO_TEST_SKEW=$DUO_TEST_SKEW} \
    ${DUO_IMAGE_MAX_MB:+-e DUO_IMAGE_MAX_MB=$DUO_IMAGE_MAX_MB} ${DUO_IMAGE_FETCH_S:+-e DUO_IMAGE_FETCH_S=$DUO_IMAGE_FETCH_S} \
    -v "$REPO/duo:/duo-src:ro" --entrypoint python3 $IMG -u -I /duo-src/front.py \
    --host "$SERVE_HOST" --port "$SERVE_PORT" --a "$ua:$ENGINE_PORT" --b "$ub:$ENGINE_PORT" --a-ctl "$ua:$CTL_PORT" \
    --b-ctl "$ub:$CTL_PORT" --max "${MAX_SEQS:-8}" --homes "$homes" --warm > /dev/null
}
down() {
  docker rm -f $NAME-front > /dev/null 2>&1
  engine down "$ROLE" & local p=$!
  [ -n "$OTHER" ] && there "./duo.sh _engine down $(other_role)"
  wait $p
  say "stopped"
}
status() {
  local h
  h=$(curl -s -m 5 "$(service_url)/duo/health" 2> /dev/null)
  if [ -z "$h" ]; then
    say "not serving (nothing answers on $(service_url))"
    h=$(docker inspect -f '{{.State.Status}}' $NAME 2> /dev/null | tail -1); say "  this station's engine: ${h:-not started}"
    [ -n "$OTHER" ] && { h=$(there "docker inspect -f '{{.State.Status}}' $NAME" 2> /dev/null | tail -1); say "  the other station's:   ${h:-not started}"; }
    return 1
  fi
  ROLE=$ROLE URL=$(service_url) python3 -I "$REPO/duo/status.py" <<< "$h"
  paths
}
logs() {
  local n=${2:-60}
  case "${1:-}" in
    here) docker logs --tail "$n" $NAME 2>&1;;
    other) there "docker logs --tail $n $NAME 2>&1";;
    service) docker logs --tail "$n" $NAME-front 2>&1;;
    *) die "logs here|other|service [LINES]";;
  esac
}

# ---------------------------------------------------------------------------------------------- full mesh (N >= 3)
# Pure Bash 3.2+ helpers (no associative arrays): active only when STATIONS has >= 3 roles; N = 2 runs above untouched.

mesh_roles() { echo "${STATIONS//,/ }"; }
rank_of() {
  case "$1" in
    A) echo 0;; B) echo 1;; C) echo 2;; D) echo 3;;
    E) echo 4;; F) echo 5;; G) echo 6;; H) echo 7;;
    *) return 1;;
  esac
}
ssh_of() { local _v="SSH_$1"; echo "${!_v:-}"; }
dir_of() { local _v="DIR_$1"; echo "${!_v:-}"; }
link_of() { local _v="LINK_${1}_${2}"; echo "${!_v:-}"; }
host_ip_of() {
  local r=$1 p
  if [ "$r" != "$ROLE" ]; then
    link_of "$r" "$ROLE"
    return
  fi
  for p in $(mesh_roles); do
    [ "$p" = "$ROLE" ] && continue
    link_of "$ROLE" "$p"
    return
  done
}
edge_port() {
  local r1 r2
  r1=$(rank_of "$1") || return 1
  r2=$(rank_of "$2") || return 1
  if [ "$r1" -lt "$r2" ]; then echo $((MEET_PORT + r1)); else echo $((MEET_PORT + r2)); fi
}
on_role() {
  local r=$1; shift
  if [ "$r" = "$ROLE" ]; then
    bash -c "$*"
  else
    local h d
    h=$(ssh_of "$r") d=$(dir_of "$r")
    $SSH "$h" "cd $(printf %q "$d") && $*"
  fi
}
parse_alone_mesh() { # canonical comma-separated station list from ALONE (all, here, A,B,C, or AB)
  local raw=${ALONE:-} tokens="" r ch i valid out="" seen=" "
  case "$raw" in
    all)
      for r in $(mesh_roles); do out="${out:+$out,}$r"; done
      echo "$out"; return 0;;
    here)
      echo "$ROLE"; return 0;;
    "")
      die "ALONE is empty: expected all, here, or stations from ($STATIONS)";;
  esac
  case "$raw" in
    *,*)
      case ",${raw// /}," in *,,*) die "ALONE=$ALONE: empty entry";; esac
      tokens=${raw//,/ } ;;
    *)
      i=0
      while [ "$i" -lt "${#raw}" ]; do
        tokens="$tokens ${raw:$i:1}"
        i=$((i + 1))
      done ;;
  esac
  for ch in $tokens; do
    valid=0
    for r in $(mesh_roles); do [ "$r" = "$ch" ] && valid=1; done
    [ "$valid" = 1 ] || die "ALONE=$ALONE: station '$ch' is not in STATIONS ($STATIONS)"
    case "$seen" in *" $ch "*) ;; *) seen="$seen$ch ";; esac
  done
  for r in $(mesh_roles); do
    case "$seen" in *" $r "*) out="${out:+$out,}$r";; esac
  done
  [ -n "$out" ] || die "ALONE=$ALONE: must name at least one station"
  echo "$out"
}
need_mesh() {
  local roles n=0 prev=-1 r rk has_role=0 u v
  roles=$(mesh_roles)
  for r in $roles; do
    rk=$(rank_of "$r") || die "STATIONS=$STATIONS: invalid role '$r' (expected A..H)"
    [ "$rk" -gt "$prev" ] || die "STATIONS=$STATIONS: roles must be distinct and strictly ascending (A..H)"
    prev=$rk
    n=$((n + 1))
    [ "$r" = "$ROLE" ] && has_role=1
  done
  [ "$n" -ge 2 ] && [ "$n" -le 8 ] || die "STATIONS=$STATIONS: expected 2..8 stations (A..H)"
  [ "$has_role" = 1 ] || die "ROLE=$ROLE is not in STATIONS ($STATIONS)"
  for r in $roles; do
    if [ "$r" != "$ROLE" ]; then
      [ -n "$(ssh_of "$r")" ] || die "set SSH_$r in trio.env (or CLUSTER_ENV)"
      [ -n "$(dir_of "$r")" ] || die "set DIR_$r in trio.env (or CLUSTER_ENV)"
    fi
  done
  for u in $roles; do
    for v in $roles; do
      [ "$u" = "$v" ] && continue
      [ -n "$(link_of "$u" "$v")" ] || die "set LINK_${u}_${v} in trio.env (or CLUSTER_ENV)"
    done
  done
  parse_alone_mesh > /dev/null
}
mesh_remotes() {
  local r out=""
  for r in $(mesh_roles); do
    [ "$r" = "$ROLE" ] && continue
    out="${out:+$out }$r"
  done
  echo "$out"
}
mesh_edge_flags() { # mesh_edge_flags ROLE: prints " --edge P:LOCAL:PEER ..." for hostcheck/netplan
  local r=$1 p out=""
  for p in $(mesh_roles); do
    [ "$p" = "$r" ] && continue
    out="$out --edge $p:$(link_of "$r" "$p"):$(link_of "$p" "$r")"
  done
  echo "$out"
}
mesh_engine_edge_flags() { # mesh_engine_edge_flags ROLE: prints " --edge P:LOCAL:PEER:ACCEPTER:PORT ..."
  local r=$1 p rk pk loc peer acc ep out=""
  rk=$(rank_of "$r") || return 1
  for p in $(mesh_roles); do
    [ "$p" = "$r" ] && continue
    pk=$(rank_of "$p") || return 1
    loc=$(link_of "$r" "$p")
    peer=$(link_of "$p" "$r")
    if [ "$rk" -lt "$pk" ]; then acc=$peer; else acc=$loc; fi
    ep=$(edge_port "$r" "$p")
    out="$out --edge $p:$loc:$peer:$acc:$ep"
  done
  echo "$out"
}

station_mesh() { # station_mesh --edge P:LOCAL:PEER ...: mesh counterpart of station()
  local busy="" edges=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --edge) [ $# -ge 2 ] || die "_station_mesh: --edge requires an argument"; edges+=(--edge "$2"); shift 2;;
      *) die "_station_mesh: unknown argument $1";;
    esac
  done
  [ ${#edges[@]} -gt 0 ] || die "_station_mesh: at least one --edge is required"
  command -v docker > /dev/null && docker image inspect "$IMG" > /dev/null 2>&1 && echo "ok the vLLM image $IMG is here" \
    || echo "PROBLEM docker cannot find the image $IMG (docker pull $IMG)"
  if docker inspect -f '{{.State.Running}}' $NAME 2> /dev/null | grep -q true; then
    echo "ok the engine is running"; busy=--engine-running
    local how; how=$(docker logs $NAME 2>&1 | dd_said)
    case "$how" in "Data Direct on all"*) echo "ok the engine's GPU memory crosses the cable by $how";;
      "WARNING MIXED"*) echo "warn the engine's GPU memory: $how";;
      "plain on all"*) echo "note the engine's GPU memory crosses the cable $how";; esac
  elif [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null)" ]; then
    echo "PROBLEM the GPUs are in use ($(nvidia-smi --query-compute-apps=name --format=csv,noheader | sort -u | head -3 | tr '\n' ' '))"
    busy=--engine-running
  else
    echo "ok the GPUs are free"
  fi
  python3 -I "$REPO/duo/hostcheck.py" full "${edges[@]}" \
    --config "$REPO/config.env" --config "$REPO/config.local.env" $busy
  is_built && echo "ok built" || echo "note not built yet (or the code changed): up builds it"
  echo "fact role $ROLE"
  echo "fact vision $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; echo "${VISION:-1}"' 2> /dev/null)"
  echo "fact context $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; echo "${CONTEXT:-256K}"' 2> /dev/null)"
  echo "fact kv_format $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; echo "${KV_FORMAT:-fp8}"' 2> /dev/null)"
  echo "fact kv_draft $(bash -c 'set -a; [ -f config.env ] && . ./config.env; [ -f config.local.env ] && . ./config.local.env; case "${CONTEXT:-}" in 1M|1m) d=bf16;; *) d=fp8;; esac; echo "${KV_DRAFT:-$d}"' 2> /dev/null)"
  echo "code $(code_hash)"
  echo "image $(docker image inspect -f '{{.Id}}' "$IMG" 2> /dev/null | cut -c8-19)"
}

engine_mesh() { # engine_mesh up|down ROLE N_RANKS HOST_IP --edge P:LOCAL:PEER:ACCEPTER:PORT ...
  local what=${1:-} role=${2:-} nranks=${3:-} host_ip=${4:-}
  export NAME BAND_SEG=/dev/shm/$NAME-band
  if [ "$what" = down ]; then engine/k31.sh down; return; fi
  [ "$what" = up ] || die "_engine_mesh: expected up or down"
  [ -n "$role" ] && [ -n "$nranks" ] && [ -n "$host_ip" ] || die "_engine_mesh up ROLE N_RANKS HOST_IP --edge ..."
  shift 4
  local e_peer=() e_loc=() e_pip=() e_acc=() e_port=() rk p loc peer acc eport
  while [ $# -gt 0 ]; do
    case "$1" in
      --edge)
        [ $# -ge 2 ] || die "_engine_mesh: --edge requires an argument"
        IFS=: read -r p loc peer acc eport <<< "$2"
        rk=$(rank_of "$p") || die "_engine_mesh: invalid peer role '$p' in $2"
        [ -n "$loc" ] && [ -n "$peer" ] && [ -n "$acc" ] && [ -n "$eport" ] \
          || die "_engine_mesh: bad --edge '$2' (expected P:LOCAL:PEER:ACCEPTER:PORT)"
        e_peer[$rk]=$p e_loc[$rk]=$loc e_pip[$rk]=$peer e_acc[$rk]=$acc e_port[$rk]=$eport
        shift 2 ;;
      *) die "_engine_mesh: unknown argument $1" ;;
    esac
  done
  mkdir -p "$STATE/logs"
  echo starting > "$STATE/logs/engine.state"
  local peers_spec="" found="" hc_edges=() dev port gid nd _rest
  for rk in 0 1 2 3 4 5 6 7; do
    [ -n "${e_peer[$rk]:-}" ] || continue
    p=${e_peer[$rk]} loc=${e_loc[$rk]} peer=${e_pip[$rk]} acc=${e_acc[$rk]} eport=${e_port[$rk]}
    read -r dev port gid nd _rest <<< "$(rdma_of "$loc")"
    if [ -z "$gid" ]; then
      echo "no RDMA (RoCE v2) port here has the address $loc (link to $p)" > "$STATE/logs/engine-up.log"
      echo failed > "$STATE/logs/engine.state"
      die "no RDMA (RoCE v2) port here has the address $loc (link to $p)"
    fi
    peers_spec="${peers_spec:+$peers_spec,}${p}=${acc}:${eport}@${dev}:${gid}"
    hc_edges+=(--edge "${p}:${loc}:${peer}")
    found="${found:+$found$'\n'}link to $p: $loc on $nd (RDMA device $dev, port $port, RoCE v2 GID index $gid)"
  done
  [ ${#hc_edges[@]} -gt 0 ] || { echo failed > "$STATE/logs/engine.state"; die "_engine_mesh: at least one --edge is required"; }
  if [ -z "${K31_LS_DD:-}" ]; then direct_path > /dev/null && export K31_LS_DD=1 || export K31_LS_DD=0; fi
  unset K31_LS_PEER K31_LS_DEV K31_LS_DEV2 K31_LS_GID2 K31_LS_VSPLIT_DEV K31_DUO_DEV K31_DUO_GID
  export K31_LS=$role K31_LS_RANKS=$nranks K31_LS_PEERS=$peers_spec
  export K31_RANK=${K31_RANK:-/rank/rank-pass1-own-trio-$role.json}
  export K31_DUO_CTL=$host_ip:$CTL_PORT HOST=$host_ip PORT=$ENGINE_PORT
  { printf '%s\n' "$found"
    echo "K31_LS_PEERS=$K31_LS_PEERS"
    python3 -I "$REPO/duo/hostcheck.py" quick "${hc_edges[@]}" --peers-env "$K31_LS_PEERS" \
      --config "$REPO/config.env" --config "$REPO/config.local.env" | grep -v '^fact '; } > "$STATE/logs/hostcheck.txt" 2>&1
  if { sed 's/^/[duo] /' "$STATE/logs/hostcheck.txt"; engine/k31.sh up "$PROFILE"; } > "$STATE/logs/engine-up.log" 2>&1; then
    echo up > "$STATE/logs/engine.state"; return 0
  fi
  echo failed > "$STATE/logs/engine.state"
  return 1
}

_now_s() {
  local t; t=$(date +%s.%N 2> /dev/null)
  case "$t" in *[!0-9.]*|"") date +%s;; *) echo "$t";; esac
}

check_mesh() {
  need_mesh
  local roles remotes r rk h bad=0 pids=() out=() tmp hdr body
  roles=$(mesh_roles)
  remotes=$(mesh_remotes)
  for r in $remotes; do
    h=$(ssh_of "$r")
    $SSH "$h" true 2> /dev/null || die "cannot reach station $r: \`$SSH $h\` must work without a password"
    if ! on_role "$r" "test -f duo.sh" 2> /dev/null; then
      [ "${CODE:-1}" = 0 ] && return 0
      die "the code is not on station $r yet (./duo.sh sync)"
    fi
  done
  mkdir -p "$STATE"
  for r in $roles; do
    rk=$(rank_of "$r")
    tmp="$STATE/.check-mesh-$r.$$"
    if [ "$r" = "$ROLE" ]; then
      # shellcheck disable=SC2046
      station_mesh $(mesh_edge_flags "$r") > "$tmp" 2>&1 & pids[$rk]=$!
    else
      on_role "$r" "ROLE=$r${CONTEXT:+ CONTEXT=$(printf %q "$CONTEXT")} ./duo.sh _station_mesh$(mesh_edge_flags "$r")" > "$tmp" 2>&1 & pids[$rk]=$!
    fi
  done
  for r in $roles; do
    rk=$(rank_of "$r")
    wait "${pids[$rk]}" 2> /dev/null || true
    tmp="$STATE/.check-mesh-$r.$$"
    out[$rk]=$(cat "$tmp" 2> /dev/null)
    rm -f "$tmp"
  done
  for r in $ROLE $remotes; do
    rk=$(rank_of "$r")
    hdr=$([ "$r" = "$ROLE" ] && echo "this station ($r)" || echo "station $r")
    body=${out[$rk]}
    echo "$hdr"
    echo "$body" | grep -vE '^(code|image|fact) ' | sed -e 's/^/  /'
    echo "$body" | grep -q '^PROBLEM' && bad=1
  done
  echo "all stations"
  local first_r=${roles%% *} first_img="" img_diff=0 img_list="" v
  for r in $roles; do
    rk=$(rank_of "$r")
    v=$(echo "${out[$rk]}" | awk '$1 == "image" {print $2; exit}')
    img_list="${img_list:+$img_list, }$r=${v:-none}"
    if [ "$r" = "$first_r" ]; then first_img=$v
    elif [ "$v" != "$first_img" ]; then img_diff=1; fi
  done
  [ "$img_diff" = 0 ] || { echo "  PROBLEM the stations have different vLLM images ($img_list): pull the same one on all"; bad=1; }
  if [ "${CODE:-1}" = 1 ]; then
    local first_code="" code_diff=0
    for r in $roles; do
      rk=$(rank_of "$r")
      v=$(echo "${out[$rk]}" | awk '$1 == "code" {print $2; exit}')
      if [ "$r" = "$first_r" ]; then first_code=$v
      elif [ "$v" != "$first_code" ]; then code_diff=1; fi
    done
    [ "$code_diff" = 0 ] || echo "  note the code differs across the stations: up copies this station's to the others"
  fi
  local _fdiff=0 _flist="" _fk _fv _f0 _fr _frk
  for _fk in driver dd vision context kv_format kv_draft; do
    _fdiff=0 _flist="" _f0=""
    for _fr in $roles; do
      _frk=$(rank_of "$_fr")
      _fv=$(fact_of "${out[$_frk]}" "$_fk")
      [ -n "$_fv" ] || continue
      _flist="${_flist:+$_flist, }$_fr=$_fv"
      if [ -z "$_f0" ]; then _f0=$_fv
      elif [ "$_fv" != "$_f0" ]; then _fdiff=1; fi
    done
    [ "$_fdiff" = 1 ] || continue
    case "$_fk" in
      driver) echo "  warn the stations run different NVIDIA drivers ($_flist): all must compute the same bits; install the same driver on all";;
      dd) echo "  note Data Direct differs across the stations ($_flist): the mesh runs at the pace of stations without it";;
      vision) [ -z "${VISION:-}" ] && { echo "  PROBLEM VISION differs across the stations' config.env ($_flist): all engines must run the same. Set VISION in trio.env instead (duo.sh gives all the same)"; bad=1; };;
      context) [ -z "${CONTEXT:-}" ] && { echo "  PROBLEM CONTEXT differs across the stations' config.env ($_flist): all engines must run the same. Set CONTEXT in trio.env instead (duo.sh gives all the same)"; bad=1; };;
      kv_format) [ -z "${KV_FORMAT:-}" ] && { echo "  PROBLEM KV_FORMAT differs across the stations' config.env ($_flist): all engines must run the same. Set KV_FORMAT in trio.env instead (duo.sh gives all the same)"; bad=1; };;
      kv_draft) [ -z "${KV_DRAFT:-}" ] && { echo "  PROBLEM KV_DRAFT differs across the stations' config.env ($_flist): all engines must run the same. Set KV_DRAFT in trio.env instead (duo.sh gives all the same)"; bad=1; };;
    esac
  done
  local u w ru rw mu mw gu gw
  for u in $roles; do
    ru=$(rank_of "$u")
    for w in $roles; do
      rw=$(rank_of "$w")
      [ "$ru" -lt "$rw" ] || continue
      mu=$(fact_of "${out[$ru]}" "edge_${w}_mtu")
      mw=$(fact_of "${out[$rw]}" "edge_${u}_mtu")
      [ -n "$mu" ] && [ -n "$mw" ] && [ "$mu" != "$mw" ] \
        && echo "  warn link $u-$w has different MTUs ($mu on $u, $mw on $w): set 9000 on both"
      gu=$(fact_of "${out[$ru]}" "edge_${w}_gbs")
      gw=$(fact_of "${out[$rw]}" "edge_${u}_gbs")
      [ -n "$gu" ] && [ -n "$gw" ] && [ "$gu" != "$gw" ] \
        && echo "  warn link $u-$w has different link speeds ($gu Gb/s on $u, $gw Gb/s on $w): check both ends of the cable"
    done
  done
  local all_sw=1 whole_csv="" part_csv="" sw
  for r in $roles; do
    rk=$(rank_of "$r")
    sw=$(fact_of "${out[$rk]}" store_whole)
    if [ "$sw" = yes ]; then whole_csv="${whole_csv:+$whole_csv,}$r"
    elif [ "$sw" = no ]; then part_csv="${part_csv:+$part_csv,}$r"
    else all_sw=0; fi
  done
  if [ "$all_sw" = 1 ]; then
    local alone_csv bad_alone="" ar
    alone_csv=$(parse_alone_mesh)
    if [ -z "$whole_csv" ]; then
      echo "  PROBLEM no station's record store holds every expert: if a station stopped, none could go on alone. Copy the whole store to at least one station (./duo.sh sync --data)"; bad=1
    elif [ -n "$part_csv" ]; then
      for ar in ${alone_csv//,/ }; do
        case ",$part_csv," in *",$ar,"*) bad_alone="${bad_alone:+$bad_alone,}$ar";; esac
      done
      if [ -n "$bad_alone" ]; then
        echo "  PROBLEM ALONE=$ALONE lets station(s) ($bad_alone) go on alone whose record store holds only part of the experts; set ALONE=$whole_csv"; bad=1
      else
        echo "  ok ALONE=$ALONE: only stations with the whole record store ($alone_csv) go on alone"
      fi
    fi
  fi
  local t0 tr t1 skew
  for r in $remotes; do
    t0=$(_now_s)
    tr=$(on_role "$r" 't=$(date +%s.%N 2>/dev/null); case "$t" in *[!0-9.]*|"") date +%s;; *) echo "$t";; esac' 2> /dev/null)
    t1=$(_now_s)
    if [ -n "$tr" ]; then
      skew=$(awk -v a="$t0" -v b="$tr" -v c="$t1" 'BEGIN { d = b - (a + c) / 2; if (d < 0) d = -d; printf "%.1f", d }')
      awk -v d="$skew" 'BEGIN { exit !(d > 1.0) }' \
        && echo "  warn station $ROLE and station $r clocks are $skew s apart: their logs will not line up (enable NTP on all: sudo timedatectl set-ntp true)"
    fi
  done
  return $bad
}

fill_caches_mesh() {
  local roles remotes my_rk r rk sdir=() has=() d src src_rk orig_src h
  roles=$(mesh_roles)
  remotes=$(mesh_remotes)
  my_rk=$(rank_of "$ROLE")
  sdir[$my_rk]=$(state_dir)
  [ -n "${sdir[$my_rk]}" ] || return 0
  for r in $remotes; do
    rk=$(rank_of "$r")
    sdir[$rk]=$(on_role "$r" "$(declare -f state_dir); state_dir" 2> /dev/null)
  done
  for d in vllm/deep_gemm/cache triton flashinfer torch_ext; do
    has=()
    has[$my_rk]=$(find "${sdir[$my_rk]}/$d" -type f 2> /dev/null | head -1 | wc -l | tr -d ' ')
    for r in $remotes; do
      rk=$(rank_of "$r")
      if [ -n "${sdir[$rk]:-}" ]; then
        has[$rk]=$(on_role "$r" "find $(printf %q "${sdir[$rk]}/$d") -type f 2> /dev/null | head -1 | wc -l" 2> /dev/null | tr -d ' ')
      else
        has[$rk]=0
      fi
    done
    src="" src_rk=""
    if [ "${has[$my_rk]}" = 1 ]; then
      src=$ROLE src_rk=$my_rk
    else
      for r in $remotes; do
        rk=$(rank_of "$r")
        if [ "${has[$rk]:-0}" = 1 ]; then src=$r src_rk=$rk; break; fi
      done
    fi
    [ -n "$src" ] || continue
    if [ "$src" != "$ROLE" ] && [ "${has[$my_rk]}" = 0 ]; then
      orig_src=$src
      h=$(ssh_of "$src")
      if mkdir -p "${sdir[$my_rk]}/$d" 2> /dev/null \
          && rsync -a -e "$SSH" "$h:${sdir[$src_rk]}/$d/" "${sdir[$my_rk]}/$d/" 2> /dev/null; then
        has[$my_rk]=1 src=$ROLE src_rk=$my_rk
        say "this station ($ROLE) got station $orig_src's compiled GPU programs ($d)"
      else
        say "note could not copy station $src's compiled GPU programs ($d) to this station: its first start compiles them"
        continue
      fi
    fi
    for r in $remotes; do
      rk=$(rank_of "$r")
      [ -n "${sdir[$rk]:-}" ] && [ "${has[$rk]:-0}" = 0 ] || continue
      h=$(ssh_of "$r")
      $SSH "$h" "mkdir -p $(printf %q "${sdir[$rk]}/$d")" 2> /dev/null \
        && rsync -a -e "$SSH" "${sdir[$my_rk]}/$d/" "$h:${sdir[$rk]}/$d/" 2> /dev/null \
        && say "station $r got compiled GPU programs ($d)" \
        || say "note could not copy compiled GPU programs ($d) to station $r: its first start compiles them"
    done
  done
}

sync_mesh() {
  need_mesh
  local remotes r rk h d dq pids=() p
  remotes=$(mesh_remotes)
  say "copying the code to stations ($remotes) and building on all stations (a few minutes the first time)"
  for r in $remotes; do
    h=$(ssh_of "$r") d=$(dir_of "$r") dq=$(printf %q "$d")
    $SSH "$h" "[ -f $dq/duo.sh ] || [ -z \"\$(ls -A $dq 2> /dev/null)\" ]" \
      || die "station $r ($h:$d) cannot be reached, or it holds something else: set DIR_$r in trio.env to a folder of its own"
    $SSH "$h" "mkdir -p $dq" || die "cannot make $d on station $r ($h)"
    rsync -a --delete -e "$SSH" --exclude='/engine/band/*.so' --exclude='__pycache__/' duo engine sidecar tools third_party docs \
      "$h:$d/" && rsync -a -e "$SSH" duo.sh build.sh *.example.env *.md LICENSE NOTICE "$h:$d/" \
      || die "rsync failed for station $r ($h)"
    if [ -f config.env ]; then
      if on_role "$r" "test -f config.env" 2> /dev/null; then
        [ "$(on_role "$r" "cat config.env" 2> /dev/null)" = "$(cat config.env)" ] \
          || say "station $r keeps its own config.env (it differs from this one's)"
      else
        rsync -a -e "$SSH" config.env "$h:$d/" || die "could not copy config.env to station $r"
        say "copied config.env to station $r: the same paths there (a config.local.env there can change them)"
      fi
    fi
  done
  for r in $remotes; do
    rk=$(rank_of "$r")
    on_role "$r" "./duo.sh _build" > "$STATE/build-$r.log" 2>&1 & pids[$rk]=$!
  done
  if ! do_build; then
    for r in $remotes; do rk=$(rank_of "$r"); kill "${pids[$rk]}" 2> /dev/null; done
    die "the build failed here (build/build.log)"
  fi
  for r in $remotes; do
    rk=$(rank_of "$r")
    wait "${pids[$rk]}" || { tail -20 "$STATE/build-$r.log"; die "the build failed on station $r"; }
  done
  say "all stations have the same code, built"
  fill_caches_mesh
}

sync_data_mesh() { # sync_data_mesh [--to B,C] [--pull --from B] [--parallel N] [--dry-run]
  need_mesh
  local pull="" dry="" to_arg="" from_arg="" parallel=1 roles remotes targets="" r h d
  roles=$(mesh_roles)
  remotes=$(mesh_remotes)
  while [ $# -gt 0 ]; do
    case "$1" in
      --pull) pull=--pull; shift;;
      --dry-run) dry=--dry-run; shift;;
      --to) [ $# -ge 2 ] || die "sync --data: --to requires a station list"; to_arg=$2; shift 2;;
      --to=*) to_arg=${1#--to=}; shift;;
      --from) [ $# -ge 2 ] || die "sync --data: --from requires a station"; from_arg=$2; shift 2;;
      --from=*) from_arg=${1#--from=}; shift;;
      --parallel) [ $# -ge 2 ] || die "sync --data: --parallel requires a number"; parallel=$2; shift 2;;
      --parallel=*) parallel=${1#--parallel=}; shift;;
      *) die "sync --data [--to B,C] [--pull --from B] [--parallel N] [--dry-run]";;
    esac
  done
  case "$parallel" in ""|*[!0-9]*|0*) die "sync --data: --parallel $parallel: expected a positive integer";; esac
  [ -z "$pull" ] || [ -z "$to_arg" ] || die "sync --data: --pull cannot be combined with --to (use --pull --from ROLE)"
  [ -n "$pull" ] || [ -z "$from_arg" ] || die "sync --data: --from requires --pull"
  local raw_sel="" seen=" " ch valid
  if [ -n "$pull" ]; then
    raw_sel=$from_arg
    [ -n "$raw_sel" ] || die "sync --data: --pull requires a single source station (--from ROLE)"
  elif [ -n "$to_arg" ]; then
    raw_sel=$to_arg
  else
    raw_sel=$remotes
  fi
  case ",${raw_sel// /}," in *,,*) die "sync --data: empty station name in '$raw_sel'";; esac
  for ch in ${raw_sel//,/ }; do
    valid=0
    for r in $remotes; do [ "$r" = "$ch" ] && valid=1; done
    [ "$valid" = 1 ] || die "sync --data: station '$ch' is not a remote station in ($remotes)"
    case "$seen" in *" $ch "*) ;; *) seen="$seen$ch "; targets="${targets:+$targets }$ch";; esac
  done
  [ -n "$targets" ] || die "sync --data: no target station selected"
  local tcount=0
  for r in $targets; do tcount=$((tcount + 1)); done
  if [ -n "$pull" ] && [ "$tcount" -gt 1 ]; then
    die "sync --data: --pull requires a single source station"
  fi
  [ -f config.env ] || die "no config.env here (copy config.example.env and set the paths)"
  local here other from to sm sh dm dh x k cs addr link_ip man pairs=() target_args=() tjson
  local check_py='import sys; sys.path.insert(0, sys.argv[1]); import hostcheck as h; l, f, n = h.store_fraction(sys.argv[2]); print(l, n)'
  here=$(cfg_paths)
  val() { grep "^$1=" <<< "$2" | cut -d= -f2-; }
  if [ -z "$pull" ]; then
    sh=$(val HI2_DIR "$here")
    x=$(python3 -I -c "$check_py" "$REPO/duo" "$sh")
    [ "$x" = "92 0" ] || die "this station's record store ($sh) is not whole (layers, files with holes: ${x:-unknown}): copy from a station that holds every expert (--pull --from ROLE)"
  fi
  for r in $targets; do
    h=$(ssh_of "$r") d=$(dir_of "$r")
    on_role "$r" "true" 2> /dev/null || die "cannot reach station $r: \`$SSH $h\` must work without a password"
    if ! on_role "$r" "test -f config.env" 2> /dev/null; then
      say "station $r has no config.env: this one's goes there (the same paths)"
      [ -n "$dry" ] || { $SSH "$h" "mkdir -p $(printf %q "$d")" && rsync -a -e "$SSH" config.env "$h:$d/"; } \
        || die "could not copy config.env to station $r"
    fi
    other=$(on_role "$r" "$(declare -f cfg_paths); cfg_paths" 2> /dev/null)
    [ -n "$other" ] && grep -q '^MODEL=.' <<< "$other" || other=$here
    if [ -n "$pull" ]; then from=$other to=$here; else from=$here to=$other; fi
    sm=$(val MODEL "$from") sh=$(val HI2_DIR "$from") dm=$(val MODEL "$to") dh=$(val HI2_DIR "$to")
    if [ -n "$pull" ]; then
      x=$(on_role "$r" "python3 -I -c $(printf %q "$check_py") duo $(printf %q "$sh")" 2> /dev/null)
      [ "$x" = "92 0" ] || die "station $r's record store ($sh) is not whole (layers, files with holes: ${x:-unknown})"
    fi
    man="" pairs=()
    if [ "$(dirname "$sm")" = "$(dirname "$sh")" ] && [ "$(dirname "$dm")" = "$(dirname "$dh")" ] \
       && [ "$(basename "$sm")" = "$(basename "$dm")" ] && [ "$(basename "$sh")" = "$(basename "$dh")" ] \
       && if [ -n "$pull" ]; then on_role "$r" "test -f $(printf %q "$(dirname "$sm")/MANIFEST.sha256")" 2> /dev/null
          else [ -f "$(dirname "$sm")/MANIFEST.sha256" ]; fi; then
      man="$(dirname "$sm")=$(dirname "$dm")"
      pairs=("$man")
    else
      pairs=("$sm=$dm" "$sh=$dh")
    fi
    for k in DRAFT MEANS_DIR; do
      [ -n "$(val $k "$from")" ] && [ -n "$(val $k "$to")" ] && pairs+=("$(val $k "$from")=$(val $k "$to")") \
        || say "note [$r] $k is not set on both stations: not copied"
    done
    cs=$(cable_ssh "$h")
    link_ip=$(link_of "$r" "$ROLE")
    if [ -n "$link_ip" ] && $cs "$link_ip" true 2> /dev/null; then
      addr=$link_ip
    else
      say "warn [$r] ssh over the cable to ${link_ip:-?} does not work: copying over the ordinary network to $h instead, much slower"
      cs=$SSH addr=$h
    fi
    tjson=$(python3 -I -c 'import json, sys
print(json.dumps({"label": sys.argv[1], "ssh": sys.argv[2], "addrs": [sys.argv[3]],
                  "other": sys.argv[4], "manifest": sys.argv[5], "pairs": sys.argv[6:]}))' \
      "$r" "$cs" "$addr" "$SSH $h" "$man" "${pairs[@]}")
    target_args+=(--target "$tjson")
  done
  python3 -I "$REPO/duo/datasync.py" "${target_args[@]}" --parallel "$parallel" --streams "${SYNC_STREAMS:-8}" $pull $dry
}

net_mesh() {
  need_mesh
  local apply="" roles remotes r rk ans x plans=() all_plans="" hdr
  case "${1:-}" in "") ;; --apply) apply=1;; *) die "net [--apply]";; esac
  roles=$(mesh_roles)
  remotes=$(mesh_remotes)
  for r in $remotes; do
    on_role "$r" "test -f duo/netplan.py" 2> /dev/null || die "the code is not on station $r yet: ./duo.sh sync first"
  done
  for r in $roles; do
    rk=$(rank_of "$r")
    if [ "$r" = "$ROLE" ]; then
      # shellcheck disable=SC2046
      plans[$rk]=$(python3 -I "$REPO/duo/netplan.py" --role "$r" --meet-port "$MEET_PORT" $(mesh_edge_flags "$r"))
    else
      plans[$rk]=$(on_role "$r" "python3 -I duo/netplan.py --role $r --meet-port $MEET_PORT$(mesh_edge_flags "$r")" 2>&1)
    fi
  done
  for r in $ROLE $remotes; do
    rk=$(rank_of "$r")
    hdr=$([ "$r" = "$ROLE" ] && echo "this station ($r)" || echo "station $r")
    echo "$hdr"
    echo "${plans[$rk]}" | sed -n -e 's/^say /  /p' -e 's/^run /  sudo /p'
    all_plans="${all_plans}${plans[$rk]}"$'\n'
  done
  echo "Data Direct (the network card reaching GPU memory directly; never changed by duo.sh: it needs a reboot)"
  python3 -I "$REPO/duo/hostcheck.py" quick --skip cable,gpus,host,data | grep -v '^fact ' | sed "s/^/  this station ($ROLE): /"
  for r in $remotes; do
    on_role "$r" "python3 -I duo/hostcheck.py quick --skip cable,gpus,host,data" 2> /dev/null | grep -v '^fact ' | sed "s/^/  station $r: /"
  done
  if [ -z "$apply" ]; then
    grep -q '^run ' <<< "$all_plans" && say "nothing was changed: ./duo.sh net --apply runs the commands above with sudo, after asking"
    return 0
  fi
  grep -q '^say PROBLEM' <<< "$all_plans" && die "fix the PROBLEM lines first"
  grep -q '^run ' <<< "$all_plans" || { say "nothing to change"; return 0; }
  read -r -p "Run the commands above with sudo, on all stations? [y/N] " ans
  case "$ans" in y|Y|yes) ;; *) die "nothing changed";; esac
  local my_rk; my_rk=$(rank_of "$ROLE")
  while read -r x; do [ -n "$x" ] && { eval "sudo $x" || die "failed on this station ($ROLE): sudo $x"; }; done < <(sed -n 's/^run //p' <<< "${plans[$my_rk]}")
  for r in $remotes; do
    rk=$(rank_of "$r")
    while read -r x; do [ -n "$x" ] && { on_role "$r" "sudo -n $x" || die "failed on station $r (sudo there needs a password? run the commands there by hand): sudo $x"; }; done < <(sed -n 's/^run //p' <<< "${plans[$rk]}")
  done
  say "done: ./duo.sh check tests the cables"
}

same_code_mesh() {
  is_built || return 1
  local want="$(code_hash) built" r
  for r in $(mesh_remotes); do
    [ "$(on_role "$r" "./duo.sh _code" 2> /dev/null)" = "$want" ] || return 1
  done
  return 0
}

paths_mesh() {
  local r
  say "  this station ($ROLE):  $(docker logs $NAME 2>&1 | dd_said)"
  for r in $(mesh_remotes); do
    say "  station $r:           $(on_role "$r" "docker logs $NAME 2>&1 | grep -a 'GPU memory: K31_LS_DD=' | tail -1" 2> /dev/null | dd_said)"
  done
}

front_up_mesh() {
  local homes engines="" ctls="" role_csv="" r ip
  homes=$(parse_alone_mesh)
  for r in $(mesh_roles); do
    ip=$(host_ip_of "$r")
    engines="${engines:+$engines,}http://$ip:$ENGINE_PORT"
    ctls="${ctls:+$ctls,}http://$ip:$CTL_PORT"
    role_csv="${role_csv:+$role_csv,}$r"
  done
  docker rm -f $NAME-front > /dev/null 2>&1
  docker run -d --name $NAME-front --restart on-failure:20 --network host --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp ${FRONT_CPUS:+--cpuset-cpus $FRONT_CPUS} ${DUO_TEST_SKEW:+-e DUO_TEST_SKEW=$DUO_TEST_SKEW} \
    ${DUO_IMAGE_MAX_MB:+-e DUO_IMAGE_MAX_MB=$DUO_IMAGE_MAX_MB} ${DUO_IMAGE_FETCH_S:+-e DUO_IMAGE_FETCH_S=$DUO_IMAGE_FETCH_S} \
    -v "$REPO/duo:/duo-src:ro" --entrypoint python3 $IMG -u -I /duo-src/front.py \
    --host "$SERVE_HOST" --port "$SERVE_PORT" --engines "$engines" --ctls "$ctls" --roles "$role_csv" \
    --max "${MAX_SEQS:-8}" --homes "$homes" --warm > /dev/null
}

up_mesh() {
  need_mesh
  mkdir -p "$STATE/logs"
  ok_url "$(service_url)/duo/health" && die "already running ($(service_url)); ./duo.sh status"
  if ! CODE=0 check_mesh > "$STATE/check.log" 2>&1; then cat "$STATE/check.log"; die "fix the lines marked PROBLEM first"; fi
  same_code_mesh || sync_mesh
  check_mesh > "$STATE/check.log" 2>&1 || { cat "$STATE/check.log"; die "fix the lines marked PROBLEM first"; }
  warnings "$STATE/check.log"
  local roles remotes nranks=0 r rk my_rk t0 p="" hip=() hurl=() up_done=() all_up=1 t st
  roles=$(mesh_roles)
  remotes=$(mesh_remotes)
  my_rk=$(rank_of "$ROLE")
  t0=$(date +%s)
  for r in $roles; do
    nranks=$((nranks + 1))
    rk=$(rank_of "$r")
    hip[$rk]=$(host_ip_of "$r")
    hurl[$rk]="http://${hip[$rk]}:$ENGINE_PORT/health"
    ok_url "${hurl[$rk]}" || all_up=0
  done
  if [ "$all_up" = 1 ]; then
    for r in $roles; do rk=$(rank_of "$r"); up_done[$rk]=1; done
  else
    say "starting all $nranks engines (10 to 15 minutes: each reads about 550 GB into memory)"
    local fwd="" kv
    while IFS= read -r kv; do fwd="$fwd $(printf %q "$kv")"; done < <(env | grep -E '^(K31_[A-Z0-9_]+|CPUS|MAX_SEQS|MAXLEN|DRAFTS|KV_BYTES)=' \
      | grep -vE '^K31_(LS|LS_PEER|LS_PEERS|LS_DEV|DUO_DEV|DUO_GID|DUO_CTL|LS_DEV2|LS_GID2|LS_VSPLIT_DEV)=')
    while IFS= read -r kv; do fwd="$fwd $(printf %q "$kv")"; done < <(env | grep -E '^(VISION|VISION_GB|VISION_IMAGES|VISION_PATCHES|CONTEXT|KV_FORMAT|KV_DRAFT)=')
    fwd="$fwd PROFILE=$(printf %q "$PROFILE") ENGINE_PORT=$(printf %q "$ENGINE_PORT")"
    for r in $remotes; do
      rk=$(rank_of "$r")
      on_role "$r" "{ nohup setsid env$fwd ./duo.sh _engine_mesh up $r $nranks ${hip[$rk]}$(mesh_engine_edge_flags "$r") > /dev/null 2>&1 < /dev/null & } ; sleep 1; echo started" \
        > /dev/null || { down_mesh > /dev/null 2>&1; die "cannot start station $r's engine"; }
    done
    # shellcheck disable=SC2046
    PROFILE="$PROFILE" ENGINE_PORT="$ENGINE_PORT" "$REPO/duo.sh" _engine_mesh up "$ROLE" "$nranks" "${hip[$my_rk]}" $(mesh_engine_edge_flags "$ROLE") & p=$!
  fi
  while true; do
    all_up=1
    for r in $roles; do
      rk=$(rank_of "$r")
      [ -n "${up_done[$rk]:-}" ] || { all_up=0; break; }
    done
    [ "$all_up" = 1 ] && break
    sleep 5
    t=$(( $(date +%s) - t0 ))
    for r in $roles; do
      rk=$(rank_of "$r")
      if [ -z "${up_done[$rk]:-}" ] && ok_url "${hurl[$rk]}"; then
        up_done[$rk]=1
        if [ "$r" = "$ROLE" ]; then say "  this station's engine ($r) is up ($t s)"
        else say "  station $r's engine is up ($t s)"; fi
      fi
    done
    if [ -z "${up_done[$my_rk]:-}" ] && [ -n "$p" ] && ! kill -0 $p 2> /dev/null && ! ok_url "${hurl[$my_rk]}"; then
      tail -15 "$STATE/logs/engine-up.log"; down_mesh > /dev/null 2>&1
      die "this station's engine ($ROLE) did not start (state/logs/engine-up.log)"
    fi
    if [ $((t % 20)) -lt 5 ]; then
      for r in $remotes; do
        rk=$(rank_of "$r")
        if [ -z "${up_done[$rk]:-}" ] && [ "$(on_role "$r" "cat state/logs/engine.state" 2> /dev/null)" = failed ]; then
          st=$(on_role "$r" "tail -15 state/logs/engine-up.log" 2> /dev/null); down_mesh > /dev/null 2>&1
          echo "$st"; die "station $r's engine did not start (state/logs/engine-up.log there)"
        fi
      done
    fi
    [ $t -lt 3600 ] || { down_mesh > /dev/null 2>&1; die "not up after an hour (state/logs/engine-up.log on all stations)"; }
    [ $((t % 120)) -lt 5 ] && [ $t -gt 60 ] && say "  $((t / 60)) minutes ..."
  done
  [ -n "$p" ] && wait $p 2> /dev/null
  front_up_mesh || die "the service did not start (./duo.sh logs service)"
  local t1; t1=$(date +%s)
  say "all $nranks engines are up; a few requests of the service's own now (the first time they compile GPU code for up to 15 minutes)"
  while [ $(( $(date +%s) - t1 )) -lt 1800 ]; do
    curl -s -m 4 "$(service_url)/duo/health" 2> /dev/null | grep -q '"ready": true' && {
      say "ready on $(service_url) after $(( ($(date +%s) - t0) / 60 )) min"; paths_mesh; return 0; }
    sleep 3
  done
  status_mesh
  die "the engines are up but not serving yet (./duo.sh logs service)"
}

down_mesh() {
  docker rm -f $NAME-front > /dev/null 2>&1
  local pids=() r h d p
  engine_mesh down "$ROLE" & pids+=($!)
  for r in $(mesh_remotes); do
    h=$(ssh_of "$r") d=$(dir_of "$r")
    if [ -n "$h" ] && [ -n "$d" ]; then
      on_role "$r" "./duo.sh _engine_mesh down $r" & pids+=($!)
    fi
  done
  for p in "${pids[@]}"; do wait "$p"; done
  say "stopped"
}

status_mesh() {
  local h r
  h=$(curl -s -m 5 "$(service_url)/duo/health" 2> /dev/null)
  if [ -z "$h" ]; then
    say "not serving (nothing answers on $(service_url))"
    h=$(docker inspect -f '{{.State.Status}}' $NAME 2> /dev/null | tail -1)
    say "  this station ($ROLE):  ${h:-not started}"
    for r in $(mesh_remotes); do
      if [ -n "$(ssh_of "$r")" ] && [ -n "$(dir_of "$r")" ]; then
        h=$(on_role "$r" "docker inspect -f '{{.State.Status}}' $NAME" 2> /dev/null | tail -1)
        say "  station $r:           ${h:-not started}"
      fi
    done
    return 1
  fi
  ROLE=$ROLE URL=$(service_url) python3 -I "$REPO/duo/status.py" <<< "$h"
  paths_mesh
}

logs_mesh() {
  local who=${1:-} n=${2:-60} r valid=0
  case "$who" in
    here) docker logs --tail "$n" $NAME 2>&1; return;;
    service) docker logs --tail "$n" $NAME-front 2>&1; return;;
  esac
  for r in $(mesh_roles); do
    if [ "$r" = "$who" ]; then valid=1; break; fi
  done
  if [ "$valid" = 1 ]; then
    if [ "$who" = "$ROLE" ]; then
      docker logs --tail "$n" $NAME 2>&1
    else
      need_mesh
      on_role "$who" "docker logs --tail $n $NAME 2>&1"
    fi
    return
  fi
  die "logs here|service|$(mesh_roles | tr ' ' '|') [LINES]"
}

case "${1:-}" in
  check) if is_mesh; then if check_mesh; then say "everything is in place"; else die "fix the lines marked PROBLEM"; fi
         else if check; then say "everything is in place"; else die "fix the lines marked PROBLEM"; fi; fi;;
  up) if is_mesh; then up_mesh; else up; fi;;
  down) if is_mesh; then down_mesh; else down; fi;;
  restart) if is_mesh; then down_mesh; up_mesh; else down; up; fi;;
  status) if is_mesh; then status_mesh; else status; fi;;
  logs) shift; if is_mesh; then logs_mesh "$@"; else logs "$@"; fi;;
  sync) mkdir -p "$STATE"; if [ "${2:-}" = --data ]; then shift 2; if is_mesh; then sync_data_mesh "$@"; else sync_data "$@"; fi
        else if is_mesh; then sync_mesh; else sync; fi; fi;;
  net) shift; if is_mesh; then net_mesh "$@"; else net "$@"; fi;;
  _station) shift; station "$@";;
  _station_mesh) shift; station_mesh "$@";;
  _engine) shift; engine "$@";;
  _engine_mesh) shift; engine_mesh "$@";;
  _build) do_build;;
  _code) echo "$(code_hash) $(is_built && echo built)";;
  *) sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1;;
esac
