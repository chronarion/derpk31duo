#!/bin/bash
# derpk31duo: Kimi K3.1 Pro on two DGX Stations that work as one. Run it on one of them; it starts and stops both.
#   ./duo.sh check                     is everything in place? (a few seconds; starts nothing)
#   ./duo.sh up                        start both engines and the service (10 to 15 minutes; the first time, 25)
#   ./duo.sh status                    what is running, on one station or both
#   ./duo.sh down                      stop everything, on both
#   ./duo.sh restart                   down, then up
#   ./duo.sh logs here|other|service [LINES]
#   ./duo.sh sync                      copy this code (and config.env, if the other has none) to the other station, build on both
#   ./duo.sh sync --data [--pull]      copy the model data to the other station over the cable (--pull: from it); again
#                                      after a stop: only what is missing; --dry-run: the plan
#   ./duo.sh net [--apply]             the cable's setup on both stations, as commands (--apply runs them, after asking)
# Settings: pair.env (copy pair.example.env) says where the other station is; config.env, where the model files are
# (sync copies it; config.local.env: one station's own); engine/profiles/duo.env, how the engines run. See
# docs/operations.md and docs/configuration.md.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$REPO" || exit 1
PROFILE=${PROFILE:-duo}
# (the environment wins over pair.env)
_env=$(export -p | grep -E '^declare -x (OTHER|OTHER_DIR|LINK_HERE|LINK_OTHER|LINK2_HERE|LINK2_OTHER|ROLE|SERVE_HOST|SERVE_PORT|ALONE|ENGINE_PORT|SSH|VISION|VISION_GB|VISION_IMAGES|VISION_PATCHES|CONTEXT|KV_FORMAT|KV_DRAFT|SHELF_GB|DUO_TEST_SKEW|DUO_IMAGE_MAX_MB|DUO_IMAGE_FETCH_S)=' || true)
[ -f pair.env ] && . ./pair.env
eval "$_env"
OTHER=${OTHER:-} OTHER_DIR=${OTHER_DIR:-derpk31duo}
LINK_HERE=${LINK_HERE:-} LINK_OTHER=${LINK_OTHER:-}
LINK2_HERE=${LINK2_HERE:-} LINK2_OTHER=${LINK2_OTHER:-}         # (a second cable, if there is one)
[ -n "$LINK2_HERE" ] && [ -n "$LINK2_OTHER" ] || LINK2_HERE="" LINK2_OTHER=""
ROLE=${ROLE:-A}                                # this station's half of the experts; the other station has the other
SERVE_HOST=${SERVE_HOST:-127.0.0.1} SERVE_PORT=${SERVE_PORT:-8113}
ALONE=${ALONE:-both}                           # which stations may serve alone: both, here, other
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
cable_ssh() {    # the ssh command for the cable's addresses: OTHER's user, port, keys and host key (ssh -G), no host
  local g u p a k="" f
  g=$(ssh -G "$OTHER" 2> /dev/null)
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

case "${1:-}" in
  check) if check; then say "everything is in place"; else die "fix the lines marked PROBLEM"; fi;;
  up) up;;
  down) down;;
  restart) down; up;;
  status) status;;
  logs) shift; logs "$@";;
  sync) mkdir -p "$STATE"; if [ "${2:-}" = --data ]; then shift 2; sync_data "$@"; else sync; fi;;
  net) shift; net "$@";;
  _station) shift; station "$@";;
  _engine) shift; engine "$@";;
  _build) do_build;;
  _code) echo "$(code_hash) $(is_built && echo built)";;
  *) sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1;;
esac
