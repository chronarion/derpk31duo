# Running derpk31duo

[Connecting the stations](#connecting-the-stations) · [Model files](#model-files) · [Starting and
stopping](#starting-and-stopping) · [What status says](#what-status-says) · [When something
fails](#when-something-fails) · [Problems and what to do](#problems-and-what-to-do) · [Updating](#updating) ·
[Who can reach it](#who-can-reach-it)

## Connecting the stations

Once, before the first start. NVIDIA's [Connect two
Stations](https://build.nvidia.com/station/connect-two-stations/overview) guide does the same and adds checks; one of
its two cables is enough here.

**1. The cable.** A 400 Gb/s QSFP cable from a ConnectX-8 port on one station to the same port on the other.

**2. An address on each end.** Choose two private addresses that nothing else uses (say `10.10.10.1` and `10.10.10.2`)
and put them into `pair.env` (`LINK_HERE`, `LINK_OTHER`; a second cable's into `LINK2_HERE`, `LINK2_OTHER`). Once the
code is on both stations (`./duo.sh sync`, step 3 first), `./duo.sh net` prints the commands that set them up on both:
for each cable the ConnectX-8 port that has a carrier, a NetworkManager profile with the address, MTU 9000 and pause
frames on, kept across reboots. It changes nothing; `./duo.sh net --apply` runs those commands with `sudo`, after asking.
By hand, on the first station (PORT: the ConnectX-8 port with a carrier,
`for d in /sys/class/infiniband/*; do n=$(ls $d/device/net); echo "$n carrier $(cat /sys/class/net/$n/carrier)"; done`):

```bash
sudo nmcli connection add type ethernet con-name duo-cable1 ifname PORT ipv4.method manual ipv4.addresses 10.10.10.1/30 \
  ipv6.method disabled 802-3-ethernet.mtu 9000 ethtool.pause-autoneg off ethtool.pause-rx on ethtool.pause-tx on
sudo nmcli connection up duo-cable1
```

and on the other the same with `10.10.10.2/30`. `ping -M do -s 8972 10.10.10.2` from the first must answer.

**3. ssh.** The station you run `duo.sh` on must reach the other one without a password:

```bash
ssh-keygen -t ed25519          # if this station has no key yet
ssh-copy-id OTHER              # OTHER: the other station's name or user@address
```

That name goes into `pair.env` (`OTHER`).

**4. Check.** `./duo.sh check` looks at both stations in a few seconds and changes nothing. Every line starts with `ok`,
`note`, `warn` or `PROBLEM`; a `PROBLEM` must be fixed before `./duo.sh up` starts anything. A `warn` works, more
slowly; the line says why and how to fix it. [What it looks at](#what-duosh-check-looks-at) lists every check.

### The direct path

Optional, and worth a few percent. On a DGX Station the network card and the GPU share a switch and can reach each other
without the CPU (NVIDIA calls it Data Direct). The cable then carries 390 Gb/s instead of 227, and a layer's message
takes 7 microseconds instead of 9. Without it everything works the same, a little slower. `./duo.sh check` says which of
the two a station uses. To turn it on, on each station:

```bash
sudo apt install doca-basic-userspace     # NVIDIA's rdma-core (54 or newer is needed) and rdma_topo
sudo rdma_topo write-grub-acs             # a PCI setting on the kernel's command line
sudo reboot
sudo rdma_topo check
```

### A second cable

Also optional: between the cards' other two ports, with addresses of its own (`10.10.11.1/30` and `10.10.11.2/30`, made
as above), which go into `pair.env` as `LINK2_HERE` and `LINK2_OTHER`. Half of each prompt message then crosses it, and
since 1.5 the stations share out the sparse attention's work on each piece of a prompt over it
(`K31_PROMPT_ROWS_SPLIT`): measured against the same two cables without that split on 2026-12-13, first tokens came 1 to
6% sooner at 23,500 to 109,000 tokens, 12% at 512K and 24% at a million. Since 1.7 they share out the
linear-attention layers' work too: measured against the sparse layers alone on 2026-12-15, a 32K prompt's pieces
took 14% less time and first tokens came 11 to 14% sooner (with `CONTEXT=1M` the sparse layers alone: not measured
there). With one cable the stations run without the split.
Answers do not get faster: their messages are too small.

### What `./duo.sh check` looks at

On each station, then the two compared. Nothing here is changed by `duo.sh`: each line names the fix, and the ones
that change a host need `sudo`. `./duo.sh up` runs the same checks first and shows their warnings; each engine's start
repeats the quick ones (files only, well under a second) at the top of its log (`state/logs/engine-up.log`).

| what | if it is off | the fix |
|---|---|---|
| the cable's address on a ConnectX-8 port (RoCE v2), the port up | `PROBLEM`: nothing can cross | [Connecting the stations](#connecting-the-stations) |
| the port's speed | `warn` under 400 Gb/s: every message takes longer | a 400 Gb/s QSFP cable, port to port, no switch |
| MTU 9000 on both ends, RoCE packets of 4,096 bytes | `warn`: smaller packets, prompts' messages slower | MTU 9000 on both ends |
| flow control (pause frames) | `warn`: under load the link drops packets and resends them; some steps much slower | `sudo ethtool -A PORT rx on tx on` on both |
| the other station answers on the cable with 9,000-byte frames | `PROBLEM` if it does not answer at all | cable, addresses |
| Data Direct: the card's Data Direct function has its driver, PCI ACS lets it reach the GPU (the two share an IOMMU group, as `rdma_topo check` tests), rdma-core 54 or newer | `warn`: the cable carries about 227 Gb/s instead of about 390, each message about 2 microseconds slower | [The direct path](#the-direct-path) (a reboot) |
| a GB300 and an RTX PRO 6000 | `PROBLEM`: the duo profile needs both | |
| the GPUs' persistence mode | `warn`: slower starts, first steps can stall | `sudo nvidia-smi -pm 1` |
| the driver manages the GB300's memory (CDMM, driver 615 and newer) | `warn`: the file cache can fill GPU memory while the model loads | driver 615 or newer |
| the same NVIDIA driver on both | `warn` | install the same version |
| IOMMU in passthrough | `warn`: every transfer of the card and the GPU pays for address translation | `iommu.passthrough=1` (DGX OS's setting) |
| automatic NUMA balancing off | `warn`: it moves pages under the GPU and the card, which stalls them now and then | `numa_balancing=disable` on the kernel's command line |
| `init_on_alloc=0` on the kernel's command line | `note`: slightly slower starts | DGX OS's setting |
| 64 KiB memory pages (NVIDIA's `-64k` kernel) | `warn`: not what it was built and measured on | DGX OS's default kernel |
| the CPU governor | `note` if not `performance` | `sudo cpupower frequency-set -g performance` |
| systemd-logind's RemoveIPC | `warn`: when your last login session ends, logind deletes your files in `/dev/shm`, where the engine keeps its link to the RTX PRO 6000; a running engine would fail | `sudo loginctl enable-linger $USER` (or `RemoveIPC=no` in `/etc/systemd/logind.conf`) |
| Docker, with CDI names for the GPUs | `PROBLEM` without them | the NVIDIA Container Toolkit; `sudo nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml` |
| the same vLLM image on both | `PROBLEM` | `docker pull vllm/vllm-openai:kimi-k31` on both |
| the clock synchronized, and the two clocks within a second | `warn`: the logs do not line up | `sudo timedatectl set-ntp true` |
| 450 GiB of memory (465 with `CONTEXT=1M`) | `PROBLEM` under it | |
| the KDA input projections' folder (`inproj/` beside the stripped model, or `K31_INPROJ_DIR`), on both stations | `note` when it is not there (1.6's rounding); `warn` on one station only (both run 1.6's rounding); `PROBLEM` for different folders on the two stations, or a named one without `manifest.json` | the line's download; `./duo.sh sync --data` copies it to the other station |
| room for the shelf (since 1.6): 52 GiB beside the engine's memory limit | `note` under it: a smaller shelf, long prompts less close; `PROBLEM` for a `SHELF_GB` given with `CONTEXT=1M` or 16,384-token pieces | free memory, or `SHELF_GB=0` ([CPU memory](#cpu-memory-and-the-shelf)) |
| the model files of `config.env`; the record store's 92 layers; the files of `MANIFEST.sha256` | `PROBLEM` if missing | download again: it fetches only what is missing |
| a record store that holds only part of the experts (its other records are holes) | `note`: that station serves together, not alone; `PROBLEM` if `ALONE` lets it go on alone | `ALONE` in `pair.env`: the check says which value fits |
| the model drive's read speed (2 seconds of reads, skipped while an engine runs) | `warn` under 3 GB/s, `note` under 6: experts arrive late, slower and less close | a local Gen5 NVMe drive, nothing else using it |

After `./duo.sh up`, and in `./duo.sh status`, each engine says which path its GPU memory takes across the cable:
Data Direct, or the plain path through the CPU's PCIe link.

## Model files

Both stations need derpk31pro's files: the stripped checkpoint, the record store (packed scales, `hi2-k2`), the drafter
and the average-output tables. Download them on one station, as derpk31pro's Getting started says, then copy them to
the other one over the cable:

```bash
./duo.sh sync --data          # about 1.6 TB; at the drives' speed, a few minutes
```

It copies the folders that `config.env` names to the folders that the other station's `config.env` names (the same
ones if it has none), in 8 parallel streams over each cable, and checks the receiving drive's free space first. A copy
that stopped part way goes on where it stopped when you run it again. rsync checks every file it copies, and for a
Hugging Face download it then checks every file there against `MANIFEST.sha256`. `--pull` copies from the other
station to this one; `--dry-run` shows the plan. It refuses to send a record store that holds only part of the experts.

With `K31_EXACT_SRC=store` in a station's `config.env` the engine reads everything from the record store, and the
official checkpoint (1.56 TB) can be deleted from that station.

Both stations must hold the same files. The engines compare what they compute in every step, so a difference shows up
at once, as `inputs unlike the other station's` in `./duo.sh status`.

Since 1.7 the model data's `inproj/` folder (13 GB: the first projection of each linear-attention layer, made ahead
of time) is read once at each start: each engine checks every file against the folder's `manifest.json`, and a sample
of the model's own weights against it. A damaged or partial copy, or a folder made for another checkpoint, stops the
start with a message that names the file or the layer: download it again (`hf download` fetches only what is
missing). The engines look for it beside the stripped model (`K31_INPROJ_DIR` names another place; `0` turns it off).
Without it they start with 1.6's rounding and say how to get it. The two stations must load the same folder or
neither: `./duo.sh check` compares them (different folders: `PROBLEM`; the folder on one station only: `warn`, and
`./duo.sh up` then runs both with 1.6's rounding until the other has it), and the engines refuse to pair otherwise.

## Images

On by default; `VISION=0` in `pair.env` before `./duo.sh up` turns it off ([the settings](configuration.md#images-vision-on-by-default)).
Requests may carry images the OpenAI way:

```bash
curl -s http://127.0.0.1:8113/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "kimi-k3.1-pro",
  "messages": [{"role": "user", "content": [{"type": "text", "text": "What does this chart show?"},
    {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}}]}]}'
```

The service fetches a linked image itself (once, for both stations); a link it cannot fetch is answered with HTTP 400.
An image can also come inline, as a `data:image/png;base64,...` URL.

## Thinking effort

`reasoning_effort` takes `none` (no thinking), `low`, `high` and `max`. `medium`, which agent tools such as pi and
Hermes Agent send by default, is served as `high` (the model's chat template has no `medium`); `/duo/health` counts such
requests (`effort_mapped`).

## GPU memory

At rest each station's GB300 has about 11.1 GiB free (1.7: 11.3; 1.6: 10.7; 1.5: 13.5; 1.4: 15.2; 1.3: 10.8): the model,
the keys and values (a fixed amount, set at the start), the vision tower, the places where experts being read in land
and, since 1.5, room for its larger prompt pieces (up to 12,288 tokens) and for the other station's rows of a prompt
take the rest, and since 1.6 the shelf keeps 2.2 GiB of it from the first long prompt on
([below](#cpu-memory-and-the-shelf)). Since 1.4 the keys and values of the small model that guesses words ahead sit in
pinned CPU memory instead (9.06 GiB a station, set aside in under a second at the start). Reading a long prompt takes
working memory for a few seconds and gives it back afterwards, and 1.5 takes 1 to 3 GiB more of it than 1.4: a joined
last piece is larger, the step that picks what the attention looks at has more working memory, and the shared rows need
room. One prompt at a time, side by side on 2026-12-13, at least 7.5 GiB stayed free on either station with 1.5, against
10.2 with 1.4.1's settings. With 1.6, side by side on 2026-12-15, 4.6 to 5.1 GiB stayed free at the lowest station (two
starts), against 8.2 with 1.5's settings; about 2 GiB of the difference is the shelf's, which `SHELF_GB=0` gives back.
With 1.7, side by side on 2026-12-15, 5.8 GiB stayed free at the lowest station, against 4.9 with 1.6's settings; with
1.8, on 2026-12-16, 5.6 GiB against 5.8 with 1.7.1's. Measured on 2026-12-12 with 1.4 and images on (not again since),
the least free memory on either station while several prompts were read at once was:

| at once | 1.4 | 1.3 |
|---|---|---|
| 8 text prompts of about 15,500 tokens | 9.4 GiB | 4.8 GiB |
| 8 text prompts of about 32,000 tokens | 9.2 GiB | 4.6 GiB |

(1.4's column was measured side by side with 1.3's layout, which read 4.8 and 4.9 GiB in the same steps.)

The peak comes from reading prompts in pieces of 8,192 tokens, with or without images: in 1.1, which kept 0.7 GiB more
free, 8 large images (4000x3000, about 15,500 tokens each) at once peaked within 0.3 GiB of 8 text prompts of the same
length, and 8 small images left 6.9 GiB free. With `VISION=0` the keys and values get their 2 GiB back and the vision
tower's 0.83 GiB is not loaded, so about 1.2 GiB less stays free (from the start's memory; not measured at the peak).

## CPU memory and the shelf

Since 1.6 each station keeps the two low bits of its own experts that only CPU memory holds, in the layers where a 2-bit
copy costs the most, so that the pieces of a long prompt read those experts as the official model has them
(`SHELF_GB=auto`, the lo2 shelf). The engine sizes it once its start is over, to what the host then has while 20 GiB
stay available, up to 52 GiB (layers 72-92 first, then from 48 on), and its memory limit grows by as much. On the
release panel's stations each shelf held 52.0 GiB, and 38 to 44 GiB of CPU memory stayed available after the start. A
host with less memory gets a smaller shelf of whole layers, from 72 on: `./duo.sh check` says so beforehand, and the
engine's log at the start (`lo2 shelf: ... GiB of 52`); long prompts then gain less closeness. `./duo.sh up` ends with
each station's shelf line. `SHELF_GB=0` turns it off; `SHELF_GB=N` asks for exactly N GiB, and the start stops with a
plain line if that does not fit. With `CONTEXT=1M` and with 16,384-token pieces the shelf is off (a line at the start
says so), and a `SHELF_GB` given there is refused. Inside 1.6, measured on 2026-12-15 with its copies off in one start
each, it buys little: without it the 32K prompts' first tokens came 1.4% later and their pieces took 3.6% longer (at
128K no difference), and the long texts' KLD moved within run-to-run noise (0.0272 with it, 0.0276 without). It costs
2.2 GiB of GPU memory, a scratch of 258 records (2,286 MiB) for the halves a piece carries, made at the first piece that
carries any and kept from then on, and the pinned CPU memory above. It stays on by default, as measured; `SHELF_GB=0`
gives both back.

## Long conversations

With `CONTEXT=1M` each engine keeps the keys and values of the small model that guesses words ahead in pinned CPU memory
in 16 bits, as 1.3 did: 24 GiB a station (26 GiB with `KV_FORMAT=fp8i4`; 12 GiB with `KV_DRAFT=fp8`), set aside in about
a second at the start, and the engine's memory limit is 445 GiB (447), against the default's 430 and its shelf's up to
52 GiB (off with `CONTEXT=1M`). On 2026-12-12 each station still had 72 to 74 GiB of CPU memory available after the
start, and a start took 12 minutes (11 without). GPU memory with 1.5: 8.8 GiB free at rest, at least 2.2 GiB while a
prompt of a million tokens is read (1.4.1: 9.4 and 3.6; side by side on 2026-12-13). 1.5's joined last pieces are
refused with `CONTEXT=1M`: they would not fit.

A station that goes on alone reads the conversations under way again. For a long one that takes minutes:
`K31_DUO_FAILOVER_KEEP=N` (N > 0) has it start from its own cache, less each conversation's last N blocks of 16,384
tokens. At 512K tokens with N = 3 the answer under way paused for 108 s and then finished on the remaining station.

## Starting and stopping

| command | what it does |
|---|---|
| `./duo.sh up` | checks both stations, copies and builds the code if it changed, starts both engines, then the service |
| `./duo.sh status` | shows how it is doing |
| `./duo.sh logs service`, `logs here`, `logs other` | the last lines of the service's log, or an engine's |
| `./duo.sh down` | stops everything on both stations |
| `./duo.sh restart` | down, then up |

A start takes 10 to 15 minutes: each engine reads about 550 GB from its drive. It ends with requests of the service's
own, which take a few seconds; the first time on a station they compile code for the GPU, for about ten minutes more.
`./duo.sh sync` gives a station whose cache of compiled code is empty the other station's, so once one station
has started, the other's first start skips most of that.
Clients that ask before that is over get HTTP 503 and should try again.

Nothing starts by itself when a station boots. Run `./duo.sh up`.

## What status says

```
serving, both stations as one; http://127.0.0.1:8113
  requests     214 so far, 2 running, 0 failed
  agreement    212 answers alike on both stations, 0 not; left the lockstep 0 times
  this station       up; 48210 steps together, 0 messages lost, 0 inputs unlike the other station's
  the other station  up; 48210 steps together, 0 messages lost, 0 inputs unlike the other station's
```

- **agreement**: both stations write every answer; the service compares the two. The second number should stay 0.
- **left the lockstep**: how often the stations stopped working as one (a failure, or inputs that differed) since the
  service started.
- **messages lost**: steps in which a station gave up waiting for the other.
- **inputs unlike**: messages whose fingerprint did not match the receiver's own. Should stay 0.
- **after the other station left**: after a station fails, or a mismatch sends both home, the station left behind
  counts a few more lost messages and unlike tables: its receives already under way give up and read old slots. They
  are expected, not a fault, and never send a station home; the two counts before it cover only the steps the stations
  took together.

`curl http://127.0.0.1:8113/duo/health` gives the same and more as JSON. Its `ready` is true when requests are
accepted.

## When something fails

| what happens | what the service does | what you do |
|---|---|---|
| a station stops, or the cable is pulled | after about a second the other station goes on alone: it reads the conversations under way again, which takes as long as reading prompts of their length, and their answers continue | `./duo.sh restart` when both are back (10 to 15 minutes) |
| the two stations' inputs differ once | the same on one station; new requests wait up to a minute for those answers to end, then both start together again | nothing, if it is rare; if it repeats, see the next section |
| an engine cannot finish the broken step's GPU work, or cannot empty its cache of saved prompts, after the stations part (since 1.9.1; its log says `K31_DUO_MODES: ... could not be drained` or `could not be reset`) | that engine stops rather than serve on; the other station goes on alone, as when a station stops | `./duo.sh restart`; if it repeats, report it with the logs |
| quality mode: a station's CPU workers stop or stall (since 1.9.1 its log says `WARNING late tier: the Grace pool is down` or `stuck` at once, again each minute while it lasts, and when they serve again) | until they serve again, that station's corrections are left out on both stations alike: the answers stay in step, less close to the official model | look for other work on the station's CPU cores from 24 on; `./duo.sh restart` if it does not end |
| the service (not an engine) stops | it starts again by itself; requests under way at that moment are lost | nothing |
| an engine does not start | `./duo.sh up` shows the last lines of its log and stops the other one | fix what they say |

A station goes on alone only if its own record store holds every expert. If one station's does not, say so in
`pair.env` (`ALONE=here` or `ALONE=other`); when the complete one fails, the service stops.

## Problems and what to do

| you see | likely cause | what to do |
|---|---|---|
| `./duo.sh check`: the address does not answer | cable, or an address missing on one end | [Connecting the stations](#connecting-the-stations) |
| `./duo.sh check`: not to 9,000-byte frames | MTU 1500 on one end | set MTU 9000 on both; it works without, slower |
| `./duo.sh check`: no RDMA (RoCE v2) port has the address | the address is on an ordinary network port, or on none | move it to the ConnectX-8 port with the cable |
| an engine waits at its start (`accept A on port`, `connect to B`) | the other engine is not that far yet, or a firewall drops connections on the direct link | wait; allow ports 18114 to 18117 on the link's addresses |
| `messages lost` grows by one now and then | something on one station holds its GPU or CPU up for over a second | look for other work on the stations; a larger `K31_LS_TIMEOUT_MS` hides it |
| `inputs unlike` above 0 | the stations compute differently: different model files, images or builds | `./duo.sh sync`, the same vLLM image on both, compare the files' sizes |
| before 1.7.1: `inputs unlike` and `left the lockstep` go up now and then, at a conversation's next turn, and the next prompts read slower for a while | a prompt one token longer than a multiple of 64 tokens: its answer filled the cache with copies of a later state under the prompt's own place, and the next turn started from one of them (the stations' inputs then differ: they part, the cache is emptied, and the conversations under way are read again); the copies also pushed other conversations' saved prompts out of the cache | upgrade to 1.7.1 |
| after one station went on alone and the two joined again, `left the lockstep` keeps growing and the service's log says `the sampling head's exchange failed` | before 1.4.1: the stations' message slots for the sampling head out of step after joining again | upgrade to 1.4.1; until then `./duo.sh restart` |
| slow answers | another program uses a GPU or the model drive; the drive is slow (the engine's log says so) | stop it; see [derpk31pro](https://github.com/chronarion/derpk31pro#if-the-log-warns-about-the-model-drive) about drives |
| `./duo.sh up` stops at once, and the lines it shows name a setting that "needs" something or "is not offered" | a combination this release does not run: the rows split (`K31_PROMPT_ROWS_SPLIT=1` or `dsa`) on one cable, or `kda` alone; with `CONTEXT=1M` a joined last piece, 16,384-token pieces, more promotions or a `SHELF_GB`; 16,384-token pieces with more promotions, with `K31_RES_PROMPT_NOW=0` or with a `SHELF_GB` | leave the setting out, or do as the line says ([the settings](configuration.md#engineprofilesduoenv-how-the-engines-run)) |
| an engine stops at its start: `K31_LS: the peer's configuration ... is not this station's`, `K31_LS_VSPLIT: the peer's configuration ... is not this station's`, or `the peer's rows region ... is not this station's` | the two engines run different settings or versions: a `K31_...` line in one station's `config.local.env`, or one station not yet updated (a 2.0 station does not pair with one of an earlier release, nor a 1.9.1 station with one before it) | `./duo.sh sync`; give engine settings in the environment of `./duo.sh up`, which passes them to both |
| quality mode stops at its start: `K31_LATE=1 with K31_LS_WORD=...`, or `K31_LATE with the lockstep needs K31_DUO_MODES=1 and K31_LS_ADMIT=1` | since 1.9.1: quality mode with the one-write messages, which it was not checked with, or without the two settings that part the stations after a fault | leave `K31_LS_WORD`, `K31_DUO_MODES` and `K31_LS_ADMIT` to the profiles |
| each engine's log says `K31_LS: RDMA writes from B into A placed in order (...): libibverbs: no guarantee (caps 0; ...)` (or `from A into B`), one line for each queue pair (since 2.0: the lockstep's, the second cable's, the head's), and `NOT ESTABLISHED by libibverbs on this queue pair` | since 1.9.1 each station logs at start whether its network card promises to write each message in order; on these stations the RDMA library always answers no, without asking the card. Since 2.0 the same line gives the card's own answer (`the card: ...`), read through DEVX on the queue pair or on a probe one of the same port: information only | nothing: it is expected ([what it means](release-architecture.md#leaving-the-lockstep)) |
| an engine stops at its start: `K31_LS_REQUIRE_ORDER=1: the queue pair to ... does not place RDMA writes in order as whole messages` | `K31_LS_REQUIRE_ORDER=1` asks for that promise, which the RDMA library never gives on these stations | leave `K31_LS_REQUIRE_ORDER` unset: here it always refuses |
| an engine stops while reading a long prompt, its log says `CUDA out of memory` | another program holds GPU memory: since 1.5 a prompt takes 1 to 3 GiB more while it is read and 1.6 another 3 to 3.6 (about 2 of them the shelf's), and with `CONTEXT=1M` only about 2 GiB stay free at a million tokens | stop the other program; `SHELF_GB=0 K31_PROMPT_JOIN=0 K31_INDEXER_LOGITS_MB=512 ./duo.sh up` gives back most of the difference |
| prompts read slower than the README says | one cable: the rows split of 1.5 needs a second one | [a second cable](#a-second-cable) |
| prompts read several percent slower than the README says, on stations that have started the engines many times without a reboot | the hosts' memory after many starts: 2.0's release panel, run after a long day of starts, read 128K prompts at 6,357 tokens a second instead of 6,958 | `./duo.sh down`; on each station `sync && echo 3 \| sudo tee /proc/sys/vm/drop_caches && echo 1 \| sudo tee /proc/sys/vm/compact_memory` (it drops the page cache and compacts memory); `./duo.sh up` |
| the engine's log says `lo2 shelf: ... GiB of 52` or `none of 52 GiB fits` | too little CPU memory was available at the start for the whole shelf: another program, or a host under 512 GB | free CPU memory and start again, or `SHELF_GB=0` ([CPU memory](#cpu-memory-and-the-shelf)) |
| an engine stops at its start: `K31_SHELF: the lo2 shelf (SHELF_GB=...) does not fit in host memory now` | `SHELF_GB` asks for more than the host has available | the line names a size that fits; `SHELF_GB=auto` sizes it to the host |
| `./duo.sh up` stops: `KV_HOST_GB=...: a KV store in CPU memory is not available with two stations yet` | `KV_HOST_GB` set in the environment (derpk31pro's setting) | leave it unset |
| both engines stop with `No free indices` | before 1.6: conversations that ended while a prompt waited for room in the cache kept their places | upgrade to 1.6; until then `./duo.sh restart` |
| requests with `reasoning_effort` `medium` fail with HTTP 500 | before 1.6: the model takes `low`, `high` and `max` only | upgrade to 1.6, or send `high` |
| an engine stops at its start with a message about the KDA input projections' folder (a file's size or checksum, or a layer) | a damaged or partial copy of `inproj/`, or one made for another checkpoint | download it again (`hf download` fetches only what is missing), or `K31_INPROJ_DIR=0` for 1.6's rounding |

Where the logs are: `./duo.sh logs ...` while it runs; `state/logs/` on each station afterwards.

Reporting a problem: the output of `./duo.sh check` and `./duo.sh status`, and the last 200 lines of `./duo.sh logs
service`, `logs here` and `logs other`, in an [issue](https://github.com/chronarion/derpk31duo/issues).

## Updating

```bash
./duo.sh down
git pull
./duo.sh up        # copies the new code to the other station and builds it on both
```

From 1.7 or later to 1.9.1 that is all. Both stations must run the same release: since 1.9.1 a station does not pair
with one of an earlier release, and `./duo.sh up` copies the new code to the other station. From 1.6, also fetch the
model data's `inproj/` folder (13 GB, new in 1.7) into the model data's folder on one station, then copy it to the
other:

```bash
hf download chronarion/Kimi-K3.1-Pro-derpk31pro --include "inproj/*" --local-dir /models/k31-derpk31pro
./duo.sh sync --data
```

Without it 1.7 and later start as 1.6 did, and the log and `./duo.sh check` say how to get it.

## Who can reach it

- The service listens on `SERVE_HOST:SERVE_PORT`, by default only for programs on the same station. `SERVE_HOST=0.0.0.0`
  opens it to your network. It has no password: put it behind something that has one before opening it further.
- The engines listen only on the direct cable's addresses (ports 18114 to 18117).
