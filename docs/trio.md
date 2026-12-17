# derpk31trio: Three DGX Station GB300s in a $K_3$ Triangle Mesh

[Overview](#overview) · [Cabling topology](#cabling-topology) · [Canonical IPs, subnets, and ports](#canonical-ips-subnets-and-ports) · [Step-by-step bring-up](#step-by-step-bring-up) · [Pre-hardware verification checklist](#pre-hardware-verification-checklist) · [Failover and recovery](#failover-and-recovery) · [3rd-station arrival benchmark and quality capture plan](#3rd-station-arrival-benchmark-and-quality-capture-plan)

---

## Overview

**derpk31trio** extends `derpk31duo`'s deterministic lockstep from two DGX Station GB300s to **three stations (`A`, `B`, `C`)** wired in a switchless $K_3$ triangle mesh (`K31_LS_RANKS=3`, `PROFILE=trio`).

All three stations run the same model forward on the same batch in lockstep and partition the 82,432 routed experts (92 MoE layers × 896 experts/layer) uniformly across ranks (`K31_LS_SPLIT=uniform:3`, owner table checksum `a94b0bced444fe28`):

| Metric | Per station | Across 3 stations (`A` + `B` + `C`) | Share of 82,432 experts |
|---|---|---|---|
| Owned experts (`rank-pass1-own-trio-{A,B,C}.json`) | `27,543` (`A`) / `27,307` (`B`) / `27,582` (`C`) | `82,432` | `100.0%` |
| Exact HBM resident experts (`hbm-map-trio.json`, MXFP4) | `9,354` | `28,062` | `34.0%` |
| RTX PRO 6000 band (`band-map-trio.json`, 2-bit records) | `11,170` | `33,510` | `40.7%` |
| **Combined GPU residency (HBM + RTX band)** | **`20,524`** | **`61,572`** | **`74.7%`** |
| Grace CPU memory bank (`K31_BANK_OWN=1`, `K31_BANK=300`) | `~235 GB` (all owned experts; `K31_BANK_MAP` unset) | `~705 GB` | `100%` of owned |

Key properties of `engine/profiles/trio.env`:

- **Zero residency overflow on every rank**: `hbm-map-trio.json` clamps layers 91 and 92 to 260 rows (redistributing 164 rows across layers 1–90), and `band-map-trio.json` caps every layer at $\min_r \text{owned}_r - \text{hbm}$, so every HBM and RTX band slot holds a distinct owned expert on all three stations.
- **Full 3-way sharded decode & prefill stack**: shared experts split into thirds (`2,048` units/station), KDA decode head-groups and DSA chain heads split into thirds (`32` heads/station), vocabulary head and drafter sharded (`57,344 / 57,344 / 49,152`), and sparse prompt attention split by rows across the three stations (`K31_PROMPT_ROWS_SPLIT=dsa` enabled by default over the full-mesh links).
- **Fail-closed guards**: `K31_LS_DEV2` is refused (each peer link is bound via `@dev[:gid]` in `K31_LS_PEERS`) and `K31_PROMPT_ROWS_SPLIT=kda|1` is refused (`dsa` or `0`/`off` only for $N > 2$). 1.8's copy drafts (the two-station profile's default) are refused too: `DRAFTS` above 4, `K31_COPY`, `K31_DRAFTS_PLAIN`, `K31_DRAFTS_SEG` and a drafts table above 4 (measured with two stations only; [copy drafts](../README.md)). So are 1.8's prompt landings beside the attention and their cap (also the two-station profile's default): `K31_RES_PROMPT_BESIDE` and `K31_RES_PROMPT_SUB_LAND` (measured with two stations only; [configuration](configuration.md)); unset or 0, the landings are 1.7.1's.
- **Bit-identical cross-station determinism**: because IEEE-754 floating-point addition is non-associative for $N \ge 3$, every cross-station reduction accumulates wire-rounded operands in strict global-rank order `0 -> 1 -> 2` in FP32 with explicit `__fadd_rn` and a single final BF16 round. See [docs/nway-reduction.md](nway-reduction.md) for the full reduction contract and adversarial verification vectors.

---

## Cabling topology

Each DGX Station GB300 has one dual-port 400 Gb/s ConnectX-8 NIC (`mlx5_0`, `mlx5_1`). Three direct 400 Gb/s QSFP cables form a switchless $K_3$ triangle so every station connects directly to both peers, with ordinary management Ethernet used for `ssh` and client API access:

```text
                      Station A (ROLE=A, coordinator)
                      OpenAI API: 127.0.0.1:8113
                      HTTP/CTL:   10.10.12.1:18114 / :18115
                       / [mlx5_0]             [mlx5_1] \
                      /  10.10.12.1/30   10.10.13.1/30  \
                     /                                   \
           400G QSFP (A-B)                           400G QSFP (A-C)
           port 18116                                port 18116
                   /                                       \
                  / 10.10.12.2/30             10.10.13.2/30 \
                 /  [mlx5_0]                       [mlx5_0]  \
       Station B (ROLE=B) ------- 400G QSFP (B-C) ------- Station C (ROLE=C)
       HTTP/CTL: 10.10.12.2        port 18117             HTTP/CTL: 10.10.13.2
       :18114 / :18115     [mlx5_1]          [mlx5_1]     :18114 / :18115
                           10.10.23.1/30  10.10.23.2/30

  Management Ethernet (separate NIC): ssh A -> B (SSH_B), ssh A -> C (SSH_C)
```

Each station uses both ConnectX-8 ports (one dedicated port per peer cable, zero switch). Do not assign overlapping subnets across edges; `./duo.sh net` and `./duo.sh check` verify distinct ports and non-overlapping subnets automatically.

---

## Canonical IPs, subnets, and ports

`trio.example.env` and `duo/netplan.py --mesh A,B,C` use non-overlapping `/30` subnets and canonical edge rendezvous ports `MEET_PORT + min(rank_i, rank_j)` (with `ENGINE_PORT=18114`, `CTL_PORT=18115`, `MEET_PORT=18116`), where the higher-rank endpoint of each edge listens (`accept`) and the lower-rank endpoint connects:

| Edge | Subnet (`/30`) | Lower-rank end | Higher-rank end (accepter) | Rendezvous port |
|---|---|---|---|---|
| `A-B` (ranks 0–1) | `10.10.12.0/30` | `LINK_A_B=10.10.12.1` | `LINK_B_A=10.10.12.2` | `18116` (`10.10.12.2:18116`) |
| `A-C` (ranks 0–2) | `10.10.13.0/30` | `LINK_A_C=10.10.13.1` | `LINK_C_A=10.10.13.2` | `18116` (`10.10.13.2:18116`) |
| `B-C` (ranks 1–2) | `10.10.23.0/30` | `LINK_B_C=10.10.23.1` | `LINK_C_B=10.10.23.2` | `18117` (`10.10.23.2:18117`) |

Coordinator-facing engine endpoints (`front.py` on `A` talks to each engine over its direct link to `A`):

| Station | `HOST` | HTTP (`ENGINE_PORT`) | Control (`CTL_PORT`) | `K31_RANK` |
|---|---|---|---|---|
| `A` | `10.10.12.1` | `http://10.10.12.1:18114` | `http://10.10.12.1:18115` | `/rank/rank-pass1-own-trio-A.json` |
| `B` | `10.10.12.2` | `http://10.10.12.2:18114` | `http://10.10.12.2:18115` | `/rank/rank-pass1-own-trio-B.json` |
| `C` | `10.10.13.2` | `http://10.10.13.2:18114` | `http://10.10.13.2:18115` | `/rank/rank-pass1-own-trio-C.json` |

Canonical `K31_LS_PEERS` (assembled automatically by `duo.sh _engine_mesh` in ascending peer-rank order using `duo/rdmaaddr.py` to discover each port's local RDMA device and RoCE v2 GID index; shown with example `mlx5_0:3` / `mlx5_1:3`):

| Station | `K31_LS_PEERS` |
|---|---|
| `A` | `B=10.10.12.2:18116@mlx5_0:3,C=10.10.13.2:18116@mlx5_1:3` |
| `B` | `A=10.10.12.2:18116@mlx5_0:3,C=10.10.23.2:18117@mlx5_1:3` |
| `C` | `A=10.10.13.2:18116@mlx5_0:3,B=10.10.23.2:18117@mlx5_1:3` |

Allow TCP/RDMA traffic on ports `18114–18117` on all direct-link interfaces if a host firewall is active.

---

## Step-by-step bring-up

Run all `duo.sh` commands from the coordinator station (`A`). Prerequisites on all three stations:

- DGX Station GB300 with RTX PRO 6000 Blackwell, 450 GiB+ CPU memory (`465 GiB+` for `CONTEXT=1M`), fast local Gen5 NVMe (~1.6 TB free).
- Identical NVIDIA driver (615+) and identical `vllm/vllm-openai:kimi-k31` Docker image on `A`, `B`, and `C`.
- Passwordless `ssh` from `A` to `B` and `C` (`ssh-copy-id station-b`, `ssh-copy-id station-c`).
- `sudo loginctl enable-linger $USER` on all three stations (prevents `systemd-logind` from removing `/dev/shm` IPC files on logout).

### 1. Configure `trio.env` and `config.env`

```bash
cp trio.example.env trio.env         # set SSH_B, DIR_B, SSH_C, DIR_C, ALONE, and link IPs
cp config.example.env config.env     # set MODEL, HI2_DIR, DRAFT, MEANS_DIR
```

> **Note:** If a `pair.env` also exists in the repository root, `duo.sh` reads `pair.env` by default unless `PROFILE=trio` or `CLUSTER_ENV=trio.env` is set in the environment (or remove/rename `pair.env`).

### 2. Sync code and build native libraries on all three stations

```bash
./duo.sh sync
```

This copies the repository (and `config.env` to any station that does not yet have one), builds the native libraries in parallel on `A`, `B`, and `C`, and propagates compiled GPU kernel caches (`deep_gemm`, `triton`, `flashinfer`, `torch_ext`) from any station that already has them.

### 3. Configure the three direct cables

```bash
./duo.sh net                         # inspect NetworkManager commands & canonical K31_LS_PEERS for A, B, C
./duo.sh net --apply                 # apply MTU 9000, pause frames (rx/tx on), and /30 profiles with sudo (prompts first)
```

To generate an offline address plan (text, env vars, or Netplan v2 YAML) before cabling:

```bash
python3 -I duo/netplan.py --mesh A,B,C --format text   # or --format env / --format yaml
```

### 4. Copy model files to `B` and `C` over the direct cables

```bash
./duo.sh sync --data                 # sequential: A -> B, then A -> C over 10.10.12.2 and 10.10.13.2
./duo.sh sync --data --parallel 2    # concurrent: A -> B and A -> C simultaneously
```

Targeted options:

```bash
./duo.sh sync --data --dry-run       # print stream plans without copying
./duo.sh sync --data --to C          # sync only station C (e.g. when adding the 3rd station to an existing pair)
./duo.sh sync --data --pull --from B # pull a whole store from a single peer onto A
```

(`--pull` requires a single `--from ROLE` source station and refuses multiple targets.)

### 5. Run full-mesh preflight checks

```bash
./duo.sh check
```

Verifies every station (`A`, `B`, `C`) and compares across all three: identical vLLM image, NVIDIA driver, `VISION` / `CONTEXT` / `KV_FORMAT` / `KV_DRAFT` agreement, per-edge MTU (9000) and link speed (400 Gb/s) symmetry on `A-B`, `A-C`, and `B-C`, distinct ConnectX-8 ports, jumbo-frame (`-s 8972`) pings, `ALONE` vs whole record stores, and clock skew (`<= 1.0 s`). Fix any `PROBLEM` lines before starting.

### 6. Verify Data Direct on all three stations

For full ~390 Gb/s GPU-direct RDMA (~7 µs vs ~9 µs through the CPU PCIe root), enable Data Direct once per station (requires a reboot):

```bash
sudo apt install doca-basic-userspace
sudo rdma_topo write-grub-acs
sudo reboot
sudo rdma_topo check
```

`./duo.sh check` confirms Data Direct on each station, and `./duo.sh status` reports `Data Direct on all N regions` once engines are running.

### 7. Verify all three cables with pairwise `duo_ping`

Before the first 3-station launch, validate RDMA latency and zero data corruption on each edge (`A-B`, `A-C`, `B-C`). Find each station's device and RoCE v2 GID index with `python3 -I duo/rdmaaddr.py --list`, then run the accepter (`b`) first and initiator (`a`) second on each edge:

```bash
# Edge A-B (10.10.12.0/30)
# On B:
GPU=<B_GB300_UUID> duo/dp.sh b --bind 10.10.12.2 --dev mlx5_0 --gid 3 --quick
# On A:
GPU=<A_GB300_UUID> duo/dp.sh a --peer 10.10.12.2 --dev mlx5_0 --gid 3 --quick

# Edge A-C (10.10.13.0/30)
# On C:
GPU=<C_GB300_UUID> duo/dp.sh b --bind 10.10.13.2 --dev mlx5_0 --gid 3 --quick
# On A:
GPU=<A_GB300_UUID> duo/dp.sh a --peer 10.10.13.2 --dev mlx5_1 --gid 3 --quick

# Edge B-C (10.10.23.0/30)
# On C:
GPU=<C_GB300_UUID> duo/dp.sh b --bind 10.10.23.2 --dev mlx5_1 --gid 3 --quick
# On B:
GPU=<B_GB300_UUID> duo/dp.sh a --peer 10.10.23.2 --dev mlx5_1 --gid 3 --quick
```

Expect `~7 µs` half-RTT with Data Direct (`~9 µs` plain) and `0` bad or late words on all three edges.

### 8. Launch, monitor, and manage the trio

```bash
./duo.sh up                          # starts A, B, C engines (10–15 min) + front.py + warm-up
./duo.sh status                      # lockstep state, agreement, per-station tallies, Data Direct paths
./duo.sh logs A                      # coordinator engine log (or `logs here`)
./duo.sh logs B                      # station B engine log
./duo.sh logs C                      # station C engine log
./duo.sh logs service                # front.py service log
./duo.sh down                        # stops front.py and all three engines
./duo.sh restart                     # down, then up
```

The OpenAI-compatible API listens on `http://127.0.0.1:8113` (model name `kimi-k3.1-pro`). For 1M-token context across all three stations, set `CONTEXT=1M` in `trio.env` or in the environment of `./duo.sh up` (`KV_BYTES` increases to 22 GiB, `KV_DRAFT=bf16`, `K31_PROMPT_JOIN` is disabled, `K31_RES_PROMPT_NB=0`, and `K31_PROMPT_ROWS_SPLIT=dsa` stays active).

### N-way diagnostic helpers

All five inspection scripts accept three (or more) station files directly:

- `python3 -I duo/lsdump.py ls-dump-A-*.bin ls-dump-B-*.bin ls-dump-C-*.bin` — classifies real vs padding row diffs against rank `A`.
- `python3 -I duo/lsstamps.py ls-stamps3-A.bin ls-stamps3-B.bin ls-stamps3-C.bin` — per-station waits and N-way joined latched layers.
- `python3 -I duo/lsphase.py ls-phase-A.bin ls-phase-B.bin ls-phase-C.bin [ls-stamps3-*.bin]` — per-station phase mean/sd and `max - min` spread.
- `python3 -I duo/reslayers.py res-layers-A.npz res-layers-B.npz res-layers-C.npz` — per-layer and overall `max/min` picks and MegaMoE experts/call imbalance.
- `duo/status.py` — rendered by `./duo.sh status` for `LOCK`, `HOMES`, `HOMES-AB`/`AC`/`BC`, `SOLO-X`, and `DOWN`.

---

## Pre-hardware verification checklist

Every layer of the 3-station stack can be verified before the third GB300 arrives:

1. **Full CPU test suite** (runs every `test_*_cpu*.py` inside the serving image, plus `test_datasync_cpu.py` on the host):
   ```bash
   bash duo/run_cpu_tests.sh
   ```
   Key N-way CPU tests covered: `duo/test_trio_ops_cpu.py`, `duo/test_mesh_net_cpu.py`, `duo/test_datasync_cpu.py`, `duo/test_front_nway_cpu.py`, `duo/test_status_cpu.py`, `engine/tests/test_duo_maps_cpu.py`, `engine/tests/test_owner_nway_cpu.py`, `engine/tests/test_lsadmit_nway_cpu.py`, `engine/tests/test_lockstep_nway_cpu.py`, `engine/tests/test_part3_nway_cpu.py`.

2. **3-station full-stack CPU simulator** (real vLLM API server, scheduler, `lsadmit`, `duomode`, and `front.py` with 3 simulated engines):
   ```bash
   SIM_RANKS=3 bash duo/sim/run.sh
   ```
   Exercise failover paths as well (`SIM_RANKS=3 SIM_KILL=A`, `SIM_RANKS=3 SIM_KILL=C`, `SIM_RANKS=3 SIM_LINK_FAIL=1`).

3. **Single-GPU N-way loopback suite** (runs $N = 3$ and $N = 4$ fan-out RDMA exchanges through ConnectX-8 loopback on a single GB300):
   ```bash
   # Inside the serving container with /duo, /duo-src, GPU, and /dev/infiniband mounted:
   python3 -I duo/test_xchg_nway.py       # Part 2: BF16/int8 fan-out exchange, canonical FP32 sum, desync & timeout
   python3 -I duo/test_upst_nway.py       # Part 2: fused staged up-projection (rows/ahead/land/flow)
   python3 -I duo/test_upmany_nway.py     # Part 2: multi-row fused up-projection (k_up_many_n)
   python3 -I duo/test_shared_nway.py     # Part 3A: shared expert thirds + HQ NU=2048
   python3 -I duo/test_kda_dsa_nway.py    # Part 3B–3C: KDA head thirds, DSA chain heads, i8rows/mxproj
   python3 -I duo/test_vsplit_nway.py     # Part 3D: vocab shards, verify1, draftcand, mlp0/draft_mlp
   python3 -I duo/test_prows_nway.py      # Part 3E: DSA prompt-row split across N ranks
   ```

---

## Failover and recovery

`duo/front.py` manages the 3-station cluster state machine (`START`, `LOCK`, `HOMES`, `HOMES-AB`/`HOMES-AC`/`HOMES-BC`, `SOLO-A`/`SOLO-B`/`SOLO-C`, `DOWN`):

| Event | State transition | Behavior | Recovery |
|---|---|---|---|
| All 3 stations healthy | `START -> LOCK` | Every request runs in deterministic lockstep across `A`, `B`, and `C`; client reads `A`'s stream while `front.py` verifies `A == B == C` bit-for-bit. | — |
| Non-primary station dies (`B` or `C`) | `LOCK -> HOMES-AC` or `HOMES-AB` | Front notifies surviving engines (`/home`); in-flight requests continue on `A` and cancel extra copies; new requests load-balance across surviving home-capable stations (`ALONE`). | `./duo.sh restart` once all 3 stations are healthy. |
| Primary station (`A`) dies mid-answer | `LOCK -> HOMES-BC` | **Single-splice**: each in-flight stream splices **at most once** onto the first surviving home-capable copy (`B`) at the exact character already sent to the client, and immediately closes `C`'s copy (surviving homes diverge once out of lockstep). New requests balance across `B` and `C`. | `./duo.sh restart` once `A` is back (note: if `A` itself hosts `front.py`, the host OS must still be up or only `A`'s engine failed). |
| Single-cable cut (e.g. `B-C` drops) or transient checksum mismatch | `LOCK -> HOMES` | Any missing peer hits `K31_LS_TIMEOUT_MS` (1,000 ms decode; 20,000 ms prompt), tripping all 3 engines to `HOME`. Running answers keep their single copy; new requests wait up to `HOLD_S` (60 s) for in-flight requests to drain. | **Auto-recovery**: once in-flight requests finish and all 3 engines report `paired` again (cable restored), `front.py` starts a new lockstep epoch (`HOMES -> LOCK`) automatically without restarting engines. If a cable remains down, all 3 stations continue serving as independent homes until fixed. |
| Two stations die (e.g. `A` and `C`) | `HOMES-XY -> SOLO-B` | Single surviving station serves alone if listed in `ALONE` (must hold a whole record store; otherwise HTTP 503). | `./duo.sh restart` when stations return. |
| All 3 stations down | `-> DOWN` | Service returns HTTP 503 (`all stations are down`). | `./duo.sh restart`. |

> **Note on `ALONE`:** Every station listed in `ALONE` (`all` by default in `trio.example.env`) must hold a whole 92-layer record store. If one station has a partial store, set `ALONE=A,B` (leaving out the partial station); `./duo.sh check` enforces this before launch.

---

## 3rd-station arrival benchmark and quality capture plan

When the third DGX Station GB300 (`C`) arrives and is cabled into the $K_3$ triangle:

1. **Cable & platform baseline**:
   - Complete steps 1–7 above (`sync`, `net --apply`, `sync --data --to C`, `check`, `rdma_topo check` on all 3 stations).
   - Capture pairwise `duo_ping --quick` half-RTT (µs) and bandwidth on `A-B`, `A-C`, and `B-C` (`0` bad/late words, Data Direct active on all 3).
2. **Smoke & 3-way determinism verification**:
   - Run `./duo.sh up` and record cold start time and warm-up time.
   - Verify `./duo.sh status` reports `serving, all 3 stations as one`, `Data Direct on all N regions` on `A`, `B`, and `C`, `0 not` in `agreement`, `0 messages lost`, and `0 inputs unlike peers'`.
3. **Throughput & prefill panel** (matching the 2-station README methodology through `http://127.0.0.1:8113` with `VISION=1`):
   - Decode throughput: `lil-bench` 30-second cells at temperature 1 for `1 / 2 / 3 / 4 / 8` concurrent conversations; compare directly against 2-station 1.8 (`134 / 218 / 278 / 339 / 468` tok/s).
   - Prompt prefill TTFT: `32K` and `128K` tokens cold after start (compare against 2-station 1.8's `7,017 / 6,970` tok/s), plus `512K` and `1M` tokens with `CONTEXT=1M` (compare against 2-station 1.5's `85 s / 184 s`, not measured since), recording minimum free GB300 HBM at peak on all three stations.
4. **Per-station load balance & lockstep wait profile**:
   - Enable `K31_RES_LAYER_DUMP=1` and `K31_LS_STAMPS=1` for a diagnostic run; inspect with `duo/reslayers.py res-layers-{A,B,C}.npz`, `duo/lsstamps.py ls-stamps3-{A,B,C}.bin`, and `duo/lsphase.py ls-phase-{A,B,C}.bin ls-stamps3-{A,B,C}.bin` to verify uniform expert load balance (`max/min` near 1.0) and minimal inter-station wait skew.
5. **Quality capture**:
   - Run derpk31pro's KLD harness on the 32 fixed answer texts and 6 × 32K long texts (overall, prompt rows, decode rows) to measure the KLD reduction from 74.7% GPU residency against 2-station 1.8 (`0.0264` answer / `0.0256` long text / `0.0308` prompt / `0.0214` decode) and 1-station baselines.
   - Run GPQA Diamond (198 questions, model card settings, 8 concurrent) against 2-station 1.2's (`188 / 198`, not run since).
6. **Failover drills**:
   - Stop engine `C` under load: verify `LOCK -> HOMES-AB` with zero failed client requests.
   - Stop engine `A` mid-stream: verify single-splice onto `B` with continuous token output and clean `HOMES-BC` transition.
   - Bounce the `B-C` link momentarily: verify `LOCK -> HOMES -> LOCK` automatic rejoin once the link returns, then `./duo.sh restart` back to clean 3-station `LOCK`.
