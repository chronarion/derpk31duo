# derpk31duo

A very fast way to serve Kimi K3.1 Pro on two DGX Station GB300s, each with an RTX PRO 6000.

The two stations run every conversation together. Each owns half of the model's experts and computes the ones it owns,
and a direct cable between the two carries the halves across. If one station fails, the other finishes every answer
alone. It is built on top of [derpk31pro](https://github.com/chronarion/derpk31pro), which runs the model on one DGX
Station, and of [vLLM](https://github.com/vllm-project/vllm).

## How fast and how close

| | one station, `default` | one station, `fast` | two stations |
|---|---|---|---|
| answering, one conversation (tokens per second) | 76 | 103 | 138 |
| answering, 2 / 3 / 4 / 8 conversations at once, together | 109 / - / 131 / - | 147 / - / 202 / - | 232 / 295 / 354 / 495 |
| reading a prompt of 32K / 128K tokens (tokens per second) | 3,830 / 4,066 | 3,821 / 4,049 | 6,289 / 6,110 |
| GPQA Diamond, of 198 questions | 186.3 | 188 | 188 |

| distance from the official model (KLD; lower is closer) | one station: derpk31pro 1.9, `default` | two stations |
|---|---|---|
| writing answers (32 fixed texts) | 0.0418 | 0.0346 |
| six long texts of 32K tokens | 0.0465 | 0.0377 |
| of these, the rows read as part of a prompt | 0.0599 | 0.0496 |
| of these, the rows produced one at a time | 0.0356 | 0.0280 |

Two stations are closer to the official model than one station's `default`: while writing answers, and since 1.2 also
over long texts, including the rows read as part of a prompt. 1.2 gets there by moving the experts a long prompt needs
into GPU memory while the prompt is being read.

1.4 keeps the keys and values of the small model that guesses words ahead in each station's CPU memory, in 8 bits, where
the GPU reads them in place. The conversations get 47% more room in GPU memory: 691,106 tokens instead of 469,099, so
2.6 conversations of 262,144 tokens fit at once instead of 1.8. And 4.4 GiB more GPU memory stays free: 15.2 GiB at rest
instead of 10.8, and at least 9.2 GiB instead of 4.8 while eight long prompts are read. In exchange, answers run 0.3 to
1.8% slower (one to eight conversations, measured side by side with 1.3's layout on 2026-12-12), and each station sets
aside 9 GiB of CPU memory for those keys and values. The experts in GPU memory are the same as in 1.2 and 1.3, so the
closeness does not change: 1.4's release panel measured KLD 0.0342 while writing answers and 0.0378 over the six long
texts. Prompt speed is as in 1.3: right after a start, 1.3's layout read 32K-token prompts at 5,648 to 6,290 tokens per
second over five starts on 2026-12-12, and 128K-token ones at 6,047 to 6,125.

The two-station speeds are 1.4's release panel's, of 2026-12-13, with images on: lil-bench through the service (30-second
cells at temperature 1, the mean of two runs; prompts timed to their first token, read right after the start). The
one-station speeds and GPQA Diamond are derpk31pro 1.8's as released (its README). The rest was measured on 1.2, whose
experts in GPU memory 1.4 keeps: the two stations' GPQA Diamond (1.2's release panel, 2026-12-12, at the model card's
settings with 8 questions at a time) and both KLD columns (derpk31pro's KLD harness with the same texts and prompts, on
2026-12-12: one of the two stations alone with derpk31pro 1.9, and both stations with derpk31duo 1.2). Failover
capacity, from 1.0's panel (2026-12-11): after one station's engine was stopped, the other one alone answered at 110 /
181 / 269 / 397 tokens per second with 1 / 2 / 4 / 8 conversations, reading the stopped station's half of the experts
from its drive as they were needed; this is not a one-station comparison, and the KLD was not measured while alone.

Older one-station KLD readings, from other trees: 0.0452 for `default` and 0.0896 for `fast` in derpk31pro 1.8's README
(its own harness, 2026-11-21); 0.041 and 0.071-0.073 with this harness on 2026-12-09.

## What you need

This needs **two DGX Station GB300s joined by a cable between their ConnectX-8 network cards**. It does not run on one
station (use derpk31pro), over ordinary Ethernet, or on other GPUs. On each station:

- an RTX PRO 6000 Blackwell in the second slot,
- a fast local NVMe drive with derpk31pro's model files (about 1.6 TB),
- 450 GiB of CPU memory (a DGX Station has 512 GB; `CONTEXT=1M` needs 465),
- the NVIDIA driver 615 or newer, the same version on both stations,
- Docker with the NVIDIA Container Toolkit, and the `vllm/vllm-openai:kimi-k31` image,
- ssh from the station you run `duo.sh` on to the other one.

The cable is one 400 Gb/s QSFP cable from a ConnectX-8 port on one station to the same port on the other, without a
switch. A second one makes reading prompts a little faster ([how](docs/operations.md#a-second-cable)), and one setting
lets the cable carry nearly twice as much ([the direct path](docs/operations.md#the-direct-path)).

Nothing else has to be tuned to run. `./duo.sh check` looks at both stations before the first start, and each engine
looks again in the first seconds of every start; both say what is off, what it costs and how to fix it
([below](#if-the-log-warns)).

### If the log warns

`./duo.sh check` prints a line for every check: `ok`, `note` (worth knowing), `warn` (slower, or a running service at
risk) or `PROBLEM` (it will not start until that is fixed). The answers stay correct in every case. The warnings that
cost the most, first:

- **The user's shared memory is removed at logout** (systemd-logind's RemoveIPC, without lingering): when the last
  session of the user who started the engines ends, the engines stop. Fix: `sudo loginctl enable-linger USER`.
- **Flow control is off on the cable**: under load the link drops packets and sends them again, and some steps take
  much longer. Fix: `sudo ethtool -A INTERFACE rx on tx on` on both stations, kept in the network settings.
- **The direct path is off** (the network card's Data Direct function cannot reach the GPU: most often the PCI ACS
  setting, sometimes its driver or an old rdma-core): the cable carries about 227 Gb/s instead of about 390, a layer's
  message takes about 9 microseconds instead of 7, and long prompts read about 5% slower. Fix: [the direct
  path](docs/operations.md#the-direct-path) (one kernel setting and a reboot).
- **The model drive is slow** (under 3 GB/s in a 2-second test at start): the experts the answers need arrive late.
  Fix: a local Gen5 NVMe drive with nothing else running on it.
- **The cable is not at 400 Gb/s, or its MTU is below 9000**: slower messages. Fix: a 400G cable port to port, and
  MTU 9000 on both ends ([connecting the stations](docs/operations.md#connecting-the-stations)).

[docs/operations.md](docs/operations.md#what-duosh-check-looks-at) lists every check, with what it costs and its fix.

## Getting started

1. Get the model files onto one station, as [derpk31pro's Getting
   started](https://github.com/chronarion/derpk31pro#getting-started) describes (a station that runs derpk31pro has
   them already). `./duo.sh sync --data` copies them to the other station over the cable.
2. Connect the stations: [the cable, an address at each end, ssh](docs/operations.md#connecting-the-stations).
3. On one of them:

```bash
git clone https://github.com/chronarion/derpk31duo && cd derpk31duo
cp pair.example.env pair.env         # edit it: the other station's name, the cable's two addresses
cp config.example.env config.env     # edit it: where the model files are
./duo.sh sync                        # the code (and config.env, if the other has none) to the other station, built on both
./duo.sh net                         # prints the cable's settings for both stations; --apply sets them
./duo.sh sync --data                 # only if the other station has no model files yet
./duo.sh check                       # what is missing, slow, or different between the two stations
./duo.sh up                          # 10 to 15 minutes (the first time, about 25)
```

The service is then an OpenAI-compatible API on `http://127.0.0.1:8113`, model name `kimi-k3.1-pro`. `./duo.sh status`
shows how it is doing, `./duo.sh down` stops both stations. [docs/operations.md](docs/operations.md) covers the rest.

## Images

Requests can carry images, the OpenAI way (`image_url` parts: an `https` link or a `data:` URL); the service fetches a
linked image once and gives both stations the same bytes. In 1.1's release panel (2026-12-12), ten test images of
different kinds were all read right, and so were eight large ones (4,000 by 3,000 pixels) sent at once. Answers to text
come as fast with images on as without (on 2026-12-11 the same three answers took 19.22 s and 19.23 s). That day the
vision tower and the images waiting for their step used 1.32 GiB a station, out of 2 GiB set aside from the room for
keys and values. `VISION=0` in `pair.env` turns images off and gives those 2 GiB back: 12% more room for the
conversations ([the settings](docs/configuration.md#images-vision-on-by-default)).

## Long conversations (up to 1M tokens)

By default a conversation can hold up to 262,144 tokens. `CONTEXT=1M` in `pair.env` raises that to 1,048,576, the
model's own limit, with 1.3's layout: 22 GiB of each station's GPU memory for the conversations, and the keys and
values of the small model that guesses words ahead in CPU memory in 16 bits. The engine then takes about 15 GiB more of
each station's CPU memory than by default, and GPU memory has room for one conversation of a million tokens beside
shorter ones.

| with `CONTEXT=1M`, one conversation | 256K tokens | 512K tokens | 1M tokens |
|---|---|---|---|
| codes hidden at 10%, 50% and 90% of the prompt, found | 3 of 3 | 3 of 3 | 3 of 3 |
| reading the prompt, tokens per second (time to the first token) | 5,690 (43 s) | 5,134 (101 s) | 3,639 (284 s) |
| answering, against a short conversation | 94% | 88% | 78% |

On ordinary text that is about 133 / 125 / 110 tokens per second (141 short); the needle test's own text answered
faster because its filler is easy to guess ahead. The distance from the official model does not change with it: KLD
0.0342 while writing answers and 0.0377 over the six long texts, against 0.0346 and 0.0377 without it. GPU memory: 9.4
GiB stay free at rest (15.2 without), and at least 3.6 GiB while a prompt of a million tokens is read. If a station
fails in the middle of a long answer, the other one finishes it after reading the conversation again: at 512K tokens,
with `K31_DUO_FAILOVER_KEEP=3` (which keeps most of the conversation in its cache for that), the answer paused for 108
s.

`KV_FORMAT=fp8i4` keeps the keys that choose what the attention reads in 4 bits, trading a little for room in GPU
memory: 9% more room for keys and values, KLD 0.0343 and 0.0386, answers about 3% slower at short context and about 4%
faster at a million tokens (46.2 against 44.5 steps a second, the same text), where that prompt was read in 263 s.
With `CONTEXT=1M`, `KV_DRAFT=fp8` keeps the small model's keys and values in 8 bits, as the default does, and halves
the CPU memory they take (12 GiB instead of 24). Keeping the attention's own keys and values in 4 bits is not offered.

Measured on 2026-12-12 on both stations with derpk31duo 1.3's engine, images on: a needle test and answers of 1,024
tokens through the service (the answering row compares steps a second with a short conversation's 57.4), lil-bench at
short context, and the KLD with derpk31pro's harness, as for the tables above. 1.4 runs `CONTEXT=1M` as 1.3 did.

## How it works

**Sharded dynamic expert caching across machines, with coordination-free cache decisions.** Each station owns half of
the experts and keeps the ones in use in its GPU memory. Which ones those are changes as the conversations go on, and
both stations decide each change alike from the routing they both computed, without a message about it. While a long
prompt is read, they decide after each piece of it too, and the experts it needs start arriving within the piece.

**Each station computes half of the heavy parts.** Kimi K3.1 Pro is a mixture of experts: at each of its 92 expert
layers, a token is worked on by 16 of 896 small networks. Each expert belongs to one of the two stations. Both run the
same model on the same tokens with the same arithmetic, so both know which experts a token picked without asking. Each
then computes the picked experts it owns, sends their sum across, and adds the sum that arrives. Half of the attention
and half of the output layer are shared out the same way. The stations trade halves some 160 times for every step of a
few tokens, about 57 steps a second.

**Why two stations help.** An expert answers exactly, and fastest, when it sits in GPU memory, and one
station's GPU memory holds only an eighth of the experts. With half of the experts each, the pair keeps twice as many
there.

**Staying in step.** The two must never do different things: they would add halves of different answers. So every
request gets a number, and both stations start it, and end it, at the same step; random choices come from the same
seed; experts move into GPU memory by a rule that both work out alike. And every message across the cable carries a
fingerprint of what its sender computed from, which the receiver compares with its own. Strategy games have kept
players' computers in step this way since the 1990s.

**When something fails.** A station that hears nothing from the other for a second goes on alone, at one station's
speed: it reads the conversations under way again, and their answers continue where they were. If the fingerprints ever
differ, the same happens on one station, and the two start together again once those answers are done. No word computed
from a broken step is ever sent.

**Several conversations.** Up to eight run at once, each on both stations, sharing room for 691,106 tokens of context in
GPU memory (12% more with images off). A step guesses a few words ahead of each answer and checks the guesses; the more
answers at once, the fewer guesses for each, since wrong ones cost the most then. While a long prompt is being read, the
others keep answering: each piece of the prompt is followed by 16 steps of answers. That leaves the prompt about 58% of
its speed and the answers about 37% of theirs (a 25,000-token prompt beside three answers, in 1.2's panel).

[docs/sharding-attempts.md](docs/sharding-attempts.md) lists every way we tried to split the model between the two
stations, what each gave, and why it stayed or went.

## How it relates to other work

Much of the layout is borrowed. Running the router on every machine and giving each machine whole experts, whose
partial results are then added, was described for training by Chen et al. (Pipeline MoE, 2023) and is what vLLM's
expert parallelism does with one data-parallel rank; Wang et al. (Moebius) measured why adding results suits small
batches better than sending tokens to their experts. Running the same computation on every machine from the same inputs,
numbering the turns and comparing a checksum of the state, comes from networked games (Age of Empires, Glenn Fiedler's
deterministic lockstep, GGPO) and from deterministic databases (Calvin).

Here both machines also work out, step by step, the same plan of which experts sit in GPU memory, and every message
between them carries a check that they still agree; we have not found another system that keeps such a plan in step
without messages.

## What it does not do

- It serves the Chat Completions and Completions APIs, one answer per request: no `n` above 1 and no beam search.
- It does not keep old conversations in CPU memory, as derpk31pro does: one that GPU memory no longer holds is read
  again from its first token.
- A station that failed joins again only with `./duo.sh restart`, which takes 10 to 15 minutes.

<details>
<summary>Settings</summary>

Three files; [docs/configuration.md](docs/configuration.md) explains every line.

| file | what it says | where |
|---|---|---|
| `pair.env` | where the other station is, the cable's addresses, the service's address | the station you run `duo.sh` on |
| `config.env` | where the model files are | each station |
| `engine/profiles/duo.env` | how the engines run (nothing to change) | copied to both by `./duo.sh sync` |

| setting | default | meaning |
|---|---|---|
| `SERVE_HOST`, `SERVE_PORT` | 127.0.0.1, 8113 | where the service listens |
| `ALONE` | both | which stations may go on alone when the other fails |
| `K31_LS_TIMEOUT_MS` | 1000 | how long a step waits for the other station before going on alone, in milliseconds |
| `K31_LS_DECODE_BETWEEN` | 16 | steps of answers between two pieces of a prompt |
| `MAX_SEQS` | 8 | conversations at once |
| `VISION` | 1 | images in requests; `0`: text only, with 12% more room for keys and values |
| `CONTEXT` | unset: 262,144 | `1M`: conversations of up to 1,048,576 tokens, with 1.3's layout; about 15 GiB more of each station's CPU memory than the default |
| `KV_FORMAT` | `fp8` | `fp8i4`: the keys that choose what the attention reads in 4 bits, 9% more room for keys and values |
| `KV_DRAFT` | `fp8` (`bf16` with `CONTEXT=1M`) | the keys and values of the small model that guesses words ahead in 8 bits, in CPU memory; `bf16`: 16 bits, twice the memory. 8 bits measured at the same speed (2026-12-12: 57.3 steps a second with one conversation against 57.5, 238.4 with eight against 238.9) |
| `K31_DUO_FAILOVER_KEEP` | 0 | N > 0: a station going on alone reads the conversations under way again from its cache, less each one's last N blocks of 16,384 tokens |

</details>

<details>
<summary>Files</summary>

| path | what it is |
|---|---|
| `duo.sh` | starts, stops and checks both stations |
| `duo/front.py` | the service: hands every request to both engines, passes on the answer |
| `duo/duolink.cc`, `duo/duok.cu`, `duo/upst.cu` | the messages between the two GPUs |
| `engine/k31_engine/lockstep.py`, `owner.py` | a layer's exchange; which station owns which expert |
| `engine/k31_engine/duomode.py`, `lsadmit.py` | working together or alone; which requests start and stop at which step |
| `duo/sim/` | the whole service without GPUs, for testing |
| everything else | derpk31pro |

</details>

<details>
<summary>Tests without a GPU</summary>

`bash duo/run_cpu_tests.sh` runs every test that needs no GPU, each in the vLLM image, and ends with
`CPU TESTS: ALL PASS (N passed, M skipped: ...)`. A test whose native library is not built yet is skipped and says
which; `BUILD=1 bash duo/run_cpu_tests.sh` builds them first (about 5 minutes). `bash duo/sim/run.sh` runs the whole
service, both engines and the front, without GPUs.

</details>

## Citing

```bibtex
@misc{derpk31duo,
  author = {chronarion},
  title  = {derpk31duo: Sharded dynamic expert caching across machines, with coordination-free cache decisions},
  year   = {2026},
  url    = {https://github.com/chronarion/derpk31duo}
}
```

## Credits

Built on top of:

- [derpk31pro](https://github.com/chronarion/derpk31pro), the engine on each station; its README credits what that
  engine builds on.
- [vLLM](https://github.com/vllm-project/vllm), which serves the model in its `kimi-k31` image, with
  [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)'s MegaMoE kernel for the experts.
- Moonshot AI's Kimi K3.1 Pro, with its vision tower, and Inferact's DSpark draft model; vLLM's [image
  path](https://docs.vllm.ai/en/latest/features/multimodal_inputs.html) for Kimi, which reads and encodes the images.

Contributions: [ebfio](https://github.com/ebfio) found and fixed a bug that made the two stations part again and
again, until a restart, after one of them had gone on alone (1.4.1).

Papers and articles behind what is here:

- The model's own parts this design has to keep in step: its sparse attention and the indexer that picks the tokens
  each row reads, DeepSeek-AI, [DeepSeek-V3.2: Pushing the Frontier of Open Large Language
  Models](https://arxiv.org/abs/2512.02556); its linear attention, split here between the stations by heads, Kimi
  Team, [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692).
- Guessing a few words ahead and checking the guesses in one step: Leviathan, Kalman and Matias, [Fast Inference from
  Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192); Chen et al., [Accelerating Large Language
  Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). Fewer guesses for each answer when more
  answers run at once: Liu et al., [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving
  Goodput](https://arxiv.org/abs/2406.14066).
- Every machine routes for itself, owns whole experts, and adds up partial results: Chen et al., [Pipeline MoE: A
  Flexible MoE Implementation with Pipeline Parallelism](https://arxiv.org/abs/2304.11414); vLLM's [expert
  parallelism](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html). Why that suits few
  conversations at a time: Wang et al., [Moebius: Serving Mixture-of-Expert Models with Seamless Runtime Parallelism
  Switch](https://arxiv.org/abs/2606.26607).
- Keeping machines in step by running the same computation on the same commands, numbering the turns and comparing
  checksums: Bettner and Terrano, [1500 Archers on a
  28.8](https://www.gamedeveloper.com/programming/1500-archers-on-a-28-8-network-programming-in-age-of-empires-and-beyond);
  Fiedler, [Deterministic Lockstep](https://gafferongames.com/post/deterministic_lockstep/); the [GGPO developer
  guide](https://raw.githubusercontent.com/pond3r/ggpo/master/doc/DeveloperGuide.md)'s sync test, which repeats each
  step and compares. Agreeing on the order of requests, then running them without further talk: Thomson et al.,
  [Calvin: Fast Distributed Transactions for Partitioned Database
  Systems](https://www.cs.princeton.edu/courses/archive/fall19/cos418/papers/calvin.pdf).
- The same bits from the same work: He, [Defeating Nondeterminism in LLM
  Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/); sums kept in integers, so
  their order does not change the result, Le Grand, Götz and Walker, [SPFP: Speed without compromise, a mixed precision
  model for GPU accelerated molecular dynamics simulations](https://doi.org/10.1016/j.cpc.2012.09.022).
- A CPU thread that sends the GPU's messages: Mao et al., [UCCL-EP: Portable Expert-Parallel
  Communication](https://arxiv.org/abs/2512.19849); how such a thread compares with the GPU sending them itself:
  Hamidouche et al., [GPU-Initiated Networking for NCCL](https://arxiv.org/abs/2511.15076).

## License

MIT (see LICENSE); third-party parts are listed in NOTICE.
