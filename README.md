# derpk31duo

A very fast way to serve Kimi K3.1 Pro on two DGX Station GB300s, each with an RTX PRO 6000.

The two stations run every conversation together. Each owns half of the model's experts and computes the ones it owns,
and a direct cable between the two carries the halves across. If one station fails, the other finishes every answer
alone. It is built on top of [derpk31pro](https://github.com/chronarion/derpk31pro), which runs the model on one DGX
Station, and of [vLLM](https://github.com/vllm-project/vllm).

## How fast and how close

| | one station, `default` | one station, `fast` | two stations | two stations, quality mode |
|---|---|---|---|---|
| answering, one conversation (tokens per second) | 90 | 111 | 148 | 128 |
| answering, 2 / 3 / 4 / 8 conversations at once, together | 118 / - / 138 / - | 158 / - / 191 / - | 225 / 284 / 340 / 480 | 207 / - / 332 / - |
| reading a prompt of 32K / 128K tokens (tokens per second) | 3,823 / 4,054 | 3,806 / 4,047 | 6,948 / 6,920 | - |
| GPQA Diamond, of 198 questions | 186.3 | 188 | 188 | - |

These speeds are one run each, right after a start. How many guessed words a step keeps depends on the text a run
happens to sample, and a single prompt's speed moves by a few percent from start to start, so compare releases by the
side-by-side figures below.

| distance from the official model (KLD, lower is closer; the last four rows: agreement, higher is closer) | one station: derpk31pro 2.0, `default` | two stations | two stations, quality mode |
|---|---|---|---|
| writing answers (32 fixed texts) | 0.0384 | 0.0264 | 0.0203 |
| six long texts of 32K tokens | 0.0449 | 0.0256 | 0.0214 |
| of these, the rows read as part of a prompt | 0.0606 | 0.0308 | 0.0269 |
| of these, the rows produced one at a time | 0.0322 | 0.0214 | 0.0170 |
| writing answers: top-1 agreement | 94.6% | 95.5% | 96.0% |
| writing answers: in the official model's top 3 | 99.5% | 99.6% | 99.7% |
| six long texts: top-1 agreement | 95.2% | 96.3% | 96.5% |
| six long texts: in the official model's top 3 | 99.3% | 99.6% | 99.6% |

Top-1 agreement is how often the engine's most likely next token is the official model's; the top-3 rows, how often it is
one of the official model's three most likely. They come from the same runs as the KLD above them, on the same fixed
texts, so they do not say how often whole answers match.

<details>
<summary>How these numbers were measured</summary>

The two-station speeds are 2.1's release panel's, of 2026-12-22, with images on: lil-bench through the service
(30-second cells at temperature 1, one run; prompts timed to their first token, read right after the start); quality
mode's are the same panel's, after a start in quality mode (one conversation: the mean of two cells). The page cache was
dropped and memory compacted on both stations first: a host that has started the engines many times can read prompts 5% to
9% slower ([problems and what to do](docs/operations.md#problems-and-what-to-do)).

The two-station KLD column is 1.8's default in one start, side by side with 1.7.1's settings on 2026-12-16, with
derpk31pro's KLD harness and the same texts and prompts as the one-station column, which is one of the two stations
alone with derpk31pro 2.0 (2026-12-22, two starts averaged). 1.9's to 2.1's faster answer steps give the same bits in the default mode,
and 1.9's next-turn change kept the KLD within the spread between runs. The quality-mode KLD column is 2.1's, from
2026-12-22, two starts averaged, with the same harness, texts and prompts, side by side with 2.0's quality mode. In the release notes,
1.4's and 1.5's KLD readings are their release panels' and 1.6's and 1.7's their side-by-side comparisons', with the same
harness; each side-by-side reading (1.8 against 1.7.1's settings, 1.7 against
1.6's, 1.6 against 1.5's, 1.5 against 1.4.1's: each new setting off) started both stations afresh.

The one-station speeds are derpk31pro 2.0's as released, and its GPQA Diamond that of earlier releases (its README); the two
stations' GPQA Diamond is 1.2's release panel's (2026-12-12, at the model card's settings with 8 questions at a time), not run again since.
Older one-station KLD readings with this harness: 0.0418 and 0.0465 for derpk31pro 1.9's `default` (2026-12-12), and 0.071-0.073
while writing answers for `fast` (2026-12-09).

Failover capacity, from 1.0's panel (2026-12-11): after one station's engine was stopped, the other one alone answered
at 110 / 181 / 269 / 397 tokens per second with 1 / 2 / 4 / 8 conversations, reading the stopped station's half of the
experts from its drive as they were needed. This is not a one-station comparison, and the KLD was not measured while
alone.

</details>

### What's new in 2.1

- **Quality mode answers 5.2% faster with one conversation, as close to the official model as before.** Side by side
  with 2.0's quality mode (2026-12-22, two pairs of starts): 51.5 answer steps a second against 48.9; KLD
  0.0203 against 0.0205 while writing answers and 0.0214 against 0.0214 over the long texts.
  - Deciding which experts move into GPU memory no longer holds up the next step. The decision is worked out while the
    next step runs, from the same scores, and the moves take their place at the same step as before; only the RTX's new
    experts start a step later.
  - The CPU cores first compute what counts. Of the five rows of a one-conversation step, the four guesses are often
    thrown away, so the experts of the rows most likely to be kept now go first.
- **Both modes**: the program that computes a layer's experts starts with fewer trips to GPU memory and no longer waits for
  the processor that the RTX's request still holds, and in the 24 full-attention layers the program that picks each token's
  experts starts earlier, as it already did in the other layers. The same bits. In the release panel the default mode
  ran 57.7 answer steps a second with one conversation, against 2.0's 56.4.
- **Upgrading**: `./duo.sh down`, `git pull`, `./duo.sh up` updates both stations; no new model data. The first start compiles
  the experts' program anew and takes about 6 minutes longer, once.

### Quality mode

In the default mode, an expert that a step needs but that neither station holds in GPU memory, or on its RTX in time,
is replaced by its average output. Quality mode computes the strongest of those experts on each station's CPU cores,
beside the GPU, and adds the difference from the average a layer and a half later. The answers come out closer to the
official model, at some cost in speed.

To turn it on, start with `PROFILE=duo-quality ./duo.sh up`. Both stations need the same profile; `./duo.sh up` passes
it on to the other one.

Its speeds and its distance from the official model are the quality-mode columns of the tables above. Measured beside
the default mode on one day (2026-12-19, two starts of each), its KLD was about 26% lower while writing answers and
about 15% lower over the long texts. With one conversation its answers come about 14% slower than the default mode's
(128 against 148 tokens a second), with two about 8% slower, and with four about as fast.

### Earlier releases

- **2.0** (2026-12-21): makes quality mode faster, checks the last messages of every answer step whatever samples it, and starts
  a little sooner.
- **1.9.1** (2026-12-19): answers two conversations at once faster and parts the stations safely after more kinds of
  faults.
- **1.9** (2026-12-18): answers faster with one conversation, starts next turns sooner and adds
  [quality mode](#quality-mode); the RTX rests when nothing is being answered, contributed by cclee (pull request
  [#7](https://github.com/chronarion/derpk31duo/pull/7)).
- **1.8** (2026-12-17): writes agent answers and reads prompts faster, and adds an experimental mode for three
  stations, contributed by [ebfio](https://github.com/ebfio) (pull requests
  [#1](https://github.com/chronarion/derpk31duo/pull/1), [#3](https://github.com/chronarion/derpk31duo/pull/3),
  [#4](https://github.com/chronarion/derpk31duo/pull/4) and [#6](https://github.com/chronarion/derpk31duo/pull/6)), who
  also gave the reference runner (`tools/runner`) new 2-bit formats and streaming
  ([issue #5](https://github.com/chronarion/derpk31duo/issues/5)).
- **1.7.1** (2026-12-16): fixes a fault that every release since 1.0 had.
- **1.7** (2026-12-16): reads prompts faster and writes answers closer to the official model.
- **1.6** (2026-12-15): brings answers and long prompts closer to the official model.
- **1.5** (2026-12-14): reads prompts sooner and closer to the official model.
- **1.4.1** (2026-12-13): fixes a failover bug, found and fixed by [ebfio](https://github.com/ebfio) (pull request
  [#2](https://github.com/chronarion/derpk31duo/pull/2)).
- **1.4** (2026-12-13): makes more room for conversations.
- **1.3** (2026-12-13): adds long conversations, up to 1,048,576 tokens.
- **1.2** (2026-12-12): brings long prompts closer to the official model.
- **1.1** (2026-12-12): adds images.
- **1.0** (2026-12-12): the first release.

Each release's notes, with what it changed and how it was measured, are on the
[releases page](https://github.com/chronarion/derpk31duo/releases).

## What you need

This needs **two DGX Station GB300s joined by a cable between their ConnectX-8 network cards**. It does not run on one
station (use derpk31pro), over ordinary Ethernet, or on other GPUs. On each station:

- an RTX PRO 6000 Blackwell in the second slot,
- a fast local NVMe drive with derpk31pro's model files (about 1.6 TB),
- 450 GiB of CPU memory (a DGX Station has 512 GB; `CONTEXT=1M` needs 465), and since 1.6 up to 52 GiB more where
  the station has room, for exact experts in long prompts ([CPU memory](docs/operations.md#cpu-memory-and-the-shelf)),
- the NVIDIA driver 615 or newer, the same version on both stations,
- Docker with the NVIDIA Container Toolkit, and the `vllm/vllm-openai:kimi-k31` image,
- ssh from the station you run `duo.sh` on to the other one.

The cable is one 400 Gb/s QSFP cable from a ConnectX-8 port on one station to the same port on the other, without a
switch. A second one makes reading prompts faster: since 1.5 the stations share out part of each prompt's attention over
it (first tokens up to 6% sooner at 100K tokens, 24% at a million; [how](docs/operations.md#a-second-cable)). And one
setting lets the cable carry nearly twice as much ([the direct path](docs/operations.md#the-direct-path)).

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

The model data's download also holds `inproj/` (13 GB, since 1.7): the first projection of each of the model's 69
linear-attention layers, made ahead of time from that layer's own statistics, which the engines load instead of
rounding those weights at the start. It brings answers closer to the official model at the same speed: in 1.7's
measurements 11% less KLD while writing answers (0.0261 against 0.0293) and 8% less over long prompts (0.0252
against 0.0273). Each engine checks every file of it, and a sample of the model's own weights, as it loads; both
stations load the same folder. Without it the engines start as 1.6 did and say how to get it.

The service is then an OpenAI-compatible API on `http://127.0.0.1:8113`, model name `kimi-k3.1-pro`. `./duo.sh status`
shows how it is doing, `./duo.sh down` stops both stations. [docs/operations.md](docs/operations.md) covers the rest.
A `reasoning_effort` of `medium`, the default of agent tools such as pi and Hermes Agent, is served as `high`: the
model takes `low`, `high` and `max`. For quality mode (closer to the official model, slower; since 1.9), start with
`PROFILE=duo-quality ./duo.sh up` instead; `./duo.sh down` stops it as usual.

For three stations, each cabled to the other two (experimental, since 1.8), see [docs/trio.md](docs/trio.md);
[docs/nway-reduction.md](docs/nway-reduction.md) explains how they keep the same bits.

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
each station's CPU memory than by default (445 GiB against 430, before the up to 52 GiB of `SHELF_GB`, which is off
with `CONTEXT=1M`), and GPU memory has room for one conversation of a million tokens beside shorter ones.

| with `CONTEXT=1M`, one conversation | 256K tokens | 512K tokens | 1M tokens |
|---|---|---|---|
| codes hidden at 10%, 50% and 90% of the prompt, found | 3 of 3 | 3 of 3 | 3 of 3 |
| time to the first token, 1.5 | - | 85 s | 184 s |
| time to the first token, 1.4.1 | - | 99 s | 276 s |
| answering, against a short conversation | 94% | 88% | 78% |

The two rows of first tokens were measured side by side on 2026-12-13, through the service with images on and the same
prompts (516,014 and 1,035,163 tokens). With `CONTEXT=1M` 1.5 reads prompts with all of its changes but two: no joined
last pieces (their extra working memory does not fit beside a million-token prompt), and the budget for moving a
prompt's experts stays 1.4's, since the larger one has not been measured at that length (`K31_RES_PROMPT_NB=1` asks for
it). GPU memory with 1.5: 8.8 GiB stay free at rest (13.5 without `CONTEXT=1M`), and at least 2.2 GiB while a prompt of
a million tokens is read (1.4.1: 9.4 and 3.6).

The rest of this section was measured on 2026-12-12 with 1.3, whose `CONTEXT=1M` 1.4 and 1.4.1 run unchanged (it read
the 256K prompt in 43 s, 5,690 tokens a second). On ordinary text the answering row is about 133 / 125 / 110 tokens per
second (141 short); the needle test's own text answered faster because its filler is easy to guess ahead. The distance
from the official model did not change with `CONTEXT=1M`: KLD 0.0342 while writing answers and 0.0377 over the six long
texts, against 0.0346 and 0.0377 without it. If a station fails in the middle of a long answer, the other one finishes
it after reading the conversation again: at 512K tokens, with `K31_DUO_FAILOVER_KEEP=3` (which keeps most of the
conversation in its cache for that), the answer paused for 108 s.

`KV_FORMAT=fp8i4` keeps the keys that choose what the attention reads in 4 bits, trading a little for room in GPU
memory: 9% more room for keys and values, KLD 0.0343 and 0.0386, answers about 3% slower at short context and about 4%
faster at a million tokens (46.2 against 44.5 steps a second, the same text), where 1.3 read that prompt in 263 s.
With `CONTEXT=1M`, `KV_DRAFT=fp8` keeps the small model's keys and values in 8 bits, as the default does, and halves
the CPU memory they take (12 GiB instead of 24). Keeping the attention's own keys and values in 4 bits is not offered.

1.3's readings were taken on both stations with images on: a needle test and answers of 1,024 tokens through the
service (the answering row compares steps a second with a short conversation's 57.4), lil-bench at short context, and
the KLD with derpk31pro's harness, as for the tables above.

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
few tokens, about 58 steps a second.

**Why two stations help.** An expert answers exactly, and fastest, when it sits in GPU memory, and one
station's GPU memory holds only an eighth of the experts. With half of the experts each, the pair keeps twice as many
there.

**Staying in step.** The two must never do different things: they would add halves of different answers. So every
request gets a number, and both stations start it, and end it, at the same step; random choices come from the same
seed; experts move into GPU memory by a rule that both work out alike. And the message with each expert layer's sum
also carries a fingerprint of what its sender computed from, which the receiver compares with its own. The messages of
an answer step's layers carry no check of their own bytes: one that arrived wrong is caught when a later layer's
fingerprints differ. A step's last messages, the halves of the output layer, carry checks of their own (since 1.9.1
where one GPU program samples the step, since 2.0 in every step). Strategy games have kept players' computers in step
this way since the 1990s.

**When something fails.** A station that hears nothing from the other for a second goes on alone, at one station's
speed: it reads the conversations under way again, and their answers continue where they were. If the fingerprints ever
differ, the same happens on one station, and the two start together again once those answers are done. The last
messages of every step, the halves of the output layer that picks the next words, are checked too (since 1.9.1 where one
GPU program samples the step, since 2.0 also where vLLM's own sampler takes it): each carries a fingerprint of what its
sender computed from, a check of its own bytes and a flag its sender raises when it knows its step is broken, and a
step whose output layer is not split between the stations exchanges a short verdict instead. The stations part before
a word of a step that fails them is taken.

At start each station's log also says, for each connection between the stations, whether its network card writes each
message in order (`K31_LS: RDMA writes from ... placed in order`). The line gives two answers. The RDMA library's reads
"no guarantee": the library answers this question only on x86 processors, and on any other says no without asking the
card. Since 2.0 the line also gives the card's own answer, read from the card itself: on these stations, "in order".
The exchange relies on that order, since a station watches for a message's last word and then reads the rest. A message
read before all of it had arrived would make the next fingerprints differ, or fail the last messages' own checks, so the
stations would part before that step's words go out. `K31_LS_REQUIRE_ORDER=1` refuses to start without the library's
promise, so on these stations it always refuses.

**Several conversations.** Up to eight run at once, each on both stations, sharing room for 691,106 tokens of context in
GPU memory (12% more with images off). A step guesses a few words ahead of each answer and checks the guesses; the more
answers at once, the fewer guesses for each, since wrong ones cost the most then. With one answer under way (since 1.8),
an agent session's answer gets 7 guesses once its reasoning is done, copied from earlier text of the conversation where
it repeats it. While a long prompt is being read, the others keep answering: each piece of the prompt is followed by 16
steps of answers. That leaves the prompt about 58% of its speed and the answers about 37% of theirs (a 25,000-token
prompt beside three answers, in 1.2's panel).

**Reading a prompt.** A long prompt is read in pieces of 8,192 tokens, each on both stations. After each piece the
stations decide, alike, which experts the next pieces need in GPU memory, and those start arriving within the next
piece. Since 1.5 they decide from the piece they have just read rather than the one before it, so the experts arrive a
piece sooner, and up to twice as many are on their way at once (1,536 instead of 768). The 24 layers with sparse
attention share out each piece of 2,048 tokens or more by rows: each station computes the attention of half of its rows
and sends its finished rows to the other over the second cable. Both stations still compute every token's keys, so both
hold the whole cache, and every answer is the same as without the split. The step that picks which earlier tokens the
attention looks at gets 2 GiB of working memory instead of vLLM's 512 MiB, which keeps the whole GPU busy on long
prompts. And a prompt's short last piece costs less: a last piece of up to 4,096 tokens is read together with the piece
before it, when both fall in the same block of 16,384 tokens of the cache. Since 1.7 the 69 linear-attention layers
share out each piece as well: the first station reads its half and sends its recurrent state from a little before the
cut across the cable, the second goes on from there through its own half, and both get the same rows as one would alone
(for pieces of the sizes where that was checked: 2,048 to 16,384 rows on multiples of 64, but 5,568 to 5,760).

**Closer answers and prompts (since 1.6).** In layers 36-92 every pick of an expert held in GPU memory now reads its
row; before, in 48 of these 57 layers, only a token's strongest picks did and the others were given the expert's average
output. A prompt's experts move into GPU memory in one order across the layers, most of them into the layers where a
2-bit copy costs the most (48-92), rather than about as many into every layer. And each station keeps a shelf in CPU
memory. An expert that is not in the GB300's memory is computed from a 2-bit copy, the two high bits of each of the
official model's 4-bit codes, on the RTX or copied in from CPU memory; the shelf holds the two low bits of the station's
own experts that only CPU memory holds, up to 52 GiB, layers 72-92 first, then from 48 on. A prompt's pieces carry the
low halves of the experts they need most to the GPU beside their 2-bit copies, where the two are joined into the
official model's rows. The stations need not hold the same shelf: each computes only its own experts and sends their
sum. Beside the other two changes the shelf adds little
([what it buys and costs](docs/operations.md#cpu-memory-and-the-shelf)).

**The linear-attention layers' first projection (since 1.7).** Each of the 69 linear-attention layers starts with one
large projection, which both engines hold in 4 bits: blocks of 32 weights that share one power-of-two scale. Until 1.7
the engines rounded the official 16-bit weights at the start, each to its nearest 4-bit value. Since 1.7 they load codes
made ahead of time from each layer's own inputs: each block's scale chosen for the inputs it sees, then each weight
rounded with the error of those before it carried forward. Their size, their layout and the kernel are the same, so the
speed is too; each engine checks every file against the folder's manifest, and a sample of the model's own weights, as
it loads.

[docs/sharding-attempts.md](docs/sharding-attempts.md) lists every way we tried to split the model between the two
stations, what each gave, and why it stayed or went.

## How it relates to other work

Much of the layout is borrowed. Running the router on every machine and giving each machine whole experts, whose
partial results are then added, was described for training by Chen et al. (Pipeline MoE, 2023) and is what vLLM's
expert parallelism does with one data-parallel rank; Wang et al. (Moebius) measured why adding results suits small
batches better than sending tokens to their experts. Running the same computation on every machine from the same inputs,
numbering the turns and comparing a checksum of the state, comes from networked games (Age of Empires, Glenn Fiedler's
deterministic lockstep, GGPO) and from deterministic databases (Calvin).

Here both machines also work out, step by step, the same plan of which experts sit in GPU memory, and each layer's
messages between them carry a check that they still agree; we have not found another system that keeps such a plan in
step without messages.

Sharing out a long prompt's attention between machines by its tokens, exactly, is context parallelism (Yang et al.);
here both stations compute every token's keys anyway, so neither queries nor keys cross, only finished rows. Reading a
prompt in fewer pieces pays because every piece brings each layer's experts to the GPU again, as Lee et al. (Layered
Prefill) measured for chunked prompts in general.

1.6's exact experts from CPU memory follow SliceMoE (Choi et al.), which keeps each expert as a high and a low slice of
its bits and adds the low one only where it matters; here the low halves wait in CPU memory and join their experts on
the way into the GPU while a prompt is read.

1.7's split of the linear-attention layers passes a layer's state between machines so that each reads part of a
sequence, as Linear Attention Sequence Parallelism (Sun et al.) does; here one state crosses, from the first station's
half to the second's. Its projections made ahead of time round each weight with the error of those before it carried
forward, as GPTQ (Frantar et al.) does.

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
| `engine/profiles/duo-quality.env` | quality mode (since 1.9): `duo.env` and the experts computed on the CPU cores | copied to both by `./duo.sh sync` |

| setting | default | meaning |
|---|---|---|
| `SERVE_HOST`, `SERVE_PORT` | 127.0.0.1, 8113 | where the service listens |
| `ALONE` | both | which stations may go on alone when the other fails |
| `K31_LS_TIMEOUT_MS` | 1000 | how long a step waits for the other station before going on alone, in milliseconds |
| `K31_LS_DECODE_BETWEEN` | 16 | steps of answers between two pieces of a prompt |
| `MAX_SEQS` | 8 | conversations at once |
| `VISION` | 1 | images in requests; `0`: text only, with 12% more room for keys and values |
| `CONTEXT` | unset: 262,144 | `1M`: conversations of up to 1,048,576 tokens, with 1.3's layout; about 15 GiB more of each station's CPU memory for the engine than the default (and no `SHELF_GB`) |
| `KV_FORMAT` | `fp8` | `fp8i4`: the keys that choose what the attention reads in 4 bits, 9% more room for keys and values |
| `KV_DRAFT` | `fp8` (`bf16` with `CONTEXT=1M`) | the keys and values of the small model that guesses words ahead in 8 bits, in CPU memory; `bf16`: 16 bits, twice the memory. 8 bits measured at the same speed (2026-12-12: 57.3 steps a second with one conversation against 57.5, 238.4 with eight against 238.9) |
| `K31_DUO_FAILOVER_KEEP` | 0 | N > 0: a station going on alone reads the conversations under way again from its cache, less each one's last N blocks of 16,384 tokens |
| `K31_COPY` | 1 (since 1.8; off with `CONTEXT=1M`) | copy drafts: with one conversation, an agent session's answer gets 7 guesses a step once its reasoning is done, and copies of earlier text of the conversation where it repeats it (answers 2.1% to 14.5% faster in agent sessions, chat within about half a percent); it needs the guessing model's 7 positions (`DRAFTS=7`, which the profile sets) and two stations; `0`: 1.7.1's guesses, 4 a step |
| `K31_COPY_MANY` | 0 | `1`: copy drafts with two or more conversations at once too (not measured) |
| `K31_RES_PROMPT_NOW` | 1 | which experts a prompt needs in GPU memory is decided from the piece just read; `0`: from the piece before it, as before 1.5 |
| `K31_RES_PROMPT_NB` | 1 (0 with `CONTEXT=1M`) | up to 1,536 of a prompt's experts on their way into GPU memory at once; `0`: 768, as before 1.5 |
| `K31_RES_PROMPT_BESIDE`, `K31_RES_PROMPT_SUB_LAND` | 1, 40 (since 1.8; off with `CONTEXT=1M`, 16,384-token pieces or `K31_RES_PROMPT_NB=0`) | while a prompt is read, the experts that arrive in GPU memory are put in place beside the next layer's attention, at most 40 at a time, and each layer waits only for its own, so the station that moves more experts no longer holds the other one back: a prompt's pieces 6.4% shorter at 32K tokens and 6.9% at 128K; `0` and `0`: as 1.7.1 |
| `K31_PROMPT_ROWS_SPLIT` | `1` with two cables (`dsa` with `CONTEXT=1M`), else `0` | the stations share out the attention of a prompt's pieces by rows, in the sparse layers and, since 1.7, the linear-attention ones: a 32K prompt's pieces 14% shorter than with the sparse layers alone, first tokens 11 to 14% sooner; `dsa`: the sparse layers only, as in 1.5 and 1.6; `0`: off |
| `K31_INDEXER_LOGITS_MB` | 2048 | working memory for picking which earlier tokens the attention looks at; `512`: vLLM's, as before 1.5 |
| `K31_PROMPT_JOIN` | 4096 (0 with `CONTEXT=1M`) | a prompt's last piece of up to this many tokens is read with the piece before it; `0`: off |
| `K31_RES_PROMPT_PRICE` | `/engine/profiles/price-prompt-2bit.json` (off with `CONTEXT=1M` or 16,384-token pieces) | a prompt's experts move into GPU memory first where a 2-bit expert costs the most (layers 48-92), so the rows read as part of a prompt come out closer to the official model (inside 1.6: KLD 0.0324 against 0.0356 without it, the six long texts 0.0272 against 0.0291); `0`: one move a layer at a time, as before 1.6 |
| `K31_INPROJ_DIR` | `inproj/` beside the stripped model, when it is there | the first projection of each linear-attention layer from that folder, made ahead of time from the layer's own statistics: answers closer to the official model at the same speed (KLD 0.0261 against 0.0293 while writing answers, 0.0252 against 0.0273 over the long texts); `0`: 1.6's rounding at the start |
| `SHELF_GB` | `auto` (off with `CONTEXT=1M` or 16,384-token pieces) | up to 52 GiB of each station's CPU memory hold the exact halves of its 2-bit experts where they matter most, for a prompt's pieces to read. Alone against 1.5's settings it brought long prompts closer (KLD 0.0314 against 0.0358 over the long texts); inside 1.6, beside the new prompt order and `K31_POLICY`, it adds little closeness (0.0272 against 0.0276 with its copies off, within run-to-run noise), and without its copies the 32K prompts' pieces took 3.6% longer; it keeps 2.2 GiB of GPU memory from the first long prompt on; a host with less memory gets a smaller shelf; `0`: off, and that memory back |
| `K31_POLICY` | `/engine/profiles/policy-duo-open36.json` | in layers 36-92 every pick of an expert in GPU memory reads its row, so answers come out closer to the official model (KLD 0.0292 against 0.0346 while writing answers, measured alone), at 2.7% fewer steps a second with one conversation and 3.6% with eight; `/engine/profiles/policy-joint15.json`: 1.5's |
| `PROFILE` | `duo` | `duo-quality`: quality mode (since 1.9): the strongest experts that neither station holds in GPU memory or on its RTX in time are computed on the CPU cores and added a layer and a half later (1.9.1: KLD about 26% lower while writing answers and 15% over the long prompts); since 1.9.1 with the default mode's speed changes below but the one-write messages; since 2.0 with shorter steps of its own (2.0's release panel: 119 against the default mode's 142 tokens per second with one conversation). |
| `K31_PROMPT_FOLD` | 1 (since 1.9; off with `CONTEXT=1M` or 16,384-token pieces) | a prompt's last 1-64 tokens are read with its last piece and the conversation's state saved from inside it: next turns' first tokens 0.37 s sooner on average in agent sessions; `0`: a separate step, as up to 1.8 |
| `K31_DRAFTS_HIST`, `K31_DRAFTS_HIST_MIN` | 2, 4 (since 1.9; in quality mode since 1.9.1) | with one conversation in chat or reasoning, 7 guesses a step while the last two steps kept every guess, else 4; `K31_DRAFTS_HIST=0`: 4 a step, as 1.8 |
| `K31_LS_WORD`, `K31_LS_RECV_NOFENCE` | 2, 1 (since 1.9; 0, 0 in quality mode) | the stations' messages as one write each, without a separate arrival notice or the receivers' extra wait; the same bits; `K31_LS_WORD=0`: as 1.8 (the second follows it). Quality mode keeps the earlier form, the only one its own messages were checked with, and refuses the one-write form |
| `K31_MM_K2D` | 1 (since 1.9; in quality mode since 1.9.1) | the experts' kernel in its leaner build for answer steps; the same bits; `0`: as 1.8 |
| `K31_DRAFT_CTX_FORK` | `end` (since 1.9; in quality mode since 1.9.1) | the small model that guesses words ahead starts its part as the step's own work ends; the same bits; `head`: as 1.8 |
| `K31_BAND_HINT_DOOR` | 1 (since 1.9; in quality mode since 1.9.1) | the RTX's hints in the message that wakes it; the same bits; `0`: as 1.8 |
| `K31_COMMIT_SPLIT` | 4 (since 1.9; in quality mode 1.9.1 only, 0 there since 2.0) | the linear-attention layers' memory, from the fifth such layer on, updated beside the next step instead of before it; the same bits; `0`: as 1.8, and quality mode's since 2.0 (1.4% more answer steps a second there) |
| `K31_HQ_PIECES` | 1 (since 1.9; in quality mode since 1.9.1) | the kernel that sends each word to its experts reads its input in two parts; the same bits; `0`: as 1.8 |
| `K31_HQ_RING8` | 2 (since 1.9.1) | at steps of 8 rows that kernel reads its weights two pieces ahead instead of three and runs in one round instead of two: two conversations' answer steps 3.0% more a second, agent sessions' answers 1.7% faster; the same bits; `0`: as 1.9 |
| `K31_BAND_IDLE_S` | 30 (since 1.9) | seconds without an answer step before the RTX's service kernel rests (it starts again with the next step); `0`: never |
| `K31_RES_SCORE_WAIT`, `K31_RES_TICK_BATCH`, `K31_FNV_NATIVE` | `late`, 1, 1 (since 2.0, both modes) | the step that decides which experts move into GPU memory puts the moves already due in place before it waits for its scores, puts a step's moves in place with one GPU program, and computes the stations' check sum in native code; the same moves; quality mode's answer steps 3.6% to 3.8% more a second; `early`, 0, 0: as 1.9.1 |
| `K31_RES_SPLIT` | 1 in quality mode, 0 in the default mode (since 2.1) | the decision which experts move into GPU memory is worked out while the next step runs, from the same scores, instead of before it: the same moves at the same steps, the RTX's new experts one step later; in the default mode it gained 0.8% for 2.9% more KLD while writing answers, so it stays off there; `0`: as 2.0 |
| `K31_LATE_ROWW` | `1,0.665,0.432,0.266,0.18` in quality mode (since 2.1) | in a one-conversation step the CPU cores compute first the experts of the rows most likely to be kept (the chance of each of the five rows); empty: every row alike, as 2.0 |
| `K31_MM_LEAN`, `K31_MM_GATE_LATE` | 1, 1 (since 2.1) | the experts' kernel starts an answer step's call without the trips to GPU memory it does not need, and does not wait for the processor that the RTX's request still holds; the same bits; `0`, `0`: as 2.0 |
| `K31_HQ_EARLY_DSA` | 1 (since 2.1) | in the 24 full-attention layers the kernel that sends each word to its experts starts beside the end of the layer's attention, as in the others; the same bits; `0`: as 2.0 |
| `K31_LS_VSPLIT_CHECK` | 1 (since 2.0) | a step's last messages, the output layer's halves, carry their own checks in every step, also where vLLM's own sampler takes it; `0`: 1.9.1's forms (both stations must agree: they do not pair otherwise) |
| `JIT_CACHE`, `JIT_CACHE_DIR` | 0 | `1`: some of the kernels compiled at start, FlashAttention's among them, are kept for the next start in `JIT_CACHE_DIR` (default: a folder for each image under `STATE`); a trial, not measured yet |
| `HEALTH_S`, `TIMELINE` | 2, 1 (since 2.0) | how often, in seconds, a start asks whether the engine is ready (`10`: as before 2.0); `TIMELINE=0`: no line at ready with the start's parts |

A setting given in the environment of `./duo.sh up` reaches both stations, so each of 1.5's and 1.6's settings turns
off with one line, for example `K31_PROMPT_JOIN=0 ./duo.sh up` or `SHELF_GB=0 ./duo.sh up`.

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
| `engine/k31_engine/vsplit.py`, `duo/vsx.cu` | the output layer's halves between the stations, and their checks |
| `engine/k31_engine/residency.py`, `stager2.py` | which experts move into GPU memory, and when; putting a step's moves in place |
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

Contributions: [ebfio](https://github.com/ebfio) found and fixed a bug that made the two stations part again and again,
until a restart, after one of them had gone on alone (1.4.1), and contributed the experimental three-station mode (1.8:
pull requests #1, #3, #4 and #6) and the reference runner's new 2-bit formats and streaming (issue #5). cclee
contributed the RTX's rest when nothing is being answered (1.9: pull request #7).

Papers and articles behind what is here:

- The model's own parts this design has to keep in step: its sparse attention and the indexer that picks the tokens
  each row reads, DeepSeek-AI, [DeepSeek-V3.2: Pushing the Frontier of Open Large Language
  Models](https://arxiv.org/abs/2512.02556); its linear attention, split here between the stations by heads, Kimi
  Team, [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692).
- Guessing a few words ahead and checking the guesses in one step: Leviathan, Kalman and Matias, [Fast Inference from
  Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192); Chen et al., [Accelerating Large Language
  Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). Fewer guesses for each answer when more
  answers run at once: Liu et al., [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving
  Goodput](https://arxiv.org/abs/2406.14066). More guesses while the guesses keep being right (1.9): Mamou et al.,
  [Dynamic Speculation Lookahead Accelerates Speculative Decoding of Large Language
  Models](https://arxiv.org/abs/2405.04304); Huang, Guo and Wang, [SpecDec++: Boosting Speculative Decoding via Adaptive
  Candidate Lengths](https://arxiv.org/abs/2405.19715). Guesses copied from earlier text of the conversation (1.8): Yang et al.,
  [Inference with Reference: Lossless Acceleration of Large Language Models](https://arxiv.org/abs/2304.04487); copied
  from earlier prompts and answers, for agent sessions: Oliaro et al., [SuffixDecoding: Extreme Speculative Decoding for
  Emerging AI Applications](https://arxiv.org/abs/2411.04975).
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
- Checking data where it is used rather than trusting the link that carried it (2.0's checks of a step's last
  messages): Saltzer, Reed and Clark, [End-to-End Arguments in System
  Design](https://web.mit.edu/Saltzer/www/publications/endtoend/endtoend.pdf) (ACM Transactions on Computer Systems,
  1984).
- The same bits from the same work: He, [Defeating Nondeterminism in LLM
  Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/); sums kept in integers, so
  their order does not change the result, Le Grand, Götz and Walker, [SPFP: Speed without compromise, a mixed precision
  model for GPU accelerated molecular dynamics simulations](https://doi.org/10.1016/j.cpc.2012.09.022).
- A CPU thread that sends the GPU's messages: Mao et al., [UCCL-EP: Portable Expert-Parallel
  Communication](https://arxiv.org/abs/2512.19849); how such a thread compares with the GPU sending them itself:
  Hamidouche et al., [GPU-Initiated Networking for NCCL](https://arxiv.org/abs/2511.15076).
- Sharing out a long prompt's attention between machines by its tokens, with exact results (1.5): Yang et al.,
  [Context Parallelism for Scalable Million-Token Inference](https://arxiv.org/abs/2411.01783). Reading a prompt in
  fewer, larger pieces, since every piece brings each layer's experts to the GPU again (1.5's joined last pieces, and
  the 16,384-token pieces offered as a setting): Lee et al., [From Tokens to Layers: Redefining Stall-Free Scheduling
  for MoE Serving with Layered Prefill](https://arxiv.org/abs/2510.08055).
- Keeping each expert as a high and a low half of its bits, the low half added only where it matters (1.6's exact
  experts from CPU memory): Choi et al., [SliceMoE: Bit-Sliced Expert Caching under Miss-Rate Constraints for Efficient
  MoE Inference](https://arxiv.org/abs/2512.12990).
- Computing some of the experts on the CPU cores beside the GPU (1.9's quality mode): Kamahori et al., [Fiddler: CPU-GPU
  Orchestration for Fast Inference of Mixture-of-Experts Models](https://arxiv.org/abs/2402.07033).
- Passing a linear-attention layer's state between machines, so that each reads part of a sequence (1.7's split of
  those layers): Sun et al., [Linear Attention Sequence Parallelism](https://arxiv.org/abs/2404.02882).
- Rounding weights with the error of those before them carried forward, from the layer's own inputs (1.7's projections
  made ahead of time): Frantar et al., [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained
  Transformers](https://arxiv.org/abs/2210.17323).

## License

MIT (see LICENSE); third-party parts are listed in NOTICE.
