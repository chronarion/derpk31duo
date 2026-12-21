# derpk31duo

A very fast way to serve Kimi K3.1 Pro on two DGX Station GB300s, each with an RTX PRO 6000.

The two stations run every conversation together. Each owns half of the model's experts and computes the ones it owns,
and a direct cable between the two carries the halves across. If one station fails, the other finishes every answer
alone. It is built on top of [derpk31pro](https://github.com/chronarion/derpk31pro), which runs the model on one DGX
Station, and of [vLLM](https://github.com/vllm-project/vllm).

## How fast and how close

| | one station, `default` | one station, `fast` | two stations | two stations, quality mode |
|---|---|---|---|---|
| answering, one conversation (tokens per second) | 76 | 103 | 142 | 119 |
| answering, 2 / 3 / 4 / 8 conversations at once, together | 109 / - / 131 / - | 147 / - / 202 / - | 234 / 278 / 339 / 476 | 206 / - / 337 / - |
| reading a prompt of 32K / 128K tokens (tokens per second) | 3,830 / 4,066 | 3,821 / 4,049 | 6,984 / 6,958 | - |
| GPQA Diamond, of 198 questions | 186.3 | 188 | 188 | - |

These speeds are one run each, right after a start. How many guessed words a step keeps depends on the text a run
happens to sample, and a single prompt's speed moves by a few percent from start to start, so compare releases by the
side-by-side figures below.

| distance from the official model (KLD; lower is closer) | one station: derpk31pro 1.9, `default` | two stations | two stations, quality mode |
|---|---|---|---|
| writing answers (32 fixed texts) | 0.0418 | 0.0264 | 0.0204 |
| six long texts of 32K tokens | 0.0465 | 0.0256 | 0.0212 |
| of these, the rows read as part of a prompt | 0.0599 | 0.0308 | 0.0264 |
| of these, the rows produced one at a time | 0.0356 | 0.0214 | 0.0169 |

2.0 makes quality mode faster, checks the last messages of every answer step whatever samples it, and starts a little
sooner.

Quality mode faster. Two changes shorten its steps without changing what they compute. First, the update of the
linear-attention layers' memory after a step runs at the end of the step again, as it did before 1.9, instead of beside
the next step: with quality mode's own work beside the next step, that is faster. Second, the step that decides which
experts move into GPU memory now puts the moves already due in place before it waits for the scores it decides from;
it puts a step's moves in place with one GPU program and writes where they went with another, where it used one program
per move; and it computes the check sum the two stations compare in native code. Each engine checks the two programs
against the one-at-a-time forms when it starts, and does not start if they differ. Side by side on 2026-12-19 against
1.9.1's quality mode: the end-of-step update gave 1.4% more answer steps a second on the release panel's own
one-conversation text; the decision step's changes gave 3.6% and 3.8% more in two pairs of starts, with the same moves
(2,302 moves, the records of where they went and 768 check sums compared with the one-at-a-time forms: none differed).
In the release panel quality mode ran 48.9 answer steps a second with one conversation,
against 1.9.1's 46.3, and 119 tokens a second against 114.

Every step's last messages checked. A step's last messages carry the halves of the output layer that picks the next
words. 1.9.1 checked them only where one GPU program sampled the step. 2.0 checks them in every step. Where vLLM's own
sampler takes the step, which is any request with a sampling setting beyond temperature 0 or 1 (the service's default
top-p of 0.95 among them), each half now carries a check of its own bytes, piece by piece, a fingerprint of what its
sender computed from, and a flag its sender raises when it knows its step is broken. A step whose output layer is not
split between the stations exchanges a short verdict instead. A failed check is seen before vLLM takes the step's
words, and the stations part. To test the checks, real messages were sent torn on purpose, with their first bytes left
out: every torn message was caught before its step's words were taken. The checks cost about 5 to 6 microseconds a step
at five rows in a unit test on one station (4.6 with plain doorbells, 6.2 with descriptor rings), about 0.03% of a
step; their cost with both stations serving was not measured for 2.0.
Each station also asks its network card itself whether it writes each message in order, for every connection, and
logs the answer: on these stations the card reports that it does. (The RDMA library's own answer is still "no
guarantee", given without asking the card; [how it works](#how-it-works).)

Starting. Each station now asks whether its engine is ready every 2 seconds instead of every 10, and logs at ready one
line with how long each part of its start took: loading the weights, waiting for the other station, compiling, and
the rest. `JIT_CACHE=1` keeps some of the kernels compiled at start, FlashAttention's among them, from one start to the
next, so later starts skip compiling them (a trial: off unless set, not measured yet).

The default mode's decision step. The default mode now takes quality mode's changes to the step that decides which
experts move into GPU memory too (above): the moves already due are put in place before it waits for its scores, a
step's moves go in with one GPU program and their records with another, and the check sum is computed in native code.
None of them changes which experts move. In quality mode they gave 3.6% and 3.8% more answer steps a second; in the
default mode they were not measured on their own, and the release panel's numbers above include them.

Both stations must run 2.0: the format of a step's last messages changed, and a 2.0 station does not pair with one of
an earlier release. `./duo.sh down`, `git pull`, `./duo.sh up` updates both (no new model data).

1.9.1 answers two conversations at once faster, parts the two stations safely after more kinds of faults, and runs
quality mode with the default mode's speed changes.

Two conversations faster. At steps of 8 rows (two conversations, or one whose small model guesses 7 words ahead), the
kernel that sends each word to its experts now reads its weights two pieces ahead instead of three. Each of its pieces
of work then needs less of the GPU's on-chip memory and fits beside the program that plans the layer's work, so the
kernel runs in one round instead of two. It computes the same bits. Side by side on 2026-12-18, in alternating starts
(two of each): answer steps came 3.0% more a second with two conversations and agent sessions' answers 1.7% faster;
one conversation's chat and four conversations ran as before (+0.04% and -0.29%). In the release panel (2026-12-19),
against 1.9's: answer steps a second 0.3% more with one conversation, 3.3% with two, 0.7% with three and 0.8% with
four, 0.9% fewer with eight; prompts within 0.4%. Tokens a second also follow how many guesses a run keeps: with three
conversations this run kept fewer (271 tokens a second against 285).

Parting safely. A review of the code that parts the stations after a fault found three gaps. First, the last messages
of a step, which carry the halves of the output layer that picks the next words, had no fingerprint: if a station's
wait for the other's last layer gave up, or such a message arrived damaged, the step's words could come from half-wrong
results with nothing counted, and go out before the next step's check. 1.9.1 closes this for the steps that one GPU
program samples, those whose answers are all sampled plainly (temperature 0 or 1 and no other sampling setting,
logprobs or grammar): their messages now carry a fingerprint of what their sender computed from, a check of their own
bytes, and a flag the sender raises when it knows its step is broken; if a check fails or the flag is up, the
stations part before a word of that step is taken. A step that vLLM's own sampler takes is not covered yet: its halves
still cross with only the step's number. That includes every step with a request that leaves top-p unset (as the
release panel's requests did): the service then samples it at top-p 0.95, the model card's setting. Second, after
a fault a station emptied its cache of saved prompts only while answers were running, so a prompt piece read in the
broken step could be used again later; now it first waits until the GPU has finished every step already launched, then
always empties the cache, and stops its engine rather than go on if either fails (the other station then serves alone,
as when a station stops). Third, a request that vLLM had paused by itself, for room in the cache, during the broken
step could still receive that step's words; those are now dropped too. These two hold in both modes, however a step is
sampled. In quality mode the log also warns at once when a station's CPU workers stop or stall (until they serve again,
that station's corrections are left out on both stations alike: the answers stay in step, less close), and quality mode
refuses to start without the two settings that part the stations after a fault (`K31_DUO_MODES=1` and `K31_LS_ADMIT=1`,
which the profiles set). And each station now logs at start whether its network card promises to write each message in
order. On these stations the answer is always no, given by the RDMA library without asking the card ([how it
works](#how-it-works) says what that means), so `K31_LS_REQUIRE_ORDER=1`, which refuses to start without the promise,
always refuses here.

Quality mode now runs with the default mode's speed changes, 1.9's and the one above, except the one-write messages (it
keeps the earlier form, the only one its own messages were checked with), and with the default mode's single program
that chooses each token's experts and plans the layer's work, where 1.9's quality mode fell back to separate, slower
steps. Measured, it answers about as fast as 1.9's quality mode and is as close to the official model. In the release
panel (2026-12-19) it ran 46.3 answer steps a second with one conversation, against 1.9's 46.6, and 114 tokens a second
against 112 (this run kept more guesses); side by side on 2026-12-19, 0.8% fewer steps a second than 1.9's quality mode
with one conversation, 2.3% fewer with two and 1.3% more with four. Against the default mode in the same panel its
answers come 18% slower with one conversation (114 against 140 tokens a second), 18% with two (191 against 233) and
2.5% with four (329 against 337). Its KLD (2026-12-19, the table's texts): 0.0206 and 0.0203 while writing answers in
two starts, and 0.0211 and 0.0213 over the long texts; 1.9's quality mode, in one start beside them, 0.0200 and 0.0210;
the default mode 0.0272 and 0.0280, and 0.0248 twice. So both forms' KLD is about 26% lower than the default mode's
while writing answers and about 15% lower over the long texts. The two forms differ by about as much as two starts of
the same settings do, and compared text by text neither was reliably closer. (1.9's own figures, 25.1% and 17.5%, came
from another day's starts.)

Both stations must run 1.9.1: the last messages of a step changed, and a 1.9.1 station does not pair with one of an
earlier release. `./duo.sh down`, `git pull`, `./duo.sh up` updates both (no new model data).

1.9 answers faster with one conversation, starts a conversation's next turn sooner, and adds an opt-in quality mode
that writes answers closer to the official model in exchange for speed.

Faster answers. Several changes make each answer step shorter without changing what it computes. First: the messages
the two stations exchange during a step are now one write each, with no separate notice that they have arrived; the
experts' kernel runs a leaner build for answer steps; the small model that guesses words ahead starts on its part of
the step a little earlier; and the RTX's hints travel in the same message that wakes it. Side by side on 2026-12-17,
these gave 2.7% more answer steps a second with one conversation (17.99 ms a step became 17.52 ms) and agent sessions'
answers 2.0% faster; with four and eight conversations the steps came within 0.8%. Then, measured on top of them on
2026-12-18: the update of the linear-attention layers' memory after a step now runs beside the next step instead of
before it, and the kernel that sends each word to its experts reads its input in two parts, starting on the first
while the second arrives: 0.3% more with one conversation and 0.6% in agent sessions. Rerun so that timing plays no
part, both sets give the same tokens with the same probabilities as without them, to the last bit. And in chat and
reasoning, where 1.8 kept 4 guesses a step, the small model now guesses 7 while the last two steps kept every guess,
and goes back to 4 at the first miss. Side by side (2026-12-17) that ran about as fast in chat (0.04% slower) and
0.35% faster in agent sessions, and on fixed texts where whole steps' guesses often come right an estimated 2% faster;
how often it guesses 7 follows the text: in the release panel's long-form text 2.3% of the answer steps did.

A conversation's next turn starts sooner. When a prompt ends a few dozen tokens past a point where the cache can save
the conversation, 1.8 read those last tokens in a separate step; 1.9 reads them with the prompt's last piece and saves
the conversation's state from inside it. In agent sessions, side by side with 1.7.1's settings (2026-12-16), a next
turn's first token came after 1.24 s on average instead of 1.61 s, and in the slowest tenth after 1.47 s instead of
2.21 s; answers ran as fast, and the KLD stayed within the spread between runs (0.0270 against 0.0264 while writing
answers, 0.0257 against 0.0261 over the long texts). With `CONTEXT=1M` or 16,384-token pieces it stays off (not
measured there); `K31_PROMPT_FOLD=0` turns it off.

Quality mode (opt-in: `PROFILE=duo-quality ./duo.sh up`). In the default mode, an expert that a step needs but neither
station holds in GPU memory, or on its RTX in time, is replaced by that expert's average output. Quality mode computes
the strongest of those experts on each station's CPU cores, beside the GPU, from the same 2-bit copies, and adds the
difference to the layer a layer and a half later. Measured on 2026-12-17: the KLD while writing answers was 25.1% lower
than without it and over the long prompts 17.5% lower. In 1.9 quality mode ran without the default mode's 1.9 speed
changes above (it had been measured without them; 1.9.1 adds them). So with one conversation its answers came about 18%
slower than the default mode's (the release panel, 2026-12-18: 112 against 137 tokens per second); against 1.9 without
those speed changes (2026-12-17) they came 13.5% slower with one conversation, 5.6% slower with two and as fast with
four. Both stations need the same profile; `./duo.sh up` passes it on.

The RTX PRO 6000 now rests when nothing is being answered: its service kernel parks after 30 seconds without an answer
step and starts again with the next one, contributed by cclee (pull request
[#7](https://github.com/chronarion/derpk31duo/pull/7)). On the pull request's own two stations, an idle RTX drew about
100 to 110 W while its kernel polled at full use, and about 8 to 17 W once parked and settled into its lowest power
state, about 15 seconds after the park. This release's panel (2026-12-18) read each RTX once, about 45 seconds after the
last answer: parked and at 0% use, but not in its lowest power state, at 84 to 90 W; it did not measure the saving.
`K31_BAND_IDLE_S=0` keeps it running as before.

Two stations are closer to the official model than one station's `default`: while writing answers, and since 1.2 also
over long texts, including the rows read as part of a prompt. 1.2 gets there by moving the experts a long prompt needs
into GPU memory while the prompt is being read; 1.5 moves more of them, sooner.

1.8 writes agent answers faster. When one conversation is being answered and its prompt holds a tool's result (a file
an agent read, a command's output), the small model that guesses words ahead now guesses 7 words a step instead of 4 once
the answer's reasoning is done, the 7 it was trained for; and where the answer's last words repeat earlier text of the
conversation (a path, the lines around an edit, a file it wrote), the guesses are that text's continuation, copied. A
copied guess carries all of its probability on one word, and the model's own probability decides whether it is kept, so
answers are drawn from the model's probabilities as before. Chat and reasoning keep 4 guesses. Side by side with 1.7.1 on
2026-12-16 at one conversation, answers came 2.1% and 2.6% faster in two sets of agent sessions written by Kimi models
(coding with pi, and Hermes Agent) and 14.5% and 12.5% faster in two sets of real users' coding sessions, which repeat
more of what is already in the conversation; chat ran within about half a percent. Forced through the same fixed texts,
7 guesses a step against 4 left the KLD where it was (0.00003 lower, two runs of each). With two or more conversations
at once the answers keep 1.7.1's guesses: copying there is not measured yet (`K31_COPY_MANY=1` turns it on). It needs
the guessing model's 7 trained positions (`DRAFTS=7`, which the profile now sets) and two stations; `K31_COPY=0` turns it
off and gives 1.7.1's guesses, and with `CONTEXT=1M` it stays off (not measured there).

1.8 also reads prompts faster. While a prompt is read, each station moves experts that the prompt needs into GPU memory,
and the two stations work through the layers in step. Until now a station stopped at every second layer until all the
experts that had arrived were in place, and the other station waited for it; now they are put in place beside the next
layer's attention, each layer waits only for its own, and at most 40 take their place at a time, the rest a little
later, so the station that moves more experts no longer holds the other one back. Side by side with 1.7.1's settings
(2026-12-16), a prompt's pieces took 6.4% less time at 32K tokens and 6.9% less at 128K and its first token came 5.5%
sooner at 32K tokens and 6.2% sooner at 128K. Inside 1.8, with this change turned off, the pieces took 0.2% and 7.7%
longer at 32K and 128K tokens. The KLD stayed where it was. `K31_RES_PROMPT_BESIDE=0` with `K31_RES_PROMPT_SUB_LAND=0`
gives 1.7.1's way back.

1.8 also adds an experimental mode for three stations, each cabled to the other two, contributed by
[ebfio](https://github.com/ebfio) (pull requests [#1](https://github.com/chronarion/derpk31duo/pull/1),
[#3](https://github.com/chronarion/derpk31duo/pull/3), [#4](https://github.com/chronarion/derpk31duo/pull/4) and
[#6](https://github.com/chronarion/derpk31duo/pull/6)). The three stations share out the experts in three, and every sum
that crosses between them is added in the same order on each, so that all three get the same bits ([three
stations](docs/trio.md), [the order of the sums](docs/nway-reduction.md)). We have two stations, so we checked that the
new code leaves them as they were. Side by side with 1.7 on 2026-12-16, run so that timing plays no part, it gave the
same tokens with the same probabilities, to the last bit. Served (two starts of each), answer steps a second were within
0.3% of 1.7's at one, four and eight conversations and a prompt's pieces took as long; first tokens of long prompts came
up to 3.0% later, within the few percent single prompts move between starts. The KLD stayed within the spread between
starts of 1.7: 0.0274 while writing answers and 0.0256 over the six long texts, where four starts of 1.7 read between
0.0261 and 0.0272 and between 0.0254 and 0.0259. Three stations are tested by ebfio, as we have no third station. ebfio
also gave the reference runner (`tools/runner`, which computes the official model's outputs that the KLD is measured
against) new 2-bit formats and a way to stream the weights from CPU memory or over HTTP, so that it runs on a GPU with
16 GB ([issue #5](https://github.com/chronarion/derpk31duo/issues/5)).

1.7.1 fixes a fault that every release since 1.0 had. When a prompt was one token longer than a multiple of 64 tokens
(between 1.0% and 1.7% of the prompts in the agent sessions it was checked on), every step of its answer put a new copy
of the linear-attention layers' state into the cache, at the place where the conversation's next turn picks up. Within a
few dozen steps these copies pushed other conversations' saved prompts out of the cache, and then the prompt's own
state. The conversation's next turn then started from one of the copies, a state from later in the answer: two stations
found that their results differed, parted, emptied the cache and read the conversations under way again, so no wrong
text went out but replies were slow for a while; a station serving alone went on from the wrong state. 1.7.1 saves that
state once, from the step that ends there. Side by side with 1.7 on 2026-12-16, another conversation's saved prompt was
still in the cache after such a prompt and its 256-token answer, where 1.7 had dropped it; answers and prompts run as
fast as in 1.7 (the release panel on 2026-12-16: answer steps a second within 1.2% of 1.7's at one to eight
conversations; prompts right after the start no slower, within the few percent single prompts move between starts).

1.7 reads prompts faster and writes answers closer to the official model. With two cables the stations now also share
out the linear-attention layers' work on each piece of a prompt, and each engine loads the first projection of those
layers made ahead of time from their own inputs ([how it works](#how-it-works)). Side by side with 1.6's settings on
2026-12-15, a prompt's pieces took 4.2% less time at 32K tokens and 1.7% less at 128K and its first token came 2.8%
sooner at 32K tokens and 2.6% sooner at 128K; while writing answers the KLD is 0.0271, against 0.0295, and over the six
long texts 0.0254 against 0.0282 (0.0303 against 0.0336 on the rows read as part of a prompt; one start of each, a
second start of 1.7 within 0.0011 of the first). Each change does its own part: without the linear-attention layers'
split the pieces took 10.5% and 1.2% longer, and without the projection made ahead of time the long texts' KLD was
0.0023 higher. Answers run as fast as in 1.6 (steps a second within 0.4% at one, four and eight conversations), and at a
prompt piece's peak 5.8 GiB of GPU memory stayed free at the lowest station, against 4.9 with 1.6's settings. The
projection comes as a 13 GB folder with the model data (see getting started); without it the engines start with 1.6's
rounding and say how to get it. The table's prompt speeds are one prompt each, timed right after a start, and move by a
few percent from one start to the next (1.6's table read 6,542 / 6,517), so compare releases by the side-by-side
figures.

1.6 brings answers and long prompts closer to the official model. Over the six long texts the KLD is 0.0272, against
0.0316 with 1.5's settings on the same build; 0.0324 against 0.0372 on the rows read as part of a prompt, and 0.0229
against 0.0269 on the rows produced one at a time; while writing answers it is 0.0291, against 0.0332 (one start of
each, side by side on 2026-12-15; a second start of 1.6 read within 0.0007 of the first). Two changes carry it ([how it
works](#how-it-works)). A prompt's experts move into GPU memory first where a 2-bit copy costs the most: that gives
0.0032 of the gain on the rows read as part of a prompt and 0.0019 of the long texts' (measured by turning it off inside
1.6). And in layers 36-92 every pick of an expert held in GPU memory now reads its row, where before, in most of them,
only a token's strongest picks did: that gives the rest, and all of the gain while writing answers. A third change, a
shelf in each station's CPU memory with the exact halves of its 2-bit copies for a prompt's pieces to read, adds little
on top of those two. What it buys, measured with its copies off in one start each: without it the 32K prompts' first
tokens came 1.4% later and their pieces took 3.6% longer (at 128K no difference), and the long texts' closeness moved
within run-to-run noise (0.0272 with it, 0.0276 without). What it costs: 2.2 GiB of GPU memory from the first long
prompt on, at rest too, and up to 52 GiB of pinned CPU memory a station (all 52 on these stations). It stays on by
default, as in these readings, and `SHELF_GB=0` turns it off. In exchange for all of 1.6, answers take 2.8% fewer steps
a second with one conversation, 4.3% with four and 3.7% with eight; first tokens come as soon as before (within 1%); at
rest 10.7 GiB of GPU memory stay free, against 13.5 in 1.5's panel; and at a prompt piece's peak 4.6 to 5.1 GiB stayed
free at the lowest station, against 8.2 with 1.5's settings. With `CONTEXT=1M` and with 16,384-token pieces the shelf
and the new prompt order stay off: neither was measured there.

1.5 reads prompts sooner and closer to the official model. In its release panel, prompts of 32K and 128K tokens read 5%
and 8% faster right after a start than in 1.4's (6,604 and 6,580 tokens per second, against 6,289 and 6,110). With
`CONTEXT=1M` a prompt of a million tokens took 184 s to its first token instead of 276, side by side with 1.4.1's
settings and without the larger budget for a prompt's experts, which 1.5 leaves off there ([long
conversations](#long-conversations-up-to-1m-tokens)). Over the six long texts the KLD is 0.0333, against 1.4's 0.0378,
and 0.0417 against 0.0500 on the rows read as part of a prompt; while writing answers it is 0.0337, against 0.0342. What
changed ([how it works](#how-it-works)): the stations decide which experts a prompt needs from the piece they have just
read, and keep up to twice as many on their way; with a second cable, they share out the sparse attention's work on each
piece over it; the step that picks which earlier tokens the attention looks at gets more working memory; and a prompt's
short last piece is read with the piece before it. In exchange, reading a prompt takes more GPU memory for a moment: at
least 7.5 GiB stayed free on either station, against 10.2 with 1.4.1's settings. At rest 13.5 GiB stay free instead of
15.2, as 1.5's larger pieces, the shared rows and the larger working memory keep room of their own.

1.5's answers ran as fast as 1.4's: at one to eight conversations the steps a second came within 0.9% of 1.4's panel.
The tokens per second in the table also follow how many guessed words are taken, which varies from run to run (1.4's two
runs differed by up to 5%).

1.4 keeps the keys and values of the small model that guesses words ahead in each station's CPU memory, in 8 bits, where
the GPU reads them in place. The conversations get 47% more room in GPU memory: 691,106 tokens instead of 469,099, so
2.6 conversations of 262,144 tokens fit at once instead of 1.8. And 4.4 GiB more GPU memory stays free: 15.2 GiB at rest
instead of 10.8, and at least 9.2 GiB instead of 4.8 while eight long prompts are read. In exchange, answers run 0.3 to
1.8% slower (one to eight conversations, measured side by side with 1.3's layout on 2026-12-12), and each station sets
aside 9 GiB of CPU memory for those keys and values.

The two-station speeds are 2.0's release panel's, of 2026-12-21, with images on: lil-bench through the service
(30-second cells at temperature 1, one run; prompts timed to their first token, read right after the start); quality
mode's are the same panel's, 30-second cells after a start in quality mode. They are the panel's second run: its first,
after a long day of engine starts on the same stations, read prompts 5% to 9% slower, and they read as fast as
1.9.1's again once the page cache was dropped and memory compacted
([problems and what to do](docs/operations.md#problems-and-what-to-do)). The two-station KLD column is 1.8's: 1.9's,
1.9.1's and 2.0's faster answer steps give the same bits, and 1.9's next-turn change kept the KLD within the spread
between runs. The quality-mode KLD column is 1.9.1's, from 2026-12-19, two starts averaged, with the same harness, texts
and prompts: 2.0's changes to quality mode keep its decisions and its bits. The two-station KLD column is 1.8's default in one start, side by side with 1.7.1's settings on 2026-12-16,
with derpk31pro's KLD harness and the same texts and prompts as the one-station column, which is one of the two stations
alone with derpk31pro 1.9 (2026-12-12); 1.4's and 1.5's readings are their release panels' and 1.6's and 1.7's their
side-by-side comparisons', with the same harness. Each side-by-side reading (1.8 against 1.7.1's settings, 1.7 against
1.6's, 1.6 against 1.5's, 1.5 against 1.4.1's: each new setting off) started both stations afresh. The one-station
speeds and GPQA Diamond are derpk31pro 1.8's as released (its README); the two stations' GPQA Diamond is 1.2's release
panel's (2026-12-12, at the model card's settings with 8 questions at a time), not run again since. Failover capacity,
from 1.0's panel (2026-12-11): after one station's engine was stopped, the other one alone answered at 110 / 181 / 269 /
397 tokens per second with 1 / 2 / 4 / 8 conversations, reading the stopped station's half of the experts from its drive
as they were needed; this is not a one-station comparison, and the KLD was not measured while alone.

Older one-station KLD readings, from other trees: 0.0452 for `default` and 0.0896 for `fast` in derpk31pro 1.8's README
(its own harness, 2026-11-21); 0.041 and 0.071-0.073 with this harness on 2026-12-09.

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
few tokens, about 57 steps a second.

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
sum. Beside the other two changes the shelf adds little (above).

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
| `K31_COPY` | 1 (since 1.8; off with `CONTEXT=1M`) | copy drafts: with one conversation, an agent session's answer gets 7 guesses a step once its reasoning is done, and copies of earlier text of the conversation where it repeats it (answers 2.1% to 14.5% faster in agent sessions, chat within about half a percent); `0`: 1.7.1's guesses, 4 a step |
| `K31_COPY_MANY` | 0 | `1`: copy drafts with two or more conversations at once too (not measured) |
| `K31_RES_PROMPT_NOW` | 1 | which experts a prompt needs in GPU memory is decided from the piece just read; `0`: from the piece before it, as before 1.5 |
| `K31_RES_PROMPT_NB` | 1 (0 with `CONTEXT=1M`) | up to 1,536 of a prompt's experts on their way into GPU memory at once; `0`: 768, as before 1.5 |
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
