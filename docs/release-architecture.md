# How the two stations serve together

This is the design record of the service: how both stations start every request at the same step, how prompts and
answers share the steps, how stop strings and departing clients are handled, and what happens when something fails.
[sharding-attempts.md](sharding-attempts.md) lists everything that was tried before it, with its numbers.

Names: **LOCK** is the lockstep: both stations compute every forward, each the experts it owns, and exchange their
halves at every layer. **HOME** is a station serving alone, as derpk31pro does on one station. Station A is the one that
dials when the engines start, station B the one that listens. A "forward" is one model forward over the tokens a step
schedules.

## Every conversation on both stations

The service runs every conversation in LOCK, from one to eight at once. HOME exists only for failures: a station that
loses the other goes on alone.

The other design was to run one conversation per station ("homes") from two conversations on. It was measured (two
ordinary engines behind a router: 107.5 / 215.0 / 253.4 / 309.0 tok/s at one to four conversations) and set aside for
LOCK, which is closer to the official model (rot32 0.034-0.036 against 0.073 for one station's `fast` profile) and
simpler to operate. What LOCK costs instead, plainly:

1. **Prompts interrupt everyone.** A prompt is read on both stations, in steps that every other conversation waits
   through; with homes a prompt kept off the other station.
2. **The keys and values of all conversations share one station's memory** (691,106 tokens since 1.4), where homes have
   twice that.
3. **One failure stops all conversations at once** (they go on at one station's speed), where homes lose half.
4. **More must repeat bit for bit on both stations**: every batch shape with several requests.

## Who runs when (`engine/k31_engine/lsadmit.py`)

The front numbers its commands: a request or an abort. Every message between the stations carries, in its control byte,
the highest number up to which its station has received every command. Two rules, the same on both stations:

- while anything runs: before forward n, apply every command up to the smaller of the two numbers the stations sent in
  forward n - 2. Both are known by then: vLLM keeps two steps in flight, so a station launches forward n - 1 before it
  has read what forward n - 2's messages said, and forward n is the first one launched after them.
- when nothing runs and no started request waits: the next commands up to and including one request, as soon as they
  are here. Both stations become idle at the same forward, so they start the same request next.

A request waits at most about two forwards longer than on one station. `engine/tests/test_lsadmit_cpu.py` runs two model
stations with random arrivals, aborts, end-of-text tokens, token limits and empty steps, and checks that they run
identical batches (10,000 commands over 6 seeds). It found one hole before any GPU ran: a decode step that came out
empty, with a request already started, looked idle to the station that had heard the next command.

When the KV cache has no room for a prompt, the step runs vLLM's schedule a second time, for the answers. vLLM
hands the first call what it gathered since the last step (requests that ended or were preempted, images to forget,
blocks to zero), and until 1.6 that was lost with the first call's output: while a prompt waited for room,
conversations that ended kept their places in the engine, and once those and the running ones passed eight, the
next new conversation stopped both engines ("No free indices"). Since 1.6 the first output's content goes into the
second by a rule for each of its fields, and anything the rules cannot merge goes out alone as an empty step; the
batches are the same as before (`engine/tests/test_lsadmit_drop_cpu.py`).

## Prompt steps and answer steps apart

While any conversation is answering, a step reads prompt rows only, and then 16 steps run answer rows only
(`K31_LS_DECODE_BETWEEN`). Mixed steps could be made to repeat, but they are the slower rule for everyone: a step with
any prompt rows pays most of a prompt chunk's fixed cost (the experts its rows pick must cross to the GPU once, and 512
rows already pick nearly every expert of a layer), and gives each other conversation one step for it.

Smaller prompt chunks do not help either: a chunk pays that fixed cost whatever its rows, so cutting chunks slows
prompts far more than it speeds the answers. A chunk that other conversations wait for has 4,096 rows; a prompt read
while nothing else runs has 8,192. For the same reason, since 1.5 a short last chunk of a prompt read alone (up to 4,096
rows) is joined to the one before it.

**Repeating the attention's choice of tokens.** The model's sparse attention picks the tokens each row attends to (a
top-k over the scores of every earlier token). Both stations must pick the same tokens in the same order. For prompt
rows, vLLM's own choice repeats: in a test on one GB300 it gave the same picks in the same order 6 of 6 times at 8K to
128K tokens of context. For answer rows it does not (0 of 4 past 2,048 tokens of context), so every answer step takes a
top-k that repeats bit for bit (`K31_DSA_UPSTREAM`, `engine/k31_engine/dsa_fused.py`), whatever its shape. A prompt step
can still hold rows that vLLM treats as answer rows by their length alone: a prompt's last few tokens (up to 1 + the
drafts) beside another prompt's chunk, or what a prefix hit leaves of a prompt. Those take DeepSelect, the prompt rows'
own top-k (`K31_DSA_DECODE_TOPK`); vLLM's answer-row top-k parted the stations on two such rows in a rehearsal before it
(docs/sharding-attempts.md, 62).

## Stopping

The engines stop on tokens only (end-of-text, `stop_token_ids`, `max_tokens`). Stop strings belong to the front
(`duo/front.py`): it removes them from the request, finds them in the text (holding back text that may start one), ends
the client's answer there, and sends both engines an abort command. A client that goes away is the same command. A
request that both engines refuse (an HTTP 4xx answer) uses up its number as an empty command.

## The front (`duo/front.py`)

The client reads station A's stream; station B's copy is read to its end too. If A fails in the middle of an answer, the
client's answer goes on from B's copy at the same character. After a failure that sends both engines to HOME, A's copies
go on and B's are closed, new requests go to one engine each, and the lockstep starts again once nothing runs. With one
station down, requests go to the other alone; the stopped station joins again with `./duo.sh restart`.

## Leaving the lockstep

No forward is repeated and no message asks the other station to leave. The GPU programs count, in the lockstep's status
words, every receive or send that gave up and every input that differs from the other station's (each message carries
a checksum of what its sender computed from). Hooks in vLLM's scheduler read those words before every batch is made and
before every batch's output is taken. If anything was counted since the lockstep began, the station goes to HOME: what
is in flight is dropped, and every running request is read again from its tokens. That costs nothing while the lockstep
holds, covers prompt chunks too, and is right when each station holds the attention states of half of the heads only.
The price: after a failure the running conversations are read again (a 60,000-token one, about 15 s).

Alone, a station runs the graphs it captured for HOME at start-up, in which nothing waits for the other station: the
drafter takes its whole vocabulary head, with graphs of its own for every draft count. A guard counts any message
launched while a station is alone (there should be none) and refuses one captured into the HOME graphs.

A receive waits at most 1 s for the other station inside an answer step (`K31_LS_TIMEOUT_MS`) and 20 s inside a prompt
chunk, and up to ten minutes until the front's warm-up is over (`K31_DUO_WARM_MS`: each station compiles its GPU code
in its own time). After a lost link the program that rings the network card keeps
acknowledging rings without sending, so no GPU program waits for it.

## Testing without GPUs

`duo/sim` runs vLLM's real API server, engine core and scheduler twice without a GPU, with a stand-in for the model,
the real admission, modes and front, and the clients of `duo/lcfront.py`: `bash duo/sim/run.sh`. It found, before any
GPU time: requests of one step starting in different orders on the two stations, structured output never starting,
aborted requests' streams never ending, a refused request's number leaving a hole, a lost prompt chunk hidden by the next
one, and a broken argument in the test clients themselves.
