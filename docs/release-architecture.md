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

Since 1.9.1 (`engine/k31_engine/duomode.py`, `verify1.py`, `vsplit.py`), after a review of this path:

- **The sampling head's messages are checked too.** After the last expert layer, the two messages that carry each
  station's half of the output layer and of the guesses' check (`K31_VERIFY1=3`) carried only their step's number. A
  station whose receive of the last layer gave up, or a message that landed torn, let its peer sample from half-wrong
  logits with clean counters, and station A streams what it samples. Each message now ends in a trailer with the
  sender's checksum of the head's input rows, a digest of the message's own words, and a flag the sender sets when one
  of its receives in that forward gave up. The receiver checks all three, counts a failure in the head exchange's status
  words, which the hooks read like the lockstep's, and uses its own values in place of the peer's. The trailer changed
  the messages' layout: a 1.9.1 station refuses to pair with an earlier one. This covers the steps that
  `K31_VERIFY1=3`'s kernel samples: requests at temperature 0 or 1 with no other sampling setting (no top-k, top-p,
  min-p, penalties, bias or logits processors: vLLM's `needs_logits_processing` off), no logprobs and no grammar. A
  step that vLLM's own sampler takes still gathers both halves of the logits (`K31_LS_VSPLIT`'s path G) in messages
  that carry only their step's number, length and tag (`duo/vsx.cu`), and so still has the gap described above. Every
  request with a top-p below 1 takes that path, and the service gives a request that sets no top-p 0.95
  (`GEN_DEFAULTS` in `engine/k31.sh`). The release panel's requests set no top-p: in its default run the kernel
  sampled fewer than 1,000 of the 8,677 answer steps whose head was split.
- **The failover drains, always resets, and fails closed.** Before it releases anything, the station waits for the GPU
  to finish every forward of the broken epoch (the two vLLM keeps in flight, and the work beside them on other streams),
  so none of them writes a block of the KV cache after it is freed. Then it resets the prefix cache whether or not
  requests are running: a prompt chunk of the broken epoch may have registered blocks for a request that has ended
  since. If the wait or the reset fails, the engine stops rather than serve; the front treats that as a lost station.
- **vLLM's own preemptions are covered.** The reset preempts the running requests with their outputs in flight dropped.
  A request that vLLM had preempted by itself, for room in the KV cache, in the batch after the broken forward still had
  an output due; it is now marked the same way, so no token of the broken forwards reaches it.
- **The network card's write ordering is logged at start.** Each station logs, for its queue pair to the other, what
  `ibv_query_qp_data_in_order` reports about the order in which its card places the other station's RDMA writes
  (`K31_LS: RDMA writes to B placed in order: ...`; the line names the other station). `K31_LS_REQUIRE_ORDER=1` refuses
  to start unless the answer is whole-message ordering.

  On these stations the line reads `no guarantee (caps 0)`. libibverbs returns 0 for this query on any non-x86 host
  without asking the card. rdma-core 60 added a flag that asks the card anyway, which the engine does not pass (here it
  loads the host's rdma-core 58), and the manual limits the answer to CPU readers in any case. So
  `K31_LS_REQUIRE_ORDER=1` refuses every start here. The receive's premise, that a write's bytes are in GPU memory once
  its last word is, rests on the card placing one write's bytes in order on an RC queue pair that asks for no
  out-of-order placement, on PCIe order (the regions ask for no relaxed ordering) and on the GPU making such writes
  visible in order (CUDA's GPUDirect RDMA writes ordering: all devices). The start-up line establishes none of them; no
  input checksum has differed in millions of exchanges. A torn message is caught today as follows. Every message of a
  layer (the experts' sums, the shared experts' halves, the attention's heads, quality mode's late rows, a prompt
  piece's sums) changes what the receiver computes next, which a later expert layer's trailer compares through its
  input checksum inside the forward. The sampling kernel's two messages carry a digest of their own words. The prompt
  rows' blocks and states are summed again after they land. Not caught inside the forward: the last layer's messages
  and path G's halves in steps vLLM's sampler takes, and the last layer in steps whose head is not split (one logits
  row: a prompt's first token). There a torn message can change a token: on both stations alike, with no failover, or
  on station A alone, which streams it a step before the stations part.

Since 2.0 (`engine/k31_engine/vsplit.py`, `duo/vsx.cu`, `engine/k31_engine/lockstep.py`, `duo/duolink.cc`), those gaps
are closed:

- **Path G's halves are checked.** Each half of the logits that crosses in a step vLLM's sampler takes ends in a
  48-byte trailer: a digest of the half's own words, the sender's checksum of the head's input rows, and the flag its
  sender sets when one of its receives in that forward gave up. The receiver checks the digest piece by piece, in
  16 KiB chunks as it copies them (`k_vsx_ring_chunks`, `k_vsx_assemble_chunks`), and compares the head's input with its
  own. A torn message in the last expert layer changes the head's input on the station that received it, so the two
  checksums differ. Steps whose head is not split (one logits row, more than 64 rows) exchange a 64-byte verdict word
  with the same three fields. A failure is counted in the head's status words, which the duo modes' watch reads before
  vLLM takes the step's tokens, and the stations part. `K31_LS_VSPLIT_CHECK=0` keeps 1.9.1's forms; the handshake's
  magic differs, so the two forms never pair.
- **The card is asked directly.** For every queue pair (the lockstep's, the second cable's, the head's), the start-up
  line also gives the card's own answer, read through DEVX: the queue pair context's `data_in_order` bit and the device's
  `qp_data_in_order` capability. On these stations both read 1: the card reports that it places each write's bytes in
  order. That covers the card's placement for a CPU reader. The GPU's view of the same writes, and PCIe order, rest on
  the arguments above, and the checks catch what they would miss.
- **Every queue pair's line, and status word 2.** The ordering check now asks about every queue pair, not only the
  lockstep's, and a nonzero status word 2 counts in the duo modes' `broken()` like the others.
- **Tested with real tears.** `K31_LS_TEAR=N` (tests only) sends the N-th message of the last expert layer with its
  first bytes missing, so it lands torn in the other station. On one GB300 and its card in loopback, every torn path-G
  half was caught on the receiving station before the step's tokens, and a torn last-layer message was caught on both.
  The cost per step at five rows, measured piece by piece on one station: +4.6 microseconds with plain doorbells and
  +6.2 with descriptor rings (+8.2 and +8.3 with a single digest), about 0.03% of a step. The cost with both stations
  serving was not measured for 2.0.

With the lockstep, the late tier (quality mode) refuses to start without `K31_DUO_MODES=1` and `K31_LS_ADMIT=1`: every
wait that can give up relies on this watch. The default mode starts with a warning instead.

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
