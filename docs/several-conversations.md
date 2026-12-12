# Two to four conversations, and prompts, in the lockstep

What LC2 measured (12-11 04:40, A's log; C1 to C4: one to four conversations at once):

| | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| tok/s, together | 132.5 | 198.1 | 169.2 | 242.1 |
| conversation-steps/s | 50.2 | 62.5 | 59.4 (the 20-row graph) | 77.3 |
| target graph, ms | 17.5 | 29.7 | 47.6 | 47.6 |
| reference: one conversation per station, at the default profile's closeness | | 65 | 76 | 88 |

Prompts: 2,767 / 2,693 tok/s in 4,096-row chunks; one station alone 3,830 in 8,192-row ones.

With several conversations a layer takes one MegaMoE call for all rows (K31_DECODE_JOINT=2), one exchange for all rows
(K31_LS_JOINT=1), and one RTX call per conversation. None of what made C1 fast was made for more than 6 or 8 rows.

## The pieces (all off by default; predictions made before any run, 12-11 05:30-06:05)

Change of a layer's time, us.

| flag | what it does | C2 | C3 | C4 |
|---|---|---|---|---|
| K31_JOINT_FRONT=1 | the routing front's kernel for the batch, one block per conversation: the top-k, the owner mask and the plans, in place of vLLM's top-k, a mask kernel and one plan kernel per conversation | -10 | -25 | -40 |
| K31_LS_JOINT_LEAN=1 | the joint band finish writes the partial into the send slot and rings; the exchange only receives | -8 | -10 | -12 |
| K31_BAND_PIPE=1 | the RTX takes the next conversation's call while it computes one | the RTX's answer -10 | -20 | -35 |
| K31_BAND_QSEND_J=4 | the joint send plans its calls by warps, as one conversation's send does (it still planned the old way, 16-21 us) | the answer -12 | -12 | -12 |
| K31_BAND_HINT_J=1 | one hint for the batch, right after its picks are known (joint calls had none) | the answer -8 | -8 | -8 |
| K31_BAND_AHEAD=12 | between two layers the RTX reads into its L2 the records that the next layer's last calls used. Simulated on recorded routing: 20-45% of a call's experts are among the last call's | the answer -10 | -12 | -15 |
| K31_DECODE_JOINT_DENSE=20 | C4's router, latent down, shared experts and up-projection in one call of 20 rows, not two of 10 | 0 | 0 | -20 |

The RTX's answer is later than MegaMoE's end by about 15 / 36 / 60 us at C2 / C3 / C4 (two, three, four calls of 44 us in a
row against MegaMoE's 72 / 95 / 115): its pieces count until that is gone. Together: the target graph 26.5 / 32.5 / 37.5 ms at
C2 / C3 / C4, 69 / 84 / 96 conversation-steps/s.

## Fewer drafts per conversation (K31_DRAFTS_BY, off by default; predictions 12-11 06:32, before any run)

A step verifies four drafts of every conversation. The third and fourth are right in 27% and 18% of the steps, but their
rows cost as much as the others', and with several conversations every row costs more than alone. K31_DRAFTS_BY=4,3,3,3:
four drafts with one conversation, three with two to four (vLLM's num_speculative_tokens_per_batch_size, and one count for
all conversations of a step: k31_engine/drafts.py). Two conversations then have 8 rows (6 with two drafts), one call per
layer: what makes one conversation fast, they get too. Four have two RTX calls a layer, not four.

Tokens a step by drafts (the odds above): four 2.54, three 2.36, two 2.10. With the pieces above:

| drafts each | C2: step, conversation-steps/s, tok/s | C3 | C4 |
|---|---|---|---|
| 4 | 29.5 ms, 68, 172 | 35.7, 84, 213 | 40.9, 98, 248 |
| 3 | 23.4 ms, 85, 202 | 31.7, 95, 223 | 34.9, 115, 270 |
| 2 | 21.0 ms, 95, 200 | 29.5, 102, 213 | 31.4, 127, 267 |

The RTX takes 16 experts a call at most: two conversations' rows in one call fill it more often, and the lightest picks
beyond it take the expert's mean. How much closeness that costs is to be read from the served-pick counts.

K31_LS_LEAN_ROWS=8 (off by default; 12-11 06:40): the lean exchange, so far for calls of up to 6 rows, for 8. The receiver
launched ahead for 6 rows holds the norm's weight in shared memory too and has no room for 8; k_up_rows has. Then two
conversations of 4 rows, or four of 2, take everything that one conversation does. Predictions (12-11 06:45, before any
run): 8 rows 21.7 ms a step with two conversations, 22.0 with four; so

| | step | conversation-steps/s | tok/s |
|---|---|---|---|
| C2, 3 drafts each (8 rows) | 21.7 ms | 92 | 217 |
| C3, 1 draft each (6 rows) | 21.0 ms | 143 | 238 (1.67 tokens a step) |
| C4, 1 draft each (8 rows) | 22.0 ms | 182 | 303 |

## Prompts

| change | what | prediction |
|---|---|---|
| celane.py (on; d391bf4) | the copies ahead leave out the other station's records: half of those copied were never used | -0.10 to -0.15 s a 4,096-row chunk of 1.48 s |
| K31_BAND_BULK2=1 | the RTX's answer to a chunk in one call: 32 rows of an expert per read of it (8 before), the work list on the CPU while the rows cross, the result in bfloat16 | per layer 8,192 rows 10-12 ms -> 3; 4,096 rows 5-6 -> 1.8 (measured alone, with 24 rows per read: 8.6 -> 4.2, 5.2 -> 2.25): the GB300 no longer waits for it: -0.2 s a 4,096-row chunk, -0.5 s an 8,192-row one |
| K31_LS_WIRE_BIG=1 | chunks' partials cross as int8, one scale per row and 32 columns (Q1, 12-10: +0.0011 KLD with it at decode sizes; here prompts only) | -0.5 ms a layer at 4,096 rows, -1.0 at 8,192: 5% of a chunk |
| K31_PROMPT_STATIC=1 | chunks of 2,048 rows and more stage every record the layer may need, picked or not (they pick 78-97% of them): no host sync per layer, one plan kernel for about forty, so the host queues the layers ahead (12-11 07:10) | -60 to -120 ms a chunk: the plan's own 70-90 ms on one station's 8,192 rows, and the pauses in which the GPU waits for the host's next launch |
| K31_LS_PROMPT_ROWS=4096 | chunks of 4,096 rows only while other conversations wait for them; 8,192 otherwise | 8,192 alone: +25% over 4,096 |
| K31_PROMPT_SHARED_LATE=1 (runtime flag; 12-11 10:05, not run yet) | a chunk's shared experts once the layer's rounds are queued, beside the waits for the RTX (about 1 ms) and for the other station's sum (1.2), not beside the rounds | their kernels take 0.6 ms a layer at 8,192 rows (one station's trace): -0.3 to -0.5 ms a layer, 30-45 ms a chunk |
| K31_LS_X_BLOCKS=152 | the exchange's two kernels on up to 152 blocks a chunk of the message, not 8 (12-11 09:30). LC2V: 7.4 ms a layer at 8,192 rows, where the wire needs 1.1 (int8): each of 64 warps takes 3,584 groups of 32 values one after another, about 0.8 us each | 7.4 -> 1.5 ms a layer, an 8,192-row chunk 2.07 -> 1.5 s. The unit (duo/test_xbig.py, both stations, 09:57): 8,192 rows 8.02 -> 1.62 ms (send kernel 2.36 -> 0.16, receive 3.83 -> 0.23, wire 1.23), 4,096 rows 3.19 -> 0.84; a full-speed copy beside it changes nothing |

## Five to eight conversations (12-11 08:15)

The release serves eight at once (MAX_SEQS=8). What runs them today is the path of two to four: rows in calls of at most
eight, at most four calls (the RTX mailbox's slots), one MegaMoE call, one exchange. So up to 32 rows a step go through it:

| drafts each | rows at 5 / 6 / 7 / 8 conversations | calls (K31_DECODE_SPLIT_FULL=1: eight rows each) |
|---|---|---|
| 1 | 10 / 12 / 14 / 16 | 2 |
| 2 | 15 / 18 / 21 / 24 | 2 / 3 / 3 / 3 |
| 3 | 20 / 24 / 28 / 32 | 3 / 3 / 4 / 4 |
| 4 | 25 / 30 / 35 / 40 | 4 / 4 / 5 / 5: five calls do not fit: one MoE call and one exchange per call (slow) |

Estimates for eight: 1 draft 420 tok/s (16 rows, 31 ms a step), 2 drafts 410 (24 rows), 4 drafts 310.

What they still lack:

1. **The lean path** (what one conversation has, up to 8 rows): the up-projection as the receiver, launched ahead
   (upst.cu: 8 rows); the shared experts by halves and the merged kernel (hq.cu: 8 rows); MegaMoE without its prep kernel.
   Built next, for 16 rows first.
2. **A fifth RTX call.** The mailbox has four slots (band_mailbox.h NSLOT, JMAX in rtxband_fused.cu and k31front.cu, four lists
   in stager2.py): only four drafts with five and more conversations need it. Left: K31_DRAFTS_BY gives them at most two.
3. **KDA by heads past 24 rows** (K31_LS_KDA_ROWS; three drafts with seven or eight): both stations then compute all heads.
4. **Graphs.** CAPTURE_SIZES must reach every (conversations x (1 + drafts)) of the table; a count without a graph runs eagerly.
   K31_DSA_UPSTREAM builds its repeating top-k for every (conversations x q, q): 40 shapes at eight, about 3 s each at start-up.
5. **The RTX's 16 experts and the 16 staging slots are per call of eight rows**: at eight conversations as at one. Nothing to do.
6. **Memory:** RecoverSSM's records, 32 MiB a conversation; KV is one pool for all (372,000 tokens): eight of 46,000 on average.

## Results

| window | what | |
|---|---|---|
| LC2T, 12-11 07:38 | did not start | the batch's hint (K31_BAND_HINT_J) ran on a stream that no one joined: the graph could not be closed. Fixed |
| LC2U, 12-11 07:53 | one conversation 137.9 tok/s, 50.8 steps/s; two: both engines died | the joint stager (K31_STAGE_MANY) read its lists by non-coherent loads, before the front had written them. Fixed; test_front_stage_gpu.py |
| LC2V, 12-11 08:39, to 8 conversations | below; at eight the stations parted | a step of 14 rows (seven conversations, one draft each) had no graph of its own: vLLM padded it into the 15-row piecewise graph, where the attention's top-k is vLLM's, which does not repeat past 2,048 tokens. Fixed twice: every decode step takes the repeating top-k (dsa_fused._any_call), and the decode graphs are made from the draft table (pgraphs.decode_graphs) |

LC2V, conversation-steps/s by drafts (in brackets tok/s at the odds above):

| | 4 drafts | 3 | 2 | 1 |
|---|---|---|---|---|
| C1 | 53.6 | 55.0 | 56.9 | |
| C2 | 73.2 (186) | 99.5 (235) | 100.2 (210) | 106.6 (178) |
| C3 | 99.1 (252) | 103.4 (244) | 110.7 (232) | 145.5 (243) |
| C4 | 116.6 (296) | 133.0 (314) | 135.3 (284) | 178.3 (298) |

A step: up to 8 rows 18.7-20.6 ms, 9-16 rows 27-30, 20 rows 34: the jump is the second call. Against the predictions: C2 with three drafts
235 (217 predicted), C3 with one 243 (238), C4 with one 298 (303). Eight with one draft: about 30 steps/s, 400 tok/s, until the stations
parted.

Prompts in LC2V: 8,192-row chunks 2.11 s, with the static plan 2.07 (3,790 tok/s at 37,000 tokens); 4,096-row ones 1.12 and 1.05. An
8,192-row chunk's 2.07 s: dense parts 1.38 (0.69 of it the exchanges), the plan 0.09, the experts' rounds 0.43, the RTX's answer and the
means 0.17. A chunk of 192 rows took 129 s: DeepGEMM compiles a MegaMoE kernel for every layer's expert count and class of chunk sizes when
it first meets it (3 s each, 41 of them); the release's warm-up requests meet them all before it serves (duo/front.py).

LC2W (12-11 10:13; LC2V's tree with the repeating top-k for every decode step; tok/s at the odds above): 0 mismatches.

| | 3 drafts | 2 | 1 |
|---|---|---|---|
| C5 | | 157 conversation-steps/s (330) | 171 (285) |
| C6 | | 167 (350) | 194 (325) |
| C8 | 156 (367) | 202 (424) | 238 (397) |

A step: 10 rows 29 ms, 12 rows 31, 15 rows 32, 16 rows 34, 18 rows 36, 24 rows 40, 32 rows 51. So five and more conversations get two drafts each:
K31_DRAFTS_BY=4,3,4,3,2,2,2,2.

Prompts in LC2W, 8 against 152 blocks a chunk of the exchange (static plan, the same engines):

| | 8 blocks | 152 |
|---|---|---|
| an 8,192-row chunk | 2,045-2,071 ms | 1,537-1,583 ms |
| of it the exchanges, a layer | 7.4 ms | 1.5 ms |
| a 4,096-row chunk | 1,050 (LC2V) | 846-866 |
| prompts of 25,000-35,000 tokens, to the first token | 3,300 tok/s | 4,500 tok/s (4,096-row chunks 4,270) |

The prediction was 1.5 s and 1.5 ms. Every prompt also ends in a chunk of less than 64 rows (vLLM cuts prompts at multiples of 64, where the
linear attention's state can be kept), which takes 0.6-0.9 s; and chunk sizes met for the first time compile kernels for 1.5-2.5 s.

LC2X (predictions, 12-11 11:20, before the run). The tree: LC2W's, plus window L16's switches (made for one conversation: most of them stop
at 8 or 10 rows), Data Direct and the second cable, and three switches: K31_DRAFT_FEW=1 (the drafter drafts only what the
next step checks), K31_VERIFY1=3 (the sampler for up to 8 conversations and 40 rows, by halves of the vocabulary) and, if its unit passes
(58c), K31_I8_MANY=1 (int8 calls of 9 - 40 rows on a grid of one wave, 18 - 34% faster alone). Conversation-steps/s:

| | drafts (rows) | before | predicted | from |
|---|---|---|---|---|
| C1 | 4 (5) | L16's | L16's +-2% | VERIFY1=3 -20 us |
| C2 | 3 (8) | 99.5 (LC2V) | 102 - 106 | L16's switches up to 8 rows; the drafter 6 rows instead of 8 |
| C4 | 3 (16) | 133.0 (LC2V) | 137 - 143 | I8_MANY at 16 rows; DRAFT_FEW -0.3 ms |
| C8 | 2 (24) | 202 (LC2W) | 208 - 218 | DRAFT_FEW -0.65 ms, VERIFY1=3 -0.17, I8_MANY -0.5 to -1.5 |

Prompts (8,192-row chunks, arms N0 - N4): the P8 trace's KDA layer of 16.2 ms -> about 11.5 with cuBLAS for the shared experts' and the
step down's int8 GEMMs (N1), the shared experts after the rounds (N2) and the mask on many blocks (always): an 8,192-row chunk 1.55 s ->
1.1 - 1.25 s, 5,500 - 6,500 tok/s to the first token at 25,000 - 35,000 tokens. N3 (the expand's blocks): within 2% of N2.

LC2X's results (12-11 11:52; K31_I8_MANY=1 was on: its unit passed). 0 mismatches; no decode step took vLLM's top-k.

| | drafts (rows) | conversation-steps/s | tok/s as measured | a step | predicted |
|---|---|---|---|---|---|
| C1 | 4 (5) | 55.8 | 198.0 | 17.9 ms | L16's (17.8 ms) +-2%: hit |
| C2 | 3 (8) | 99.9 | 302.3 | 20.0 ms | 102 - 106: missed, no gain at 8 rows |
| C3 | 4 (15) | 119.0 | 425.9 | 25.2 ms (LC2V 30.3) | |
| C4 | 3 (16) | 142.4 | 362.0 | 28.1 ms (30.1) | 137 - 143: hit |
| C5 | 2 (15) | 177.1 | 409.4 | 28.2 ms (31.8) | |
| C6 | 2 (18) | 184.0 | 437.5 | 32.6 ms (36.0) | |
| C8 | 2 (24) | 221.7 | 515.8 | 36.1 ms (39.6) | 208 - 218: above |

C2 gained nothing from L16's switches, probably because its 8 rows of two conversations take the joint path, where most of
L16's pieces do not apply (not traced yet). From 15 rows on a step is 3.4 - 5.1 ms shorter. The drafter's graphs for two drafts were made only for 2, 4, 6 and 8
conversations (vLLM rounds the capture sizes up to multiples of the drafts), so five and seven conversations drafted all
four positions: CAPTURE_SIZES has 10 and 14 since.

Prompts, an 8,192-row chunk on both stations (both had the same flags in every arm):

| arm | a chunk | to the first token, 25,000 - 35,000 tokens | free GPU memory after a chunk (B / A) |
|---|---|---|---|
| N0: int8 GEMMs in Triton | 1,459 - 1,491 ms | 4,714 - 5,297 tok/s | 6.1 - 6.5 / 6.7 - 7.0 GiB |
| N1: by cuBLAS (bigm-duo.json) | 1,357 - 1,380 ms | 5,467 - 5,640 tok/s | 5.3 - 5.8 / 6.2 - 6.3 GiB |
| N2: N1, the shared experts after the rounds | 1,425 - 1,558 ms | 4,734 - 5,041 tok/s | 0.1 - 1.8 / 0.5 - 2.9 GiB |
| N3: N2, the expand on 1,216 blocks | 1,472 - 1,525 ms | 4,714 - 5,209 tok/s | |

The prediction (1.1 - 1.25 s a chunk, 5,500 - 6,500 tok/s) was too hopeful: N1 takes 100 ms off the dense part's 170 (its GEMMs no
longer hold the SMs), but the plan and the rounds that now overlap them get 45 and 30 ms slower. N2 is slower and holds 4.5 GiB more
memory: left out. duo.env takes N1. (N4's 4,096-row flag still gave 8,192-row chunks with nothing else running: no reading.)

LC3b's results (12-11 13:54 - 14:05; engine/profiles/duo.env as it ships: the draft cap, no joint step of 33-40 rows, 22 GiB of KV
cache). Everything through the front, both stations in the lockstep, 0 mismatches until the soak:

| | conversation-steps/s | tok/s as measured |
|---|---|---|
| C1 | 57.5 | 230.7 |
| C2 | 98.6 | 239.6 |
| C3 | 119.0 | 337.0 |
| C4 | 150.0 | 398.0 |
| C8 | 223.4 | 511.9 |

Answers of 3,000 tokens: one alone 165.9 tok/s, two at once 233.2. A 25,037-token prompt alone: 4,935 tok/s to its first token.
R21 (a prompt beside three running answers, 16 decode steps between its chunks): the prompt at 63-64% of its speed alone
(3,132 - 3,140 tok/s), the answers at 32-33% of theirs (103 - 107 tok/s): the prompt below the prediction of 75-85%, the
answers above 15-25%. R22: a short request beside three answers had its first token after 0.16 s (alone 0.12): hit.

The soak then parted the stations on a prompt step whose 2 rows vLLM files as decode rows (a prompt's last tokens beside
another prompt's chunk; docs/sharding-attempts.md, 62), and engine A died going on alone; both are fixed, and LC3e repeats
the rehearsal.
