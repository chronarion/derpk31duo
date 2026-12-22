# Settings

Three files hold every setting. Most people change only the first two.

- [`pair.env`](#pairenv-the-two-stations): where the other station is. On the station you run `duo.sh` on.
- [`config.env`](#configenv-one-stations-files): where the model files are. On each station.
- [`engine/profiles/duo.env`](#engineprofilesduoenv-how-the-engines-run): how the engines run. `./duo.sh sync` copies it
  to both.

Quality mode (since 1.9) runs a fourth, [`engine/profiles/duo-quality.env`](#engineprofilesduo-qualityenv-quality-mode),
which reads `duo.env` and adds its own settings: `PROFILE=duo-quality ./duo.sh up`.

A variable set in the environment of `./duo.sh` wins over the files. Engine settings (`K31_...`) set that way go to
both engines, which must run with the same ones:

```bash
SERVE_PORT=9000 K31_LS_DECODE_BETWEEN=32 ./duo.sh up
```

## `pair.env`: the two stations

Copy `pair.example.env` to `pair.env` and edit it.

| variable | default | meaning |
|---|---|---|
| `OTHER` | | the other station, as `ssh` reaches it (a name, or `user@address`; with a key, no password) |
| `OTHER_DIR` | `derpk31duo` | the folder there that `./duo.sh sync` copies the code to |
| `LINK_HERE`, `LINK_OTHER` | | the direct cable's address on this station and on the other |
| `LINK2_HERE`, `LINK2_OTHER` | | a second cable's addresses, if there is one ([what it gives](operations.md#a-second-cable)) |
| `SERVE_HOST`, `SERVE_PORT` | `127.0.0.1`, `8113` | where the service listens. `0.0.0.0`: on every network of this station |
| `ALONE` | `both` | which stations may go on alone when the other fails: `both`, `here` or `other`. A station can if its record store holds every expert |
| `ROLE` | `A` | which half of the experts is this station's, `A` or `B` |
| `ENGINE_PORT` | `18114` | the engines' port on the direct link; the three ports above it are used too |

The RDMA device, its port and RoCE v2 GID index and the network interface of each cable are found at every start from
these addresses (`duo/rdmaaddr.py ADDRESS` prints them; `./duo.sh check` and each engine's log say what was found), and
the GPUs by name (GB300, RTX PRO 6000). Only if that fails, set them on the station where it fails, in the environment
of its engine's start: `K31_DUO_DEV` and `K31_DUO_GID` (the first cable), `K31_LS_DEV2` and `K31_LS_GID2` (the second),
and `GB` / `RTX` (the GPUs' UUIDs) in `config.env`.

`ALONE` must leave out a station whose record store holds only part of the experts (a store copied for one half only:
its other records are holes). `./duo.sh check` says when it does not, and which value fits.

## `config.env`: one station's files

Copy `config.example.env` to `config.env` on each station and set the paths. They may differ between the stations.
Settings for one station only can also go into a `config.local.env` beside it, read after `config.env`.

| variable | meaning |
|---|---|
| `MODEL` | the stripped checkpoint: the model without its experts (107 GB) |
| `HI2_DIR` | the record store: every expert, in two parts (1.3 TB) |
| `K31_EXACT_SRC` | `store`: read the exact experts from the record store too (the official checkpoint is not needed). `native`: from the official checkpoint, `NATIVE` |
| `DRAFT` | the draft model |
| `MEANS_DIR` | the average-output tables |
| `K31_INPROJ_DIR` | the folder of the KDA input projections made ahead of time (since 1.7; 13 GB, in the model data's download). Unset: `inproj/` beside the stripped model's folder, when it is there; otherwise 1.6's rounding at start-up, with one line on how to get the folder (a missing folder never stops a start). `0` or empty: 1.6's rounding. A folder named here without its `manifest.json`, or one that fails the engine's checks, stops the start. Both stations must load the same folder or neither: `./duo.sh check` compares them, and `./duo.sh up` runs both on 1.6's rounding when only one has it. Measured on 2026-12-15 against 1.6's rounding (both stations): KLD while writing answers 0.0261 against 0.0293, over the six long texts 0.0252 against 0.0273, answers as fast (steps a second within 0.24%, inside the 0.34-0.75% of two starts) |
| `STATE` | caches and logs |
| `GB`, `RTX` | the two GPUs' UUIDs; only if they are not found by name |

`PORT` and `KV_HOST_GB` from derpk31pro's `config.env` are ignored here.

Since 2.0 the start itself takes a few settings, in `config.env` or the environment of `./duo.sh up`:

| variable | default | meaning |
|---|---|---|
| `HEALTH_S` | 2 | how often, in seconds, a start asks whether its engine is ready (1 to 99; `10`: as before 2.0) |
| `TIMELINE` | 1 | at ready, one line in the start's log with how long each part of the start took (loading, the banks, waiting for the other station, the keys' and values' room, warm-ups, the attention's indexer and chain, graphs); `0`: none |
| `JIT_CACHE`, `JIT_CACHE_DIR` | 0, a folder for each image under `STATE/jitcache` | `JIT_CACHE=1` (a trial, not measured yet): the caches of kernels compiled at start that live in the container's `/tmp` (CuTe DSL's files and FlashAttention 4's kernels) are kept in that folder, so the next start loads them; the kernels compiled explicitly at start, the attention indexer's and chain's, are not among them. The folder must be an absolute path |
| `K31_API_CPUS` | unset | a core list, such as 56-69: vLLM's API server, with every thread, pinned to it once the engine is ready (engine/apipin.py, run inside the container); not measured for serving, so off by default |

## `engine/profiles/duo.env`: how the engines run

It starts from derpk31pro's `fast` profile and adds what follows.

<details>
<summary>Working as one</summary>

| variable | value | meaning |
|---|---|---|
| `K31_LS_TIMEOUT_MS` | 1000 | how long a step of answers waits for the other station, in milliseconds, before this one goes on alone |
| `K31_LS_EAGER_TIMEOUT_MS` | 20000 | the same for a piece of a prompt |
| `K31_DUO_WARM_MS` | 600000 | the same until the first requests are through (they compile GPU code): ten minutes |
| `K31_LS_DECODE_BETWEEN` | 16 | steps of answers between two pieces of a prompt, while anything is being answered. More: answers go on faster beside a prompt, and the prompt takes longer |
| `K31_LS_SPLIT` | 0.5 | the first station's share of the experts (needs matching expert lists: `tools/own_rank.py`) |
| `K31_LS_CORE`, `K31_LS_VSPLIT_CORE` | 52, 53 | the CPU cores that do nothing but send messages. They must be in `CPUS` |
| `CPUS` | 0-47,52,53 | the engine's CPU cores |
| `K31_DUO_MODES`, `K31_LS_ADMIT`, `K31_LS_JOINT` | 1 | needed for several conversations, and for going on alone: the first two part the stations after a fault before a broken step's words are taken. Since 1.9.1 quality mode refuses to start without them, and the default mode warns |
| `K31_DSA_UPSTREAM` | 1 | choose which tokens attention looks at in a way that repeats exactly |
| `K31_RES_PLAN`, `K31_SCORE_INT`, `K31_RES_DET`, `K31_RES_PLAN_FLIGHT` | 1, 1, 3,3, 42 | which experts move into GPU memory, and at which step, worked out alike on both stations: every third step, at most 42 at a time |
| `K31_LS_WIRE`, `K31_LS_NCH`, `K31_LS_TBIG` | 0, 4, 8192 | the messages: full precision, in four pieces, prompts of up to 8,192 tokens at a time |
| `K31_LS_DD` | 1 where it can | the network card reaches GPU memory without the CPU ([the direct path](operations.md#the-direct-path)); 0: never |
| `KV_HOST_GB` | 0 | no old conversations in CPU memory: a KV store there is not available with two stations yet (its timing differs per station). Another value in the environment stops the start with a plain message; `config.env`'s is ignored |

</details>

<details>
<summary>Speed</summary>

Each was kept because it made a step of one conversation faster without moving the answers away from the official model.

| variables | what they do |
|---|---|
| `K31_LS_LEAN`, `K31_LS_UPST` | the GPU program that finishes a layer's sum also sends it, and the one that needs the other half receives it |
| `K31_KDA_CORE` | the linear attention's core in one GPU program instead of four |
| `K31_MM_K2` | the expert program without waits it does not need here |
| `K31_COMMIT_SIDE`, `K31_RES_STREAM`, `K31_WB_LATE` | a step's bookkeeping runs beside the next step |
| `K31_MERGE_BLOCKS`, `K31_EXTRACT_BLOCKS` | moving experts disturbs the answers less |
| `K31_LS_SHARED_HALF`, `K31_SHARED_I8`, `K31_SHARED_FIRST`, `K31_SHARED_I8_GU`, `K31_SHARED_I8_WAIT`, `K31_SHARED_I8_RING` | each station computes half of the part of a layer that every token shares, in 8-bit, as early as it can |
| `K31_LS_KDA_HEADS` | each station computes half of the linear attention's heads |
| `K31_LS_VSPLIT`, `K31_LS_VSPLIT_MODE` | each station scores half of the vocabulary |
| `K31_MEGAMOE_NOPREP`, `K31_NOPREP_FRONT`, `K31_ROUTER_SPLITK`, `K31_ATTNRES7` | choosing a token's experts and planning the layer's work in one GPU program |
| `K31_BAND_QSEND`, `K31_BAND_HINT`, `K31_FRONT_HINT`, `K31_BAND_SEND_AUX`, `K31_BAND_FIN_ROWS` | the RTX PRO 6000 starts earlier, and its results are added row by row |
| `K31_LS_UP_AHEAD`, `K31_LS_UP_WARM`, `K31_FIN_PARTS`, `K31_FIN_WORD` | the program that waits for the other station's half is started early, with what it needs in place, and takes the half in pieces as they arrive |
| `K31_HQ`, `K31_HQ_LATE`, `K31_HQ_DOWN`, `K31_HQ_EARLY`, `K31_HQ_CHAIN`, `K31_CARVEOUT`, `K31_STAGER_STAGES` | the router, the step down to the experts' size and the part every token shares read a layer's input in one GPU program, launched before the input is there; the shared part's last product right after it, while the memory is idle |
| `K31_DSA_CHAIN`, `K31_DSA_CHAIN_HEADS`, `K31_DSA_CHAIN_ROWS`, `K31_DSA_SCORE_SMS`, `K31_DSA_VALUE_FORM`, `K31_DSA_VALUE_TRIG` | each station computes half of the sparse attention's heads, in steps of up to 24 rows |
| `K31_COMMIT_CUDA`, `K31_COMMIT_CUDA_BLOCKS` | the linear attention's states are brought up to date by one GPU program, beside the draft model |
| `K31_HEAD_W8`, `K31_LS_VSPLIT_DRAFT`, `K31_MARKOV_I8` | the output layers in 8-bit; each station scores half of the draft model's vocabulary too |
| `K31_DRAFT_CTX_EARLY`, `K31_DRAFT_CAND`, `K31_DRAFT_ACT`, `K31_VERIFY1`, `K31_SCORE_SIDE`, `K31_MERGE_FAST`, `K31_LEAN_ENDS`, `K31_PREP_SIDE` | what happens between two steps (checking the guesses, guessing again, preparing the next step), shortened or moved beside other work |
| `K31_ROUTER_V2`, `K31_AR_MX8`, `K31_SIDE_PRIO`, `K31_H2D_KERNEL`, `K31_LAND_MAX`, `K31_BANK_OWN` | a faster router; small programs get the GPU ahead of large ones; a station's CPU memory holds its own experts only |

</details>

<details>
<summary>Answer steps, since 1.9</summary>

The rows down to `K31_HQ_EARLY_DSA` change how fast a step runs, not what it computes: each gives the same bits as without
it. Each setting can be turned off from the environment of `./duo.sh up`, alike on both stations. Quality mode takes
them too since 1.9.1, all but the first row.

| variable | value | meaning |
|---|---|---|
| `K31_LS_WORD`, `K31_LS_RECV_NOFENCE` | 2, 1 (since 1.9; 0, 0 in quality mode) | a message between the stations is announced by one 64-bit write after a release within the GPU (`2`: an asynchronous release write), instead of a descriptor and a fence across the whole system, and the programs that receive the other station's rows leave out that fence after reading the marker; the channels of the vocabulary split and of the prompt rows keep descriptors. Quality mode keeps the earlier form: its own messages were checked only with it, and the engine refuses `K31_LATE` with `K31_LS_WORD`. `K31_LS_WORD=0`: as 1.8 (the second follows it) |
| `K31_MM_K2D` | 1 (since 1.9) | the experts' program in its trimmed build for answer steps; `0`: as 1.8 |
| `K31_MM_LEAN` | 1 (since 2.1) | an answer step's call of the experts' program starts without the round trips to GPU memory it does not need: 2.75 microseconds a call sooner on the GB300 alone, whatever the call's size. Built on `K31_MM_K2D=1` (off with it); `0`: as 2.0 |
| `K31_MM_GATE_LATE` | 1 (since 2.1) | in a call of few experts that program's processors take their second piece of work without waiting for the one that the RTX's request still holds: 4.8 microseconds sooner on the GB300 alone where the request holds it 15 microseconds past the program's start. Built on `K31_MM_K2D=1` (off with it); `0`: as 2.0 |
| `K31_DRAFT_CTX_FORK` | `end` (since 1.9) | the small model that guesses words ahead starts reading the step's rows as the step's sampling starts, beside the large model's output layer; `head`: as 1.8 |
| `K31_BAND_HINT_DOOR` | 1 (since 1.9) | the RTX's hints travel in the message that wakes it; `0`: as 1.8 |
| `K31_COMMIT_SPLIT` | 4 (since 1.9; 0 in quality mode since 2.0) | after a step, the linear attention's states from its fifth layer on are brought up to date beside the next step, which waits for them before that layer; `0`: as 1.8. Quality mode keeps the update at the step's end since 2.0: measured on 2026-12-19 against 1.9.1's quality mode, 1.4% more answer steps a second on the release panel's own one-conversation text, 0.31-0.35 ms less between two steps |
| `K31_HQ_PIECES` | 1 (since 1.9) | the program that reads a layer's input for the router (`K31_HQ`) takes it in two parts, starting on the first while the second arrives; `0`: as 1.8 |
| `K31_HQ_RING8` | 2 (since 1.9.1) | at steps of 8 rows (two conversations, or one with 7 guesses) that program keeps two of its weight reads under way instead of three. With three, each of its blocks takes so much of a multiprocessor's shared memory that the block of the program that plans the layer's work no longer fits beside it: one block waits for a multiprocessor, and the program runs in two rounds. Measured on 2026-12-18 against 1.9, in alternating starts (two of each): two conversations' answer steps 3.0% more a second, agent sessions 1.7%, one conversation's chat +0.04%, four conversations -0.29%. `0`: three, as 1.9 |
| `K31_HQ_EARLY_DSA` | 1 (since 2.1) | in the 24 full-attention layers, the program that picks each token's experts starts while the layer's output projection runs, as it does in the other layers, instead of with the layer's input; its answer comes 8-10 microseconds sooner there. `0`: as up to 2.0 |
| `K31_DRAFTS_HIST`, `K31_DRAFTS_HIST_MIN` | 2, 4 (since 1.9, with copy drafts: off with `K31_COPY=0` or `CONTEXT=1M`; in quality mode since 1.9.1) | with one conversation in chat or reasoning, 7 guesses a step while the last two steps kept every guess, else 4; `K31_DRAFTS_HIST=0`: 4 a step, as 1.8 |
| `K31_BAND_IDLE_S` | 30 (since 1.9) | seconds without an answer step before the RTX's service kernel rests; the next step starts it again; `0`: never |

The first four rows measured together on 2026-12-17: 2.7% more answer steps a second with one conversation, agent
sessions' answers 2.0% faster; the next two on top of them (2026-12-18): 0.3% and 0.6%.

</details>

<details>
<summary>Several conversations, and prompts</summary>

| variable | value | meaning |
|---|---|---|
| `MAX_SEQS` | 8 | conversations at once |
| `K31_DRAFTS_BY` | 7,3,4,3,2,2,2,2 (since 1.8; 4,3,4,3,2,2,2,2 with `K31_COPY=0` or `CONTEXT=1M`) | guesses checked in a step for each conversation, with one, two, three, ... conversations being answered (with one, `K31_DRAFTS_PLAIN` caps chat and reasoning at 4) |
| `DRAFTS` | 7 (since 1.8; 4 with `K31_COPY=0` or `CONTEXT=1M`) | the guessing model's positions: 7, the count it was trained for, which copy drafts need. Given other than 7 (or empty: no guessing model), the profile leaves copy drafts off, and refuses it with `K31_COPY=1` |
| `K31_COPY` | 1 (since 1.8; off with `CONTEXT=1M`) | copy drafts ([the README](../README.md)): with one conversation being answered, a conversation whose prompt holds a tool result gets 7 guesses a step once its answer's reasoning is done (`K31_DRAFTS_SEG`), and where the answer's last 8 or more tokens repeat earlier text of the conversation, the guesses are that text's continuation (each with all its probability on one token, so the answers are drawn from the model's probabilities). Measured side by side with 1.7.1 on 2026-12-16 at one conversation: answers 2.05% and 2.58% faster in agent sessions written by Kimi models (pi, Hermes Agent), 14.50% and 12.45% in real users' coding sessions, chat 0.55% slower (0.09% against the same start without copies, within its spread); the forced texts' KLD at 7 guesses against 4: -0.00003 (two runs of each). `0`: off, 1.7.1's guesses (`DRAFTS=4`, the table 4,3,4,3,2,2,2,2). With `CONTEXT=1M` off by default (not measured there; a line at the start says so), `1` takes it. Refused with three stations (`trio.env`, the lockstep's guards): measured with two |
| `K31_COPY_MANY` | 0 | `1`: copies also in steps of two or more conversations, at the table's counts there (3 or 4 guesses each). Not measured: without it such steps keep the guessing model's guesses |
| `K31_DRAFTS_PLAIN`, `K31_DRAFTS_SEG` | 4, 1 (since 1.8, with `K31_COPY`) | with one conversation: a prompt without a tool result guesses at most 4 a step, and so does an agent's answer while it reasons (inside the model's thinking block). Runtime flags too (`K31_DRAFTS_PLAIN=0` lifts the cap, for measurements) |
| `K31_KDA_ROWS` | 1 (since 1.8) | the linear attention's core and state update run the form for the step's rows (up to 5, or 8), not the most a step may have: with `DRAFTS=7` a step of 4 guesses runs as fast as in 1.7.1. With `DRAFTS=4` it changes nothing. `0`: the form for 8 rows in every step |
| `K31_DRAFT_FEW` | 1 | the guessing model makes only as many guesses as the next step checks |
| `K31_LS_DRAFT_CAP` | 1 | a step checks, for each conversation, at most the guesses `K31_DRAFTS_BY` gives for that step's number of conversations (without it, when conversations join, a step checks guesses made for fewer) |
| `K31_DECODE_SPLIT_MAX`, `CAPTURE_SIZES` | 32; 4 to 32 | steps of up to 32 rows run as answer steps, from CUDA graphs; a step of 33 to 40 rows, and a prompt of 33 to 40 tokens, is read as longer prompts are (about 0.7 s to its first token) |
| `K31_VERIFY1` | 3 | the guesses of up to eight conversations checked in one GPU program, each station over half of the vocabulary |
| `K31_DRAFT_W8_ONLY`, `K31_EMBED_HOST` | 1 | the draft model's layers only in 8-bit, the table of word vectors in CPU memory: 6.2 GiB of GPU memory, for the conversations' keys and values |
| `KV_BYTES` | 17,510 MiB | GPU memory for the conversations' keys and values, since 1.4: 58 blocks of 16,384 tokens beside the images' 2 GiB (`VISION_GB`), enough for eight conversations' states and 163,840 tokens beside them, or 2.6 conversations of 262,144 tokens at once (691,106 tokens as vLLM reports it). 1.3: 22 GiB (524,288 tokens as vLLM reports it; 469,099 with images on), which `CONTEXT=1M` still takes |
| `K31_LS_LEAN_ROWS`, `K31_JOINT_FRONT`, `K31_DECODE_JOINT_DENSE`, `K31_STAGE_MANY`, `K31_DECODE_SPLIT_FULL`, `K31_LS_JOINT_LEAN` | | several conversations go through a layer in one GPU program instead of one each |
| `K31_BAND_PIPE`, `K31_BAND_AHEAD`, `K31_BAND_QSEND_J`, `K31_BAND_HINT_J` | | the RTX PRO 6000 works on the next request while it finishes one, and reads likely experts ahead |
| `K31_BAND_BULK2`, `K31_PROMPT_STATIC`, `K31_LS_WIRE_BIG`, `K31_LS_X_BLOCKS` | | prompts: the RTX PRO 6000's part of a piece in one call, the piece planned without waiting for the GPU, the stations' halves crossing in 8-bit |
| `K31_LS_PROMPT_ROWS` | 4096 | tokens in a piece of a prompt while other conversations wait (`K31_PROMPT_PIECE` otherwise) |
| `K31_INDEXER_LOGITS_MB` | 2048 (since 1.5) | working memory for the scores that pick which earlier tokens the sparse attention looks at, for a piece of a long prompt (vLLM's `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`). With vLLM's 512 the scoring of a long prompt left most of the GB300 idle (88 of its 152 multiprocessors at 512K tokens, 119 at 1M); 2,048 keeps them all busy up to 883K tokens. Measured on 2026-12-13: a million-token prompt's first token 19% sooner (221 s against 273), 512K 4% sooner, 128K within 1%, the same results bit for bit; 0.35 GiB more GPU memory at a 128K prompt's peak, 0.8-0.9 GiB at a million tokens. `512`: vLLM's, as before 1.5 |
| `K31_PROMPT_PIECE` | 8192 | tokens in a piece of a prompt that no conversation waits for: 8,192, or 16,384 (one block of the cache; offered since 1.5). With 16,384 the experts a layer brings in for a piece serve twice the tokens. Measured on 2026-12-13 against 8,192, both deciding from the piece just read and before 1.5's larger budget for a prompt's experts: first tokens 9.6-9.7% sooner, but long prompts farther from the official model (KLD 0.0391 against 0.0345 over the six long texts; the rows read as part of a prompt 0.0526 against 0.0431) and 2.9-3.2 GiB free at a piece's peak. It needs `K31_RES_PROMPT_NOW=1` and is refused with `CONTEXT=1M` and with more promotions (`K31_PROMOTE_FLIGHT` above 96); `K31_PROMPT_JOIN` is off with it |
| `K31_PROMPT_JOIN` | 4096 (since 1.5; 0 with `CONTEXT=1M` or 16,384-token pieces) | N tokens (1 to 8,191, with 8,192-token pieces). A prompt's pieces never cross a block of the cache (16,384 tokens); when the rest of a block after a full piece is N tokens or fewer, it is read with that piece instead of in a piece of its own, which took nearly as long as a full one (1.1-1.3 s for 1,000-3,000 tokens, about 1.3 s for 8,192). Measured on 2026-12-13: such prompts' first token 0.67-1.01 s sooner; a joined piece's peak takes 1.8-2.5 GiB more GPU memory (8.6-9.0 GiB stayed free). A piece that other conversations wait for keeps `K31_LS_PROMPT_ROWS`. Refused with `CONTEXT=1M`, where a million-token prompt's peak leaves under 3 GiB. `0`: off, as before 1.5 |
| `K31_PROMPT_FOLD` | 1 (since 1.9; 0 with `CONTEXT=1M` or 16,384-token pieces) | a prompt's last 1 to 64 tokens are read with its last piece, and the state that the next turn of the conversation starts from (at the prompt's last multiple of 64 tokens) is saved from inside that piece into a cache block of its own, instead of a forward of their own (0.6-1.1 s for 33-64 tokens; for up to 32 a short step whose experts are mostly averages). Measured on 2026-12-16 against 1.7.1, one start each: an agent's next turns 0.37 s sooner on average (p50 0.32 s, with a rest of 33-64 tokens 0.60 s), 128-token follow-ups 0.38 s sooner, prompts of 23K-35K tokens 16% sooner to their first token, answers as fast, the closeness within noise, 0 mismatches. Its cost: about 1 GiB less GPU memory free at a piece's peak (the least 4.7-4.9 GiB stayed free, against 5.8). With `CONTEXT=1M` or 16,384-token pieces it is off (not measured there; a line at the start says so), and a `1` given there is used. Not with `K31_PROMPT_TAIL=split`. Refused with more than two stations (measured with two). `0`: as up to 1.8 |
| `K31_KDA_TAIL_ONCE` | 1 (since 1.7.1) | the state of the linear attention at a prompt's last multiple of 64 tokens (where the next turn's cache hit lands) is put in the prefix cache once, by the step that ends there. Up to 1.7 a prompt one token longer than a multiple of 64 had every step of its answer put its running state there again and copy it: two copies a step, which pushed other conversations' prefixes out of the cache within tens of steps, and then the prompt's own saved state, so that the conversation's next turn started from a later state (two stations found their inputs unlike and left the lockstep for a while; a station serving alone read on from that state). Both stations must run the same value (`./duo.sh up` gives both engines the same settings). `0`: as up to 1.7 |
| `K31_PROMPT_ROWS_SPLIT` | `1` with two cables (since 1.7; `dsa` with `CONTEXT=1M`), else `0` | each station computes the attention of half of a prompt piece's rows, and the finished rows cross the second cable to the other: `1` in the 24 sparse layers and the linear-attention (KDA) layers, `dsa` (1.5's and 1.6's default) in the sparse layers only. Both compute every row's keys, so the cache, and every answer, is the same as with it off; in the KDA layers the second station starts its recurrence from the first one's state a little before the cut. Measured on 2026-12-15 against `dsa`, on two cables: a 32K prompt's pieces 14.3% shorter and a 128K prompt's 14.8%, first tokens 10.7% and 14.0% sooner, the long texts' KLD alike (0.0376 against 0.0372), 0 mismatches, and 0.7 GiB more GPU memory free at a piece's peak. With `CONTEXT=1M` the default is `dsa` (the KDA layers not measured there; a line at the start says so) and a `1` given there is used. `kda` (the KDA layers alone) is refused (not measured). Only for pieces of 2,048 tokens or more of one prompt, while the stations work together. Measured on 2026-12-13 against `0`, on two cables: first tokens 1 to 6% sooner at 23,500-109,000 tokens, 12% at 512K and 24% at a million, 0 mismatches; 0.15-0.33 GiB less GPU memory free at a piece's peak, and about 0.3 GiB for the rows' landing place. `1` and `dsa` are refused on one cable (not measured there: the rows would cross at half the speed). Both stations must have the same value: their handshake refuses otherwise |
| `K31_PROMPT_ROWS_KDA_ALIGN`, `K31_PROMPT_ROWS_KDA_LEAD`, `K31_PROMPT_ROWS_KDA_SIZES` | 128, 256, every multiple of 64 rows from 2,048 to 16,384 but 5,568-5,760 (since 1.7) | with the KDA layers' split: the cut on 128 rows nearest half the piece, the second station's recurrence starting 256 rows before it, and the piece sizes whose KDA layers split (a sweep of sizes, cuts and leads found the split rows equal to the whole call's at every listed size, with 16- and 32-bit states); other pieces keep the KDA layers whole. Both stations must have the same values: their handshake refuses otherwise |
| `SHELF_GB` | `auto` (since 1.6; off with `CONTEXT=1M` or 16,384-token pieces) | the lo2 shelf: each station keeps the second halves of its own 2-bit experts in the layers where a 2-bit expert costs the most (72-83, then 84-92 and 48-59) in CPU memory, and prompt pieces read the best-scored of them exact. `auto` takes up to 52 GiB once the engine is up, keeping 20 GiB of the host's memory free; the engine's memory limit grows by it, and the copy lane keeps a third buffer. A host with less memory gets whole layers in that order (from 72 on), and the engine says so in one line; with under 1 GiB of room the shelf stays off. N: exactly N GiB; `0`: off. Measured on 2026-12-14 against 1.5's settings, both stations at 52 GiB: long prompts closer to the official model (KLD 0.0314 against 0.0358 over the six long texts, 0.0371 against 0.0454 on the rows read as part of a prompt, 0.0268 against 0.0281 on the answers), prompt pieces 0.8% slower, answers as fast, and about 3 GiB less GPU memory free at a piece's peak (6.7-6.9 GiB stayed free, against 9.9-10.0). Inside 1.6 (2026-12-15, beside the price order and policy-duo-open36.json, one start each) it adds little: the long texts 0.0272 against 0.0276 with its copies off (`K31_PROMPT_SHELF_GB=0`), within run-to-run noise, the rows read as part of a prompt alike (0.0324 against 0.0323); without its copies the 32K prompts' pieces took 3.6% longer and their first tokens came 1.4% later (no difference at 128K). Its GPU memory: a scratch for the lo2 records a piece carries, 258 records (2,286 MiB), made at the first piece that carries any and kept from then on, at rest too (at a piece's peak 5.1-5.3 GiB stayed free, against 6.9-7.5 without its copies); `SHELF_GB=0` gives it back. It stays on by default, as measured. With `CONTEXT=1M` or 16,384-token pieces it is off (not measured there; a line at the start says so), and a `SHELF_GB` given there is refused. Each station sizes its own shelf |
| `K31_PROMPT_SHELF_GB`, `K31_PROMPT_SHELF_AT` | 0.8, first | with the shelf: the lo2 records a piece carries in each layer, in GB (0.8: 86 records; 1.74: every shelf expert a layer stages; 0: none), and where they stand in the layer's staging order. Both runtime flags |
| `K31_SHELF_PROMOTE` | 1 | with the shelf: an expert moving into GPU memory takes its second half from the shelf instead of the drive |
| `K31_SHELF_LAYERS`, `K31_SHELF_AUTO_GB`, `K31_SHELF_RESERVE_GB` | 72-83,84-92,48-59,60-71; 52; 20 | with the shelf: the layers in the order they are filled, the most `auto` takes (the first three blocks hold 51.6 GiB; all four would take 73, not measured), the host memory it leaves free |
| `K31_PROMPT_NOBAND`, `K31_PROMPT_BAND_KEEP` | 1, 0.7 | a piece of 8,192 tokens leaves 70% of the RTX PRO 6000's experts where they are and brings the rest in for the piece (since 1.1: a piece about 2.6% faster) |
| `K31_RES_PROMPT`, `K31_RES_PROMPT_SUB` | 1, 2 (4 with `CONTEXT=1M` or `K31_RES_PROMPT_NB=0`) | while a long prompt is read, the stations also work out after each piece which experts move into GPU memory (alike on both), and inside a piece, every 2 expert layers (1.2-1.4: 4), the moves whose reads are done take effect. A long prompt then finds more of its experts in GPU memory and comes out closer to the official model (since 1.2). Against 1.1 a prompt right after a start reads about as fast (32K tokens faster, 128K the same), and one after other long prompts about 3% slower |
| `K31_RES_PROMPT_SAME`, `K31_RES_PROMPT_LAG` | 1, 4 (2 with `CONTEXT=1M` or `K31_RES_PROMPT_NB=0`) | a move started inside a piece may take effect later in the same piece, so its place in GPU memory serves several moves a piece; the CPU may run four of those points ahead of the GPU (1.2-1.4: two) |
| `K31_RES_PROMPT_BESIDE`, `K31_RES_PROMPT_SUB_LAND` | 1, 40 (since 1.8; off with `CONTEXT=1M`, 16,384-token pieces or `K31_RES_PROMPT_NB=0`) | the experts that move into GPU memory inside a piece are put in place at the end of a layer, beside the next layer's attention, and each layer waits only for its own (up to 1.7.1 the GPU stopped at every second layer until all of them were in place); at most 40 take effect at one point of a piece, the longest overdue first, the rest at the next points, the same number on both stations. What moves is decided as before (the same on both stations): only when each move takes effect on a station changes. Measured on 2026-12-16 against 1.7.1, both on: a 32K prompt's 8,192-token pieces 7.6% shorter and a 108K prompt's 7.4% (about 100 ms each), first tokens 5.8% and 6.6% sooner, the long texts' KLD the same (0.0257 against 0.0257; rot32 0.0273 against 0.0268, within two starts' noise), the same GPU memory, 0 mismatches. The first alone left the station that moves the most experts setting the pace (one station put all 1,536 moves of a piece in place, up to 96 at one point): 32K pieces 5.2% shorter, 108K 1.0% longer; answers as fast. With `CONTEXT=1M`, 16,384-token pieces or `K31_RES_PROMPT_NB=0` both are off (not measured there; a line at the start says so), and values given there are used. `0`: as up to 1.7.1. Refused with three stations (measured with two) |
| `K31_RES_PROMPT_ROWS`, `K31_RES_PROMPT_FLIGHT`, `K31_RES_PROMPT_ROUNDS`, `K31_RES_PROMPT_LEAD` | 512, 1536, 20, 1 (768, 10 with `CONTEXT=1M` or `K31_RES_PROMPT_NB=0`) | a piece counts from 512 tokens; at most 1,536 moves under way (1.2-1.4: 768), 20 rounds of choices a layer (10); a move chosen after one piece is read during the next |
| `K31_RES_PROMPT_NB` | 1 (since 1.5; 0 with `CONTEXT=1M`) | the larger budget above for moving a long prompt's experts into GPU memory: 1,536 moves under way, 20 rounds of choices a layer, taking effect every 2 expert layers, the CPU up to 4 such points ahead (`0`: 768, 10, 4 and 2, as in 1.2 to 1.4). Measured on 2026-12-13 against `0`, both with 1.5's other settings (and a step for the ends of prompts that 1.5 leaves out): long prompts closer to the official model (KLD 0.0312 against 0.0365 over the six long texts, 0.0356 against 0.0452 on the rows read as part of a prompt), their first tokens about 6% later, the same GPU memory. With `CONTEXT=1M` the default is 0: it has not been measured with a million-token prompt; `1` asks for it anyway |
| `K31_RES_PROMPT_NOW` | 1 (since 1.5) | after each piece of a prompt, which experts move into GPU memory is decided from that piece's own choices of experts rather than the piece's before it, so the moves land a piece sooner (the second piece of a prompt found 39% of its routing weight in GPU memory instead of 26%); the CPU waits for the GPU at the end of each piece for it. Measured on 2026-12-13 against `0`: long prompts closer (KLD 0.0345 against 0.0367 over the six long texts, 0.0431 against 0.0483 on the rows read as part of a prompt), first tokens and answers unchanged. `0`: as in 1.2 to 1.4. Both stations must have the same value (it is in the plan's checksum) |
| `K31_RES_PROMPT_PRICE` | `/engine/profiles/price-prompt-2bit.json` (since 1.6; off with `CONTEXT=1M` or 16,384-token pieces) | a table of one integer price a layer (the default: the 2-bit error of each layer, from a sensitivity study of the model): a prompt decision then moves experts into GPU memory in one order across layers, by price x how much better the expert brought in scores than the one it replaces, so most moves go to layers 48-92, where a 2-bit pick costs 4 to 17 times more; a prompt's last decision and the decisions while answering keep the rule of one move a layer at a time. Measured on 2026-12-14 against that rule alone, both with the smaller budget of 1.2 to 1.4 for a prompt's moves (`K31_RES_PROMPT_NB=0`'s): the rows read as part of a prompt closer to the official model (KLD 0.0378 against 0.0428), the six long texts 0.0324 against 0.0342, the answers' rows 0.0279 against 0.0272; prompt pieces 0.3-0.7% slower, first tokens and answers as fast; in layers 48-92 a piece read 70% of its routing weight exact instead of 64% (31% instead of 42% in layers 1-47). Inside 1.6 (2026-12-15, with its default budget, the shelf and policy-duo-open36.json): the rows read as part of a prompt 0.0324 against 0.0356 without it, the long texts 0.0272 against 0.0291. With `CONTEXT=1M` or 16,384-token pieces it is off (not measured there; a line at the start says so), and a table given there is used. `0`: off. Both stations must have the same table (it is in the plan's checksum) |
| `K31_PROMOTE_FLIGHT`, `K31_PROMOTE_WORKERS`, `K31_MERGE_CPU` | 96, 24, 0 | experts being read into GPU memory at once (their landing places take 1.6 GiB of GPU memory), the threads that read them, and where an expert is put together: on the GPU. More was measured on 2026-12-13 (192 at once, 48 threads, a budget of 1,536 moves, with 1.4's other settings): long prompts closer (KLD 0.0339 against 0.0370) but their first tokens 8.1-8.6% later and 3.2-3.4 GiB less GPU memory free at a piece's peak. More than 96 is refused with `CONTEXT=1M` (a long prompt's peak left under 0.4 GiB) and with 16,384-token pieces |
| `K31_HBM_MAP` | `hbm-map-duo.json` | how many experts of each layer stay in GPU memory: 9,354 rows (`hbm-map-duo-9656.json` holds 302 more in what the drafter's move frees: measured, no gain; `tools/duo/hbmmap.py` makes a map for another row budget within the engine's start-up rule) |
| `K31_POLICY` | `policy-duo-open36.json` (since 1.6) | which of a token's picks read an expert's row in GPU memory: since 1.6 every pick does in layers 36-92 (before, in 48 of those 57 layers only a token's strongest picks did, and the rest took the expert's average output), which brings the answers closer to the official model (KLD 0.0292 against 0.0346 while writing answers) for 2.7% fewer steps a second with one conversation and 3.6% with eight; `policy-joint15.json` keeps the earlier trade |

</details>

<details>
<summary>The service (<code>duo/front.py</code>)</summary>

`./duo.sh up` starts it with these; `python3 duo/front.py --help` lists them.

| option | from | meaning |
|---|---|---|
| `--host`, `--port` | `SERVE_HOST`, `SERVE_PORT` | where it listens |
| `--max` | `MAX_SEQS` (8) | requests at once; more wait their turn |
| `--homes` | `ALONE` | the stations that may go on alone |
| `--warm` | | a few requests of its own before the first client's |
| `--a`, `--b`, `--a-ctl`, `--b-ctl` | `LINK_*`, `ENGINE_PORT` | the engines and their control ports |

</details>

## `engine/profiles/duo-quality.env`: quality mode

Quality mode (opt-in, since 1.9) is `duo.env` and the late tier. An expert that a step needs but neither station holds
in GPU memory, or on its RTX in time, is replaced by its average output, as in the default mode; meanwhile each
station's CPU cores compute the strongest of its own such experts from their 2-bit copies, and the difference from the
average lands a layer and a half later. Start both stations with it, `PROFILE=duo-quality ./duo.sh up`: a station in
quality mode refuses to pair with one that is not. The [README](../README.md#quality-mode) gives what it costs and
what it gains.

| variable | value | meaning |
|---|---|---|
| `K31_DUO_MODE` | `quality` | the mode's name, for the logs and checks |
| `K31_LS_WORD`, `K31_LS_RECV_NOFENCE` | 0, 0 | the earlier form of the messages between the stations ([above](#engineprofilesduoenv-how-the-engines-run)); the profile refuses the late tier with `K31_LS_WORD` before the engine loads |
| `K31_LATE`, `K31_LATE_ANY` | 1, 1 | the late tier, whose jobs publish their experts one at a time, the most valuable first: the step takes whatever is done when it looks |
| `K31_LATE_LAG`, `K31_LATE_LAND`, `K31_LATE_OPERAND` | 2, `attn`, `block` | a layer's job is taken at the next layer's exchange and lands behind the first projection of the layer after, in the operand it belongs to |
| `K31_LATE_CAP`, `K31_LATE_SLOTS` | 4, 4 | at most 4 experts a job (a layer's call on one station); with one conversation the step finds about two done |
| `K31_LATE_POST` | `unitk` | a step's job is posted as soon as its experts are chosen, beside the GPU's own expert work |
| `K31_LATE_STREAMS`, `K31_LATE_PRIO` | 2, -1 | the landing's work runs on GPU streams of its own, at high priority |
| `K31_POOL_THREADS` | 32 | the CPU threads that compute the experts, on cores 24 and up; the engine's own threads move to cores 0-21 |
| `K31_LATE_NOPREP` | 1 (since 1.9.1) | quality mode keeps the default mode's single program that chooses each token's experts and plans the layer's work, and the late tier reads the choices from it; `0`: separate steps, as in 1.9 |
| `K31_RES_SCORE_WAIT`, `K31_RES_TICK_BATCH`, `K31_FNV_NATIVE` | `late`, 1, 1 (since 2.0, set by `duo.env` with the late tier; in the default mode too since 2.0, where the release panel reads it) | the step that decides which experts move into GPU memory first puts in place the moves already due, and only then waits for the scores it decides from; it puts a step's moves in place with one GPU program and writes their lookup tables with another, both checked against the one-at-a-time forms when the engine starts (it refuses to start if they differ); and it computes the check sum the two stations compare in native code. None of them changes which experts move. Measured 2026-12-19 against 1.9.1's quality mode: one conversation 3.6-3.8% more answer steps a second |
| `K31_RES_SPLIT`, `K31_RES_SPLIT_HELPER` | 1 in quality mode since 2.1, 0 in the default mode; 0 | 1: the step that decides which experts move into GPU memory no longer waits for the scores at its own step; it is made at the next step instead, from the same scores, with the same result and the same landing steps, so the next forward goes out without the wait. Both stations check the decision one forward later than before. `K31_RES_SPLIT_HELPER=1` makes it on a separate CPU thread meanwhile. `K31_RES_SPLIT_CHECK=N` makes every N-th such decision a second time and counts any difference in the log. What it costs: the RTX's experts for the next steps start one step later, so a little less is computed there (17.5% of a token's experts against 17.9%). Measured on 2026-12-21 and 22 on 2.0: quality mode 3.3% more answer steps a second with one conversation, for 2.3% higher KLD while writing answers and 1.9% higher over the long texts (one pair of starts, before 2.1's row weights below); the default mode 0.84% more answer steps a second with one conversation (two pairs of starts) for 2.9% higher KLD while writing answers, so it stays off there |
| `K31_LATE_ROWW` | `1,0.665,0.432,0.266,0.18` (since 2.1) | in one conversation's step (five rows: the token being checked, then the four guesses) the CPU cores compute first what the rows that will count need: each expert's value is its weight squared times the chance that its row is kept, which falls from guess to guess. A step of more rows, several conversations', keeps every row alike (`K31_LATE_ROWW_T`, 5). The same work in the same time. Empty: every row alike, as up to 2.0 |
| `K31_LATE_POOL_WARN_S` | 2 (since 1.9.1) | when jobs were posted and the CPU threads took none for this many seconds, or they stopped, the log says `WARNING late tier: the Grace pool is ...` at once, again each minute while it lasts, and says when they serve again. Meanwhile that station's corrections are left out on both stations alike: the answers stay in step, less close |

Since 1.9.1 quality mode takes the default mode's answer-step settings too (above), all but the messages' one-write
form, and it refuses to start without `K31_DUO_MODES=1` and `K31_LS_ADMIT=1` (`duo.env` sets both): every wait that can
give up relies on them to part the stations before a broken step's words are taken. Two dials stay unset and were not
measured for serving: `K31_LATE_TAKE=full:N` (each step waits for N experts: closer, slower) and `K31_LATE_MAP` (jobs
in some layers only: cheaper, less close).

## Long conversations: `CONTEXT` (262,144 by default)

`CONTEXT=1M` in `pair.env` (or the environment of `./duo.sh up`) lets conversations reach 1,048,576 tokens, the model's
own limit; both engines get the same setting. The README's [long conversations](../README.md#long-conversations-up-to-1m-tokens)
says what it costs, as measured.

| variable | default | meaning |
|---|---|---|
| `CONTEXT` | unset: 262,144 tokens | `1M`: up to 1,048,576 tokens, as in 1.3: `MAXLEN`, `KV_BYTES` 22 GiB and the keys and values of the small model that guesses words ahead in host memory in BF16; the engine's limit on each station's host memory is 445 GiB (447 GiB with `KV_FORMAT=fp8i4`, 433 GiB with `KV_DRAFT=fp8`), against the default's 430 GiB. 1.5's prompt settings apply too, but for `K31_PROMPT_JOIN` (refused) and `K31_RES_PROMPT_NB` (0 by default); 1.8's copy drafts are off (`K31_COPY=1` takes them; not measured there) |
| `K31_DRAFT_KV_HOST` | 1 | the keys and values of the small model that guesses words ahead in host memory, read in place (since 1.4; 9.06 GiB pinned with `KV_DRAFT=fp8`, in 0.4 s): the GPU's KV memory then holds 2.2 times the tokens. Measured with the same room for eight conversations (2026-12-12): one to eight conversations 0.3-1.8% slower, 4.4 GiB more GPU memory free (9.2 GiB at the least while eight long prompts are read, against 4.8). `0`: on the GPU, as in 1.3, with `KV_BYTES` 22 GiB |
| `KV_FORMAT` | `fp8` | how the sparse attention's keys are kept: `fp8` (the latent and the index key in 8-bit, as before) or `fp8i4` (the index keys in 4-bit MXFP4: 9% more tokens a GiB) |
| `KV_DRAFT` | `fp8` (`bf16` with `CONTEXT=1M`) | the keys and values of the small model that guesses words ahead in 8-bit (half the memory of `bf16`, 1.3's); the answers' distribution cannot change, how many guesses are taken can. Measured at the same speed (2026-12-12: 57.3 steps a second with one conversation against 57.5, 238.4 with eight against 238.9) |
| `K31_DUO_FAILOVER_KEEP` | 0 | N > 0: a station that goes on alone after losing the other reads the conversations under way again from its cache, less each one's last N blocks of 16,384 tokens, instead of from their first token |

## Images: `VISION` (on by default)

Kimi K3.1 Pro reads images, with a vision tower whose weights (0.83 GiB) come with the stripped checkpoint. The engines
load it unless `VISION=0`, which also gives its memory back to the keys and values (65 blocks of 16,384 tokens instead of
58; 1.3, with 22 GiB: 524,288 tokens of room instead of 469,099, as vLLM reports it). It runs in
BF16, as the checkpoint has it: the 8-bit forms the other layers get leave it out. Set it in `pair.env` (or in the environment of `./duo.sh up`): `duo.sh` gives both
engines the same settings, which they must run with. `./duo.sh check` says so when the stations' `config.env` disagree.

| variable | default | meaning |
|---|---|---|
| `VISION` | `1` | images in requests (OpenAI's `image_url` parts: an `https` link or a `data:` URL); `0`: text only |
| `VISION_GB` | `2` | GPU memory for the vision tower, its encoder at its largest image and the encoded images waiting for their step, taken from the keys and values (`KV_BYTES`). Measured: 1.32 GiB a station (the 0.83 GiB tower, and what the encoder keeps from its largest image); with them the room that eight conversations share is 58 blocks of 16,384 tokens instead of 65 (1.3, with 22 GiB: 469,099 tokens instead of 524,288, as vLLM reports it). One request of `MAXLEN` tokens must still fit; `MAXLEN` shrinks if it would not. Reading long prompts takes working memory of its own for a few seconds, with or without images ([GPU memory](operations.md#gpu-memory)) |
| `VISION_IMAGES` | `8` | images a request at most |
| `VISION_PATCHES` | the model's own, 65,536 | at most this many 14-pixel squares an image (four make one token: up to 16,384 tokens an image); larger images are scaled down to fit |
| `DUO_IMAGE_MAX_MB`, `DUO_IMAGE_FETCH_S` | `20`, `20` | the service's limits for an image it fetches from a link: its size, and how long it may take |

What changes with images on, for every request: each step hands the model its inputs as vectors (vLLM's way for models
that read images), worked out just before the step, so the preparation that otherwise runs beside the step
(`K31_PREP_SIDE`) runs before it. That costs nothing measurable: the same three 800-token answers took 19.22 s with
images on and 19.23 s without. A start takes about 2.5 minutes longer the first time (the encoder's kernels are
compiled). The service
fetches every linked image once and gives both stations the same bytes; both stations encode it themselves, and the
fingerprints of their messages show at once if their results ever differ (as with any input: the answers under way go
on at one station).

## Switches that are off: experiments and diagnostics

The code reads more switches than `duo.env` sets. Everything above is what the release runs and was measured with.
The switches below are off by default, and nothing in the README was measured with them: some were tried and lost
([sharding-attempts.md](sharding-attempts.md) says which and why), some are built but not yet measured in serving, some
only write diagnostics. Leave them off for serving.

<details>
<summary>The main ones</summary>

| switches | what they are | why off |
|---|---|---|
| `K31_LS_MANY_UP`, `K31_LS_MANY_HALF` | steps of 9 to 32 rows end in one kernel that adds the other station's half (and, with the second, each station computes one of the two shared experts for them) | their unit tests pass; not yet measured in serving |
| `K31_MANY_NOPREP` | steps of 9 to 24 rows without vLLM's preparation kernel | not measured in serving |
| `K31_I8_T`, `K31_I8_TC`, `K31_I8_ROWS_XA` | other forms of the 8-bit products for a few rows | not the shipped forms; not measured in serving |
| `K31_PROMPT_SHARED_LATE` | the shared experts of a prompt piece later in the layer | slower, and 4.5 GiB less GPU memory free |
| `K31_WARM_SIZES` | prompt piece sizes, read once each at the start so that the first prompts of those sizes do not wait for their GPU programs to load | not measured in serving: its one run, beside another change that 1.5 leaves out, stopped an engine at its start. Leave it unset |
| `K31_DRAFT_KV8` | `1`: that small model's keys and values for those rows come from an 8-bit copy of its projection (73 MB) instead of a 16-bit one (147 MB); its guesses round differently, the answers keep their distribution | not yet measured in serving |
| `K31_LS_MLP0` | the first layer's dense MLP computed by halves, one on each station, in 8-bit rows (calls of up to 8 rows) | measured once with one conversation: from the first layer to the first expert call 0.04-0.05 ms shorter; its closeness not yet measured |
| `K31_DRAFT_QKFUSE` | the small model's norms, rotation and cache writes in fewer GPU programs | not used: it refuses the 8-bit keys and values that small model keeps since 1.4 |
| `K31_RES_BAND_INDEX` | `1`: the residency's tick finds the RTX's acknowledged entries through an index instead of a search; the same entries at the same times, less host work | not yet measured |
| `K31_LS_EAGER` | every GPU program loaded at the engine's start | starts take many minutes longer |
| `K31_DUO_SHARED`, `K31_DUO_WING` | an earlier design: one station's service computes part of the other's layers | test servers only (refused on port 8113); the lockstep replaced it |
| `K31_MM_D`, `K31_MM_ALLT`, `K31_MM_FEW_COMBINE` | other builds of the expert program | `K31_MM_D` is unfinished and refused; the others are derpk31pro's, not used here (`duo.env` runs `K31_MM_K2`) |
| `K31_LATE`, `K31_POOL` | experts computed by the CPU cores (the late tier) | on in quality mode only (its own profile, above) |
| `K31_LATE_STAGER` (`K31_LATE_STAGER_CARVE` and `K31_CARVEOUT_KDA=0` were measured beside it) | quality mode: a landing's add into the layer waits on the GPU by polling a flag, instead of an event | measured slower (2026-12-19: one conversation 0.6% to 1.9% slower), and a wait that gives up is only counted: not for serving |
| `K31_LS_HARNESS` | lets the late tier start without `K31_DUO_MODES` and `K31_LS_ADMIT`, for measurement runs whose own watch ends the run at the first fault | never for serving: without the modes' watch, a station whose wait for the other gave up would go on with results that differ |
| `K31_TAIL_FAULT` | tests only: makes this station's last messages of a step faulty on purpose, to check that the other one notices | never set it |
| `K31_VSX_FAULT`, `K31_LS_TEAR` | tests only (2.0): `K31_VSX_FAULT` makes this station's halves of the output layer, or its verdict word, faulty on purpose; `K31_LS_TEAR=N` sends the N-th message of the last expert layer with its first bytes missing, so it lands torn in the other station: both check that the stations part before that step's words go out | never set them |
| `K31_LS_VSPLIT_CHECK` | `0`: 1.9.1's forms of the output layer's halves: no fingerprint of the head's input and no check of the halves' own bytes when vLLM's sampler takes a step, and no verdict word in steps whose head is not split. Both stations must agree (they refuse to pair otherwise) | on since 2.0: about 5 to 6 microseconds a step at five rows in a unit test on one station (4.6 with plain doorbells, 6.2 with descriptor rings), about 0.03% of a step; their cost with both stations serving was not measured for 2.0 |
| `K31_FRONT_EARLY`, `K31_BAND_ROWS_EARLY` | the RTX's part of a step sooner: `K31_FRONT_EARLY=1`, the band's send plans from a word the routing program publishes with the picks, about 3.5 microseconds before its own; `K31_BAND_ROWS_EARLY=1`, the send stores its rows and announces them as they are made, and the RTX copies them before the call starts. The same bytes and bits | both measured on 2026-12-20 in the default mode, and off: `K31_FRONT_EARLY=1` gave 0.1% fewer answer steps a second on the release panel's one-conversation text; `K31_BAND_ROWS_EARLY=1` gave 2.3% fewer, with the RTX's answer about 10 microseconds later |
| `K31_LS_REQUIRE_ORDER` | `1`: an engine refuses to start unless the RDMA library reports that the network card places each RDMA write's bytes in order as a whole message. Unset, each station logs the answer at every start (since 1.9.1) and goes on; since 2.0 the line also gives the card's own answer, read through DEVX, which this setting does not read | the library asks the card only on x86 hosts and on any other says no, so on these stations `1` always refuses ([what it means](release-architecture.md#leaving-the-lockstep)) |
| `K31_PROMPT_SPEC_EARLY`, `K31_PROMPT_CELANE_BUFS=4` | a fourth buffer for a prompt layer's expert copies, and the copies put into the places used longest ago, so the next layer's copies can start before this layer's last ones are used | measured on 2026-12-16 against 1.7.1: the fourth buffer alone, prompt pieces 1.7% slower and as fast (32K, 108K prompts); with the early copies, the first expert round of a layer waited 0.06-0.11 ms for its copies instead of 0.28-0.40, but the rounds took 9-11% longer (the next layer's copies cross the link during them), pieces 0.4% and 2.3% slower; either takes 1.9-2.7 GiB more GPU memory at a piece's peak. Not offered: the copy lane keeps three buffers (`K31_PROMPT_CELANE_BUFS=3`) |
| `K31_LS_STAMPS`, `K31_LS_DUMPS`, `K31_LS_STAMP_DUMP_S` | diagnostics: the times of every message, and the inputs of the first steps whose fingerprints differ (`K31_LS_DUMPS`, 3 by default) | they only write files |
| `K31_V_...` | timing stand-ins whose outputs are wrong | refused on port 8113 and on any address but 127.0.0.1 |

</details>
