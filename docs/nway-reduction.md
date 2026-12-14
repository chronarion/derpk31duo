# N-Way Cross-Station Determinism & Reduction Contract

In an $N$-station sharded lockstep ($2 \le N \le 8$), every station runs the same model forward on the same batch and must compute **bit-identical** outputs at every cross-station boundary. For $N = 2$, IEEE-754 addition of two wire-rounded operands is commutative ($\operatorname{fl}(a + b) = \operatorname{fl}(b + a)$ for all finite inputs and signed zeros), so local-first addition (`own + peer`) happens to agree across stations A and B.

For $N \ge 3$, floating-point addition is **not associative**:

$$\operatorname{fl}(\operatorname{fl}(a + b) + c) \ne \operatorname{fl}(\operatorname{fl}(b + c) + a)$$

and intermediate rounding to BF16 between adds introduces further order-dependent drift. Every cross-station reduction in Parts 2 and 3 must obey the following contract so that all $N$ stations remain bit-identical step after step.

---

## 1. The Five Mandatory Rules

### Rule 1 — Identical wire-rounded operands
Every station sums the exact same $N$ wire-rounded values $v_0, v_1, \dots, v_{N-1}$, where $v_r = Q(C_r)$ is the value produced by global rank $r$ after passing through the wire representation $Q$:

- **`K31_LS_WIRE=0` (BF16)**: $Q(x) = \text{bf16}(x)$, unpacked to exact FP32 via zero-extended upper 16 bits (`bf2f(b)`).
- **`K31_LS_WIRE=1` (int8, 1 FP32 scale per row and 32 columns)**: each station quantizes its **own** partial with the identical `x_q8` routine it used to send on the wire and dequantizes every operand with an explicit non-fused FP32 multiply:
  $$v_r = \text{\_\_fmul\_rn}(\text{float}(q_r), \text{scale}_r)$$
  Never substitute unrounded local `C_me` for $Q(C_{\text{me}})$, and never fuse the dequantize multiply into an accumulation FMA (`ffma`).

### Rule 2 — Strict global-rank summation order ($0 \to 1 \to \dots \to N - 1$)
Each station has a unique global rank $\text{me} \in \{0, 1, \dots, N - 1\}$. Its $P = N - 1$ peer landing slots are indexed in **strictly ascending global rank order**:

$$\text{peer\_ranks} = [r \in \{0, \dots, N - 1\} \mid r \ne \text{me}]$$

Therefore, peer slot $p \in \{0, \dots, P - 1\}$ holds global rank $(p < \text{me}\ ?\ p : p + 1)$, and global rank $r$ maps to:

$$\text{operand}(r) = \begin{cases}
\text{own} & \text{if } r = \text{me} \\
\text{peer}[r] & \text{if } r < \text{me} \\
\text{peer}[r - 1] & \text{if } r > \text{me}
\end{cases}$$

Every reduction iterates strictly over global rank $r = 0, 1, \dots, N - 1$:

- **Never** sum in RDMA arrival order (network timing differs across stations).
- **Never** sum in local-first order (`own + peer[0] + peer[1] + ...`, which permutes the operands differently on every station).

### Rule 3 — Fixed precision, explicit `__fadd_rn`, single final rounding
All $N$ operands are accumulated left-to-right in IEEE-754 `binary32` (`float`) starting from global rank 0's operand, with **explicit `__fadd_rn`** (forbidding FMA contraction and compiler reassociation) and a **single** round-to-nearest-even conversion to BF16 (`__float2bfloat16_rn`) at the end:

```cpp
float acc = operand(0);
for (int r = 1; r < N; r++) {
  acc = __fadd_rn(acc, operand(r));
}
uint16_t out = __float2bfloat16_rn(acc);
```

Initializing `acc = operand(0)` (rather than `+0.0f`) preserves exact IEEE-754 signed-zero semantics (for example, `(-0.0f) + (-0.0f) == -0.0f`) and reduces to the exact single `__fadd_rn(v_0, v_1)` instruction of the $N = 2$ kernels when $N = 2$, guaranteeing **100% bit-identity** with $N = 2$.

Intermediate BF16 rounding between additions is **forbidden**.

### Rule 4 — Always add all $N$ partials (never skip empty/zero partials)
All $N$ partials $v_0, \dots, v_{N-1}$ are unconditionally included in the $0 \to \dots \to N - 1$ chain, even if a station had zero owned picks for a token/layer and sent all zeros. Skipping a `+0.0f` operand on some stations while adding it on others can flip `-0.0f` to `+0.0f` (since `(-0.0f) + (+0.0f) = +0.0f`) and alter downstream bit patterns or checksums.

### Rule 5 — Missing partial = lockstep failure (`LOCK -> HOME`)
If any peer $p \in \{0, \dots, P - 1\}$ fails to deliver its trailer within `timeout_ns` (governed by `x_give_up` / `up_give_up` and `status[9] = F`), the receive records a timeout (`status[0]++`), marks forward `F` void (`status[9] = F`), and substitutes `0.0f` for the missing peer **solely so the GPU kernel terminates without hanging**. `duomode.py` observes the timeout counter increment and transitions the station `LOCK -> HOME`, discarding the void forward. A lockstep step **never** commits or serves a partial subset sum.

---

## 2. Kernel & Feature Coverage (Parts 2 & 3)

| Cross-station operation | Phase | Reduction / merge rule | Implementation |
|---|---|---|---|
| Routed MoE latent partials (`[T, 3584]`, BF16 `wire=0` and int8 `wire=1`) | **Part 2** | Rules 1–5 (`0 -> ... -> N - 1` FP32 `__fadd_rn` + single BF16 round) | `duo/duok.cu` (`k_x_recv_n<NR>`), `duo/upst.cu` (`k_up_rows_n`, `k_up_ahead_n`, `k_up_land_n`, `k_up_flow_n`), `duo/upmany.cu` (`k_up_many_n`) |
| Shared expert partials (`K31_LS_SHARED_HALF`, `K31_LS_MANY_HALF`) | **Part 3** | Rules 1–5 (`0 -> ... -> N - 1` FP32 `__fadd_rn` + single BF16 round) | Guarded fail-closed for `N > 2` in Part 2 |
| Attention head-group / prompt-row outputs (`K31_LS_KDA_HEADS`, `K31_DSA_CHAIN_HEADS`, `K31_PROMPT_ROWS_SPLIT`) | **Part 3** | Concatenation in canonical global rank / head / row order `0 -> ... -> N - 1`; any partial-sum reduction obeys Rules 1–5 | Guarded fail-closed for `N > 2` in Part 2 |
| Vocabulary head statistics (`K31_LS_VSPLIT`, `K31_LS_VSPLIT_DRAFT`) | **Part 3** | Shard-local logsumexp / normalizer terms combined in `0 -> ... -> N - 1` FP32 `__fadd_rn` order; cross-station `argmax` / top-$k$ tie-break strictly prefers **lowest global rank** (and lowest local vocab index within that rank), matching global lowest-token-ID tie-breaking when vocab shards follow global rank order | Guarded fail-closed for `N > 2` in Part 2 |

---

## 3. Shared-Memory Constraint on GB300 (`upst.cu`, `upmany.cu`)

On GB300 (`sm_103a`), the fused staged up-projection kernels already sit near the 227 KiB per-SM dynamic shared-memory ceiling (`ws` takes 168 KiB and one peer's `xs` takes up to 56.1 KiB, leaving ~2.4 KiB headroom at `T = 8`).

Accordingly, all $N$-way fused kernels (`k_up_rows_n`, `k_up_ahead_n`, `k_up_land_n`, `k_up_flow_n`, `k_up_many_n`) keep `xs` sized for **one peer only** (zero extra dynamic shared memory):

- In `k_up_flow_n`: `mbar_init(&s_ch[c], P)` waits on all $P$ peers' markers for chunk $c$; peer `0` bulk-copies into `xs` via `bulk_g2s`, while peers `1 .. P - 1` arrive on `s_ch[c]` (after `__threadfence_system()`) and are read by the compute warps directly via `__ldcg`.
- In `k_up_land_n`: peer `0` bulk-copies into `xs`; peers `1 .. P - 1` are read via `__ldcg`.
- In `k_up_rows_n`, `k_up_ahead_n`, and `k_up_many_n`: `xs` holds `own`; all peers `0 .. P - 1` are read via `__ldcg` one vector piece at a time.

Regardless of whether a given operand came from registers (`own`), shared memory (`peer[0]`), or `__ldcg` (`peer[1..P-1]`), the arithmetic reduction strictly follows `0 -> 1 -> ... -> N - 1` in FP32 with `__fadd_rn` and one final BF16 round.

---

## 4. Reference Verification Vectors

Any implementation of the contract must pass at least the following adversarial BF16 triples (checked in `engine/tests/test_lockstep_nway_cpu.py` and the loopback GPU tests `duo/test_*_nway.py`):

1. **Catastrophic cancellation** (`(16384.0, -16384.0, 1.0)`): `(v0 + v1) + v2 = 1.0`, whereas `(v1 + v2) + v0 = 0.0` (different permutations diverge by 1.0).
2. **Sub-ULP accumulation** (`(1.0, 2^-9, 2^-9)` in BF16 where $\text{ulp}_{\text{bf16}}(1.0) = 2^{-7}$):
   - FP32 accumulation + single BF16 round: `1.0 + 2^-9 + 2^-9 = 1.0 + 2^-8` (exact half-ULP -> rounds to even `1.0`), whereas `(1.0, 2^-8, 2^-8)` accumulates to `1.0 + 2^-7` (`1.0078125`) in FP32, while intermediate BF16 rounding swallows both `2^-8` additions and produces `1.0`!
   - Non-associative triple `(1.0, 2^-8, 2^-8)`: `bf16(bf16(1.0 + 2^-8) + 2^-8) = 1.0` vs canonical FP32 `bf16((1.0 + 2^-8) + 2^-8) = 1.0078125` vs `bf16((2^-8 + 2^-8) + 1.0) = 1.0078125`.
3. **Signed zero** (`(-0.0, -0.0, -0.0)` vs `(-0.0, +0.0, -0.0)`): all ranks produce identical sign bits because rank 0 initializes `acc` and no partial is ever skipped.
4. **$N = 2$ bit-identity**: for any pair `(v_0, v_1)`, `reduce_n(2, me=0, v_0, [v_1]) == reduce_n(2, me=1, v_1, [v_0]) == f2bf(__fadd_rn(v_0, v_1))`.
