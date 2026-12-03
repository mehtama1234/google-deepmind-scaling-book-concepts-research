# google-deepmind-scaling-book-concepts-research — Why can copying a winning cluster layout still crash or crawl?

# Deep Survey: 4D/5D Distributed Training — DP, FSDP, Tensor & Pipeline Parallelism

- **Theme Slug:** `distributed-training-parallelism-tradeoffs`
- **Fundamental Limit:** `boundary_constraint`
- **Primary Pinned Sources:**
  - `raw-material/extracted/05-training.md` (Part 5: How to Parallelize a Transformer for Training)
  - `raw-material/extracted/06-applied-training.md` (Part 6: Training LLaMA 3 on TPUs)
  - `raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Parts 5 & 6)
`raw-material/extracted/05-training.md` and `raw-material/extracted/06-applied-training.md` show that training a frontier model (such as LLaMA 3-70B on TPU v5p) is a constrained optimization problem over four coupled parallelism axes—each with its own hard communication and memory boundary:

1. **Pure Data Parallelism (DP):**
   - Replicates weights and optimizer state on every chip; only gradients are `AllReduce`d once per step.
   - **Boundary:** Fails immediately when model + optimizer state (~16 bytes/param) exceeds a single chip's HBM capacity (e.g., ~1.1 TB for 70B vs. 95 GB on TPU v5p or 80–192 GB on GPUs/Ironwood).
2. **Fully-Sharded Data Parallelism (FSDP / ZeRO-3):**
   - Shards weights, gradients, and optimizer states across $X$ chips; `AllGather`s each layer's weights just before forward/backward and `ReduceScatter`s gradients afterward.
   - **Communication Roofline Boundary:** FSDP stays compute-bound only when per-chip batch tokens $B_{\text{local}} = B_{\text{global}} / X$ exceeds the chip's communication critical batch size ($B_{\text{local}} \ge \frac{C_{\text{peak}}}{W_{\text{ICI}}} \cdot \text{bytes/weight}$). Scaling $X$ past $B_{\text{global}} / B^*_{\text{FSDP}}$ stalls every layer waiting on weight gathers!
3. **Tensor Parallelism (TP / Megatron):**
   - Shards activations and weights along hidden dimensions ($F$, $n_q$) across $Y$ chips, triggering `AllReduce` / `ReduceScatter` + `AllGather` twice per layer.
   - **Boundary:** TP stays compute-bound only while $Y \le \frac{F \cdot W_{\text{ICI}}}{C_{\text{peak}} \cdot \text{bytes}}$ (typically $Y \le 8$ on Hopper NVLink nodes, or up to ~8–16 on TPU ICI). Beyond this ceiling, per-layer activation communication exceeds matmul compute.
4. **Pipeline Parallelism (PP):**
   - Splits $L$ layers across $P$ stages, communicating only small point-to-point activation tensors between stages.
   - **Boundary:** Introduces a pipeline bubble fraction $\text{bubble} = \frac{P - 1}{P - 1 + M}$ for $M$ micro-batches (reduced by interleaved schedules or DeepSeek's bidirectional DualPipe), requiring $M \gg P$ to keep bubble overhead small.

### Combining FSDP + TP + PP
Because global batch size $B_{\text{global}}$ is fixed by optimization dynamics (raising it too high hurts token efficiency), scaling to thousands of chips requires combining axes so no single boundary is violated: shard weights via FSDP up to the per-chip token limit, add TP inside fast intra-domain links to cut activation memory and shrink per-chip batch, and add PP across slow inter-pod links.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Distributed training roofline equations define a strict **feasible polytope**: HBM capacity sets a lower bound on total model sharding ($X \cdot Y \cdot P$), global batch size caps $X \cdot M$, interconnect bandwidth caps $Y$ and $X$, and bubble tolerance caps $P/M$. Violating any single inequality forces either OOM or communication starvation.

### Industrial Lab Signal
- **Hugging Face Ultra-Scale Playbook** (`raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`): Over **4,100 empirical experiments** on up to **512 GPUs** confirm there is no universal 5D parallelism setting. Maximizing DP before sequential gradient accumulation wins wall-clock time until HBM or comms ceilings intervene, and keeping TP strictly intra-node (`<= 8` on Hopper) is essential.
- **DeepSeek-V3** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Trained a 671B MoE on 2,048 H800s with **zero tensor parallelism**, combining 16-way DualPipe PP, 64-way cross-node Expert Parallelism (capped at 4 nodes/token), and ZeRO-1 DP to stay inside every bandwidth boundary simultaneously.

### Industry Production Reality & Gap Diagnosis
Teams frequently copy a parallelism config from a blog post (e.g., `TP=8, PP=4, FSDP=8`) onto a different global batch size, sequence length, or interconnect tier, triggering either OOMs or <25% MFU. The underlying limit is a coupled **`boundary_constraint`**: every parallelism axis relieves one bottleneck only by pushing closer to another physical ceiling.

---

## 3. Verification Target
In `labs/lab05_distributed_training_parallelism_tradeoffs.py`, we deterministically model a 70B training run across 256 chips, evaluating HBM feasibility, FSDP critical batch size, TP communication ceiling, and PP bubble fraction across candidate `(FSDP, TP, PP)` layouts to identify which configs satisfy all boundaries and maximize MFU.

---

# Why can copying a winning cluster layout still crash or crawl?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** desks, folders, handoffs, idle, limits

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does a team layout that ran smoothly on one cluster crash out of memory or stall on another?

Splitting work across desks saves space in each worker's folders, yet adds handoffs between them. Push one way of splitting too far and workers sit idle waiting on messages or run past desk limits. When you balance all splits inside every room limit together, however, the whole floor stays busy.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Solve the coupled feasibility inequalities across Data, Fully-Sharded Data, Tensor, and Pipeline parallelism simultaneously instead of tuning one axis in isolation.
2. **Why it helps:** Sizing FSDP above the per-chip token roofline, capping TP inside fast intra-node links, and giving PP enough micro-batches keeps HBM usage under capacity while preventing any single collective from exceeding layer compute.
3. **Why that matters:** It places the training layout inside the feasible operating region defined by memory capacity, global batch size, and link bandwidth boundaries.
4. **Simple picture:** Loading a small truck with heavy crates cannot be fixed by piling higher once you hit the bridge height limit; you must split weight across length, width, and extra trucks together.
5. **What would disprove it:** If doubling FSDP shards past the point where per-chip tokens drop below the hardware communication critical batch size maintains constant step-time scaling with no drop in MFU, then the coupled roofline boundary is not binding.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A restaurant adds more line cooks to speed up dinner, but once the grill runs out of burners, extra cooks only crowd the aisle and wait for pans.
- **Where the analogy breaks:** In distributed training, changing the split also changes memory footprint per chip and pipeline bubble length, so you can trade one hard ceiling (memory) directly against another (micro-batch count).
- **Boundary / counterexample:** If the optimization-dictated global batch size is too small for the total chip count, no static parallelism layout can keep every chip compute-bound simultaneously.
- **Transfer puzzle:** A warehouse divides order picking into 12 sequential stations to save shelf space per worker, while only 12 orders arrive per wave. *Predict the fraction of time workers spend idle during startup and drain, and explain how changing station count versus batching fixes it.*
  - *Strong answer:* Calculates roughly half the wave time is lost to pipeline bubble (11 / (11 + 12) ~ 48%) and recommends either reducing sequential stations or increasing wave micro-batches.
  - *Common misconception:* Assumes splitting into 12 stations always makes the warehouse 12 times faster.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **FSDP Critical Batch Size** (the minimum tokens per desk needed to hide folder handoffs), **Pipeline Bubble Fraction** (the share of time desks sit idle while the first and last orders drain), **5D Parallelism Feasible Region** (the narrow zone where memory, handoff speed, and batch limits all hold at once)
- **Source:** `research/deep-surveys/distributed-training-parallelism-tradeoffs.md` (SHA-256: `af2bbb522f19275f…`)
- **What proof does not establish:** Analytical feasibility models do not capture dynamic stragglers, network congestion jitter, or MoE expert load imbalance.
