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
