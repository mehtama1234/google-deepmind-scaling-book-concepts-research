# google-deepmind-scaling-book-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 8

## Source: `research/deep-surveys/distributed-training-parallelism-tradeoffs.md`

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
Teams frequently copy a parallelism config from a blog post (e.g

## Source: `research/deep-surveys/inference-prefill-decode-roofline.md`

# Deep Survey: Inference Roofline — Prefill vs. Decode, KV-Cache & Batching

- **Theme Slug:** `inference-prefill-decode-roofline`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/07-inference.md` (Part 7: All About Inference)
  - `raw-material/extracted/04-transformers.md` (Part 4: Transformer Math)
  - `raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 7)
`raw-material/extracted/07-inference.md` decomposes autoregressive LLM inference into two physically opposite regimes:

1. **Prefill (Prompt Processing):**
   - Processes all $S_{\text{prompt}}$ input tokens in parallel as a large matrix multiply of effective batch size $B \cdot S_{\text{prompt}}$ (typically thousands of tokens).
   - Sits far to the right of the hardware roofline knee ($\alpha \gg \alpha^*$), making prefill **compute-bound**.
2. **Decode (Autoregressive Token Generation):**
   - Generates one token per sequence per step, so linear layers multiply a thin matrix $[B, D]$ by $[D, F]$.
   - Must stream **every model weight** AND **every active sequence's entire KV cache** from HBM on *every single generated token*.
   - For typical interactive batch sizes ($B \ll \alpha^*$), decode is brutally **memory-bandwidth-bound**.

### The Attention Arithmetic Intensity Ceiling
A central insight of `raw-material/extracted/07-inference.md` is that **batching helps MLP layers, but cannot fix decode attention**:
- For MLP weights, all $B$ sequences share the same weight matrix $W$, so arithmetic intensity grows linearly with $B$.
- For decode self-attention, each of the $B$ sequences has its *own* distinct KV cache of length $S$. Reading one KV token (key + value vector) is shared only across the $g = n_q / n_{kv}$ query heads mapped to that KV head!
- Therefore, in BF16, decode attention arithmetic intensity is capped at $\alpha_{\text{attn}} \approx g = n_q / n_{kv}$ (independent of batch size $B$ and context length $S$!). For standard MHA ($g=1$), $\alpha_{\text{attn}} \approx 1$ FLOP/byte; for GQA-8 ($g=8$, as in LLaMA 3-70B), $\alpha_{\text{attn}} \approx 8$ FLOPs/byte—still 20–40x below modern HBM rooflines (~166–313 FLOPs/byte)!

### KV-Cache Memory Capacity Wall
For a model with $L$ layers, $n_{kv}$ KV heads, head dim $d_h$, and precision $b_{kv}$ bytes/element, each cached token consumes:

$$\text{KV bytes/token} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b_{kv}$$

As context length $S$ scales from 2K to 128K, the KV cache per request grows linearly until HBM capacity caps the maximum concurrent batch size $B_{\max}$, forcing even MLP layers left of the roofline knee.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Roofline analysis proves that autoregressive decode hits a dual memory wall: HBM bandwidth bounds per-step latency (`(Weights + B * KV) / HBM_bw`), while HBM capacity bounds maximum batch size $B_{\max}$. Because attention intensity is bounded by $n_q / n_{kv}$ regardless of $B$, architectural KV reduction (MQA, GQA, MLA, sliding-window attention) is the *only* way to reduce attention byte movement per generated token.

### Industrial Lab Signal
- **DeepSeek-V3 Multi-head Latent Attention (MLA)** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Compresses keys and values into a shared low-rank latent vector of dimension $d_c = 512$ (plus a small decoupled RoPE key), cutting per-token KV-cache bytes dramatically relative to standard MHA and enabling far larger decode batches in HBM.
- **Google TPU v7 Ironwood** (`raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`): Designed explicitly for inference with **192 GB HBM3e** and **7.37 TB/s** HBM bandwidth (4.5x Trillium's bandwidth), directly expanding both KV-cache capacity and decode token rate.

### Industry Production Reality & Gap Diagnosis
In long-context and agentic production serving, KV-cache growth crowds out batch size just when larger batches are needed to amortize weight reads. Teams that size inference clusters purely on parameter count (`70B * 2 bytes = 140 GB`) omit the KV-cache footprint and hit sudden throughput cliffs once context lengths pass 16K–32K tokens (`waiting_or_movement`).

---

## 3. Verification Target
In `labs/lab06_inference_prefill_decode_roofline.py`, we determinist

## Source: `research/deep-surveys/jax-sharding-and-xprof-bottleneck-diagnosis.md`

# Deep Survey: Compiler Sharding (GSPMD/JAX), Profiling & Closing the MFU Gap

- **Theme Slug:** `jax-sharding-and-xprof-bottleneck-diagnosis`
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Primary Pinned Sources:**
  - `raw-material/extracted/09-jax-stuff.md` (Part 9: How to Parallelize in JAX)
  - `raw-material/extracted/10-profiling.md` (Part 10: How to Profile TPU Programs)
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`
  - `raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Parts 9 & 10)
`raw-material/extracted/09-jax-stuff.md` and `raw-material/extracted/10-profiling.md` bridge theoretical roofline math to real compiled programs on accelerators:

### Declarative vs. Explicit Sharding in JAX
- **GSPMD / `jax.jit` with `NamedSharding` and `PartitionSpec`:** The programmer declares input/output shardings on a logical `Mesh` (e.g., `('data', 'model')`) and lets the XLA compiler propagate intermediate shardings and insert collectives (`AllGather`, `ReduceScatter`, `AllReduce`) automatically.
- **Explicit Escape Hatch (`shard_map`):** When auto-sharding inserts suboptimal collectives, fails to overlap communication, or mis-schedules ring attention / collective matmul, `shard_map` gives the programmer direct per-shard control over exact collective placement and chunking.

### Roofline-Anchored Profiling (XProf & Trace Viewer)
`raw-material/extracted/10-profiling.md` explains why looking at step time or coarse "accelerator utilization %" misleads engineers, and lays out a systematic XProf diagnostic workflow:
1. **MFU (Model FLOPs Utilization):** Ratio of *useful* model FLOPs per step ($6ND_{\text{step}}$) to hardware peak FLOPs over wall-clock step time. Unlike raw duty cycle or GPU-Util %, MFU exposes padding waste, redundant rematerialization, and non-matmul stalls.
2. **Step-Time Breakdown:** Separates device compute time, exposed collective communication time, host-to-device input pipeline stalls, and idle gaps between kernel launches.
3. **HLO Graph & Memory Viewer:** Reveals whether XLA fused elementwise ops into matmuls, whether unexpected reshapes/copies blew up HBM peak memory, and whether collectives actually overlapped with MXU execution on the trace timeline.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Performance attribution theory shows that proxy metrics such as hardware duty cycle or `nvidia-smi` utilization measure only *whether any kernel is resident on the device*, not whether useful arithmetic is progressing near the roofline. A chip spinning on an un-fused cast, memory copy, or busy-wait collective can report >95% utilization while delivering <15% MFU.

### Industrial Lab Signal
- **JAX/XLA Compiler Stack** (`raw-material/extracted/09-jax-stuff.md`, `10-profiling.md`): Achieves high productivity via declarative GSPMD sharding while relying on XProf HLO/trace inspection and `shard_map` to fix compiler-inserted communication bubbles.
- **DeepSeek-V3 Custom PTX Stack** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Demonstrates the opposite extreme—bypassing standard compiler abstractions with hand-tuned warp-specialized PTX kernels (20 SMs dedicated to IB/NVLink routing, dynamic 4 KB chunking to avoid L2 cache thrashing) to squeeze ~180K H800 GPU-hours per trillion tokens.

### Industry Production Reality & Gap Diagnosis
Production ML teams routinely monitor dashboard proxies (GPU-Util %, step latency without FLOP baselines, or micro-benchmark GEMM TFLOP/s) that look healthy while real end-to-end MFU languishes at 20–30% due to dataloader starvation, un-overlapped AllReduces, or silent compiler copies. This is a classic **`incentive_or_proxy_gap`**: optimizing an easy proxy metric hides the true roofline gap until step-level MFU and trace-level attribution are measured directly.

---

## 3. Verification Target
In `labs/lab08_jax_sharding_and_xprof_bottleneck_diagnosis.py`, we deterministically simulate a training step's XProf trace decomposition (useful MXU math, rematerialization overhead, exposed collective stall, host input stall, and unfused VPU elementwise overhead), contrasting misleading "device-active %" against true **MFU** before and after three targeted compiler/profiling fixes.

## Source: `research/deep-surveys/roofline-arithmetic-intensity.md`

# Deep Survey: Rooflines, Critical Batch Size & Hardware Utilization

- **Theme Slug:** `roofline-arithmetic-intensity`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/01-roofline.md` (Part 1: All About Rooflines)
  - `raw-material/extracted/02-tpus.md` (Part 2: How to Think About TPUs)
  - `raw-material/extracted/11-gpus.md` (Part 11: How to Think About GPUs)
  - `raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`
  - `raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 1)
Every accelerator operation moves bytes between memory (HBM or interconnect) and compute units (TPU MXU / VPU or GPU Tensor Cores / CUDA cores) and performs arithmetic operations (FLOPs). In the idealized overlap model from `raw-material/extracted/01-roofline.md`, the lower bound on wall-clock execution time is:

$$T_{\text{total}} = \max(T_{\text{math}}, T_{\text{comms}}), \quad T_{\text{math}} = \frac{\text{FLOPs}}{C_{\text{peak}}}, \quad T_{\text{comms}} = \frac{\text{Bytes}}{W_{\text{bw}}}$$

An operation is **compute-bound** when $T_{\text{math}} > T_{\text{comms}}$, which holds if and only if its **arithmetic intensity** $\alpha = \text{FLOPs} / \text{Bytes}$ exceeds the hardware's **critical arithmetic intensity** (the roofline ridge point):

$$\alpha^* = \frac{C_{\text{peak}}}{W_{\text{bw}}}$$

### Matrix Multiplication and Critical Batch Size
Consider multiplying activations $X \in \text{bf16}[B, D]$ by weights $W \in \text{bf16}[D, F]$ (`raw-material/extracted/01-roofline.md`, `07-inference.md`):
- **FLOPs:** $2 B D F$
- **Bytes moved (BF16 = 2 bytes/element):** $2(BD + DF + BF)$
- When $B \ll D, F$ (the regime of small-batch training or autoregressive inference), reading the weight matrix $2DF$ dominates memory traffic, so:

$$\alpha \approx \frac{2 B D F}{2 D F} = B \quad \text{(FLOPs/byte in BF16)}$$

Thus, in BF16, **arithmetic intensity equals batch size $B$**, and the hardware stays compute-bound only when $B \ge \alpha^*$. For lower-precision weights (e.g., FP8 = 1 byte/element, FP4 = 0.5 bytes/element), bytes per weight drop by 2x or 4x, which doubles or quadruples arithmetic intensity for the same batch size—*unless* hardware peak FLOP/s also doubles or quadruples at that precision!

### Elementwise Operations and VPU Limits
As `raw-material/extracted/01-roofline.md` notes, elementwise ops (LayerNorm, RMSNorm, GeLU/SwiGLU, softmax, residual adds) perform $O(1)$ FLOPs per byte moved and execute on the Vector Processing Unit (VPU) rather than the Matrix Multiply Unit (MXU). Even with lower VPU peak FLOPs (e.g., ~7 TFLOP/s per TPU v5p core, critical intensity ~3 FLOPs/byte), elementwise ops remain stubbornly memory-bandwidth-bound unless fused into adjacent memory passes.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Roofline theory proves a hard physical bound: no kernel optimization can exceed $\min(C_{\text{peak}}, \alpha \cdot W_{\text{bw}})$. Precision-aware scaling theory (`raw-material/frontier-sources/05-kumar-scaling-laws-for-precision-iclr-2025.md`) further shows that reducing precision changes *both* statistical efficiency (effective parameter count) and hardware byte movement, coupling ML scaling laws directly to roofline knees.

### Industrial Lab Signal
2025–2026 flagship accelerators scaled compute faster than HBM3e bandwidth, pushing $\alpha^*$ sharply upward:
- **Google TPU v7 (Ironwood)** (`raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`): 2,307 BF16 TFLOP/s and 4,614 FP8 TFLOP/s over 7.37 TB/s HBM3e gives $\alpha^*_{\text{BF16}} \approx 313$ FLOPs/byte and $\alpha^*_{\text{FP8}} \approx 626$ FLOPs/byte.
- **NVIDIA GB200 (Blackwell)** (`raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`): 2,500 BF16 / 5,000 FP8 / 10,000 FP4 dense TFLOP/s over 8.0 TB/s HBM3e gives $\alpha^*_{\text{BF16}} = 312.5$, $\alpha^*_{\text{FP8}} = 625$, and $\alpha^*_{\text{FP4}} = 1,250$ FLOPs/byte.

Notice the invariant: going from BF16 to FP8 (or FP4) halves (or quarters) weight bytes, *and* doubles (or quadruples) dense Tensor Core FLOP/s—meaning the **critical batch size $B^*$ in tokens stays roughly ~312–313 tokens** on both Ironwood and GB200 when both weights and compute move to lower precision, whereas *weight-only* quantization (e.g., W4A16) shrinks bytes 

## Source: `research/deep-surveys/serving-latency-throughput-disaggregation.md`

# Deep Survey: Serving Pareto Frontier — TTFT/TPOT Goodput & Prefill-Decode Disaggregation

- **Theme Slug:** `serving-latency-throughput-disaggregation`
- **Fundamental Limit:** `feedback_or_delay`
- **Primary Pinned Sources:**
  - `raw-material/extracted/08-applied-inference.md` (Part 8: Serving LLaMA 3 on TPUs)
  - `raw-material/extracted/07-inference.md` (Part 7: All About Inference)
  - `raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 8)
`raw-material/extracted/08-applied-inference.md` maps the fundamental **latency-versus-throughput Pareto frontier** when serving LLaMA 3 on TPUs:

- **Per-user latency (TPOT — Time Per Output Token, or its inverse: tokens/sec/user)** is minimized at small batch size $B=1$ and higher Tensor Parallelism $Y$ (which multiplies aggregate HBM bandwidth by $Y$ to stream weights faster, until AllReduce latency overtakes HBM read time).
- **Cost efficiency (Throughput per chip — total tokens/sec/chip)** is maximized at large batch size $B \ge B^*$ and minimal Tensor Parallelism (just enough chips to fit weights + KV cache), because larger batches amortize weight reads and avoid TP communication overhead.
- **Two Separate User SLAs:** Interactive LLM applications enforce *both* **TTFT** (Time to First Token, governed by compute-bound prefill) and **TPOT** (Time Per Output Token, governed by bandwidth-bound decode).

### Why Collocating Prefill and Decode Breaks Tail Latency
When a single accelerator pool runs both prefill and decode:
1. A single long prompt (e.g., 8K tokens) entering prefill occupies the compute units for hundreds of milliseconds, **stalling every active decode request** on that chip and blowing their TPOT SLA.
2. Prefill wants high compute utilization (low TP, high batching), while decode wants high HBM bandwidth per token (higher TP or large EP, tight step time). Forcing both into one shared parallelism layout leaves one phase severely suboptimal.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
DistServe (Zhong et al., OSDI 2024, `raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`) replaces raw throughput with **goodput**—the maximum request rate where >90% of requests simultaneously satisfy *both* TTFT and TPOT SLAs. By disaggregating prefill and decode onto separate GPU pools with phase-specific parallelism and transferring KV caches over high-speed interconnect, DistServe serves up to **7.4x more requests** or achieves **12.6x tighter SLOs** than collocated serving baselines.

### Industrial Lab Signal
- **Mooncake** (`raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`): Extends disaggregation into a **KVCache-centric architecture** that pools underutilized cluster CPU DRAM and SSDs as a shared KV tier, eliminating redundant prefill compute on multi-turn agentic prompts and shared system prefixes.
- **DeepSeek-V3 Production Serving** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Explicitly splits H800 clusters into minimum **4-node (32-GPU) prefill units** and **40-node (320-GPU) decode units** so decode can host one routed expert per GPU and keep per-token latency low while prefill saturates Tensor Cores.

### Industry Production Reality & Gap Diagnosis
Production serving teams optimizing average tokens/sec often ship collocated systems that hit 60% average GPU utilization while p99 TTFT spikes past 4 seconds and decode stutters (`feedback_or_delay`). Yet naive disaggregation also has a real failure mode: if the prompt-to-output token ratio shifts sharply (e.g., bursty RAG vs. long chain-of-thought reasoning), a static prefill/decode chip split strands one pool idle while the other queues up, requiring elastic pool rebalancing and fast KV transfer links.

---

## 3. Verification Target
In `labs/lab07_serving_latency_throughput_disaggregation.py`, we deterministically simulate a mixed-prompt serving stream comparing **collocated** vs. **disaggregated** prefill/decode pools under strict TTFT (<=500 ms) and TPOT (<=50 ms) SLAs, quantifying both raw throughput and SLA-compliant **goodput** across varying prefill/decode pool splits.

## Source: `research/deep-surveys/sharded-matmul-and-collectives.md`

# Deep Survey: Sharded Matrix Multiplications, Collective Communication & Overlapping

- **Theme Slug:** `sharded-matmul-and-collectives`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/03-sharding.md` (Part 3: Sharded Matrices and How to Multiply Them)
  - `raw-material/extracted/09-jax-stuff.md` (Part 9: How to Parallelize in JAX)
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`
  - `raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 3)
`raw-material/extracted/03-sharding.md` formalizes distributed linear algebra with Einstein-style named-axis sharding notation: a tensor $A[I_X, J_Y]$ has dimension $I$ sharded across mesh axis $X$ and dimension $J$ sharded across mesh axis $Y$. Multiplying $A[I, J] \cdot B[J, K] \to C[I, K]$ falls into four canonical sharding cases:

1. **Neither contracting dimension ($J$) sharded ($A[I_X, J] \cdot B[J, K_Y] \to C[I_X, K_Y]$):**
   - Zero communication required! Each chip multiplies its local slice independently.
2. **One input sharded on the contracting dimension ($A[I, J_X] \cdot B[J, K]$ or $A[I_X, J] \cdot B[J_Y, K]$):**
   - Must `AllGather` the sharded input along the contracting axis so both operands align on $J$, then multiply locally.
3. **Both inputs sharded on the same contracting axis ($A[I, J_X] \cdot B[J_X, K] \to C[I, K]\{\text{U}_X\}$):**
   - Each chip computes a partial sum locally (`U_X` = unreduced along $X$). Obtaining the true output requires either `AllReduce` (if $C$ is replicated) or `ReduceScatter` (if $C$ is sharded on $I$ or $K$, costing **half** the communication of `AllReduce`).
4. **Both inputs sharded on different mesh axes ($A[I, J_X] \cdot B[J_Y, K]$):**
   - Requires resharding via `AllGather` or `AllToAll` before contraction.

### Megatron MLP Pairing & Collective-Compute Overlap
In a Transformer MLP (`X[B, D] -> W_in[D, F] -> W_out[F, D]`), Megatron-style Tensor Parallelism pairs `W_in[D, F_Y]` (column-sharded, Case 1: no comms) with `W_out[F_Y, D]` (row-sharded, Case 3: one `AllReduce` or `ReduceScatter` at the end), cutting communication to a single collective per two-layer MLP block.

Even more critically, `raw-material/extracted/03-sharding.md` distinguishes **exposed** vs. **overlapped** communication:
- Without overlap: $T_{\text{step}} = T_{\text{math}} + T_{\text{comms}}$.
- With chunked/asynchronous overlap (e.g., overlapping weight `AllGather` for layer $l+1$ with compute for layer $l$, or collective matmul): $T_{\text{step}} = \max(T_{\text{math}}, T_{\text{comms}})$.
When $T_{\text{math}} = T_{\text{comms}}$, perfect overlap doubles effective throughput (from 50% to 100% of peak)!

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Communication-avoiding matmul theory shows that `ReduceScatter` + `AllGather` (equivalent to `AllReduce`) achieves the bandwidth lower bound on rings, and that pairing column-parallel and row-parallel layers eliminates intermediate synchronizations. However, any contraction across a sharded reduction axis must pay at least one synchronization barrier unless micro-batches or chunks are pipelined.

### Industrial Lab Signal
- **DeepSeek-V3 DualPipe & PTX Overlap** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Splits each Transformer step into fine-grained chunks (attention, All-to-All dispatch, MLP, All-to-All combine, with backward split into activation-grad and weight-grad) and runs bidirectional micro-batches so communication runs concurrently on 20 dedicated warp-specialized SMs while the remaining SMs execute Tensor Core GEMMs—achieving near-zero exposed cross-node communication.
- **JAX / XLA Collective Matmul** (`raw-material/extracted/03-sharding.md`, `09-jax-stuff.md`): Splits a sharded matmul into $N$ ring steps so step $k$ computes on shard $k$ while ICI asynchronously shifts shard $k+1$, hiding `AllGather`/`ReduceScatter` latency inside the matmul itself.

### Industry Production Reality & Gap Diagnosis
In production training (`raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`), default PyTorch/JAX execution often serializes collectives or stalls on small message latency when overlap chunks are too fine or too coarse. The gap between roofline theory ($\max$) and un-overlapped practice ($+$) directly wastes up to half of cluster compute waiting on wire mov

## Source: `research/deep-surveys/tpu-gpu-interconnect-topology.md`

# Deep Survey: TPU Torus vs. GPU NVLink/InfiniBand Topology & Collectives

- **Theme Slug:** `tpu-gpu-interconnect-topology`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/02-tpus.md` (Part 2: How to Think About TPUs)
  - `raw-material/extracted/11-gpus.md` (Part 11: How to Think About GPUs)
  - `raw-material/extracted/03-sharding.md` (Part 3: Sharded Matrices and How to Multiply Them)
  - `raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`
  - `raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Parts 2 & 11)
When a model outgrows one chip's HBM capacity or compute budget, communication bandwidth between chips replaces HBM bandwidth as the active roofline. `raw-material/extracted/02-tpus.md` and `raw-material/extracted/11-gpus.md` contrast the two dominant datacenter interconnect architectures:

1. **TPU Direct-Connected Torus (ICI):**
   - Each TPU chip connects directly to its nearest neighbors along 2D (`v5e`, `v6e`) or 3D (`v4`, `v5p`, `v7 Ironwood`) torus axes via dedicated Inter-Chip Interconnect (ICI) links, with Optical Circuit Switches (OCS) reconfiguring large pods.
   - Because there are no electrical packet switches between chips, every chip has uniform bidirectional link bandwidth to its neighbors, and pods scale smoothly to thousands of chips (up to 9,216 chips on Ironwood).
   - **Tradeoff:** Point-to-point latency grows with hop count (torus diameter), and global collectives must traverse rings along mesh axes.
2. **GPU Hierarchical Two-Tier Network (NVLink + InfiniBand/Ethernet):**
   - Inside a scale-up domain (historically 8 GPUs per HGX node; now 72 GPUs in GB200 NVL72), GPUs connect all-to-all through high-bandwidth NVSwitch fabrics (e.g., 450 GB/s unidirectional on H100, 900 GB/s unidirectional / 1.8 TB/s bidirectional on GB200 NVLink 5.0).
   - Across nodes (scale-out), traffic drops onto InfiniBand or RoCE NICs (e.g., 50 GB/s per GPU on H800/H100 class clusters), creating a sharp **3x to 9x bandwidth cliff** at the node boundary.

### Collective Cost Scaling
For a tensor of size $B$ bytes across $N$ devices on a ring/torus with unidirectional link bandwidth $W_{\text{link}}$ per axis (`raw-material/extracted/03-sharding.md`):
- **AllGather / ReduceScatter (1D ring):** $T \approx \frac{B}{W_{\text{link}}} \cdot \frac{N-1}{N} \approx \frac{B}{W_{\text{link}}}$ (bandwidth-bound, independent of $N$ for large $B$, split across $k$ torus axes as $B / (k \cdot W_{\text{link}})$).
- **AllReduce:** Implemented as `ReduceScatter` + `AllGather`, costing $2 \times \frac{B}{W_{\text{link}}}$.
- **AllToAll:** Each chip sends $(N-1)/N$ of its local shard across the network; on a 1D ring of $N$ chips, bisection bandwidth limits time to $T \approx \frac{B \cdot N}{4 W_{\text{link}}}$ (scaling linearly with $N$ on a 1D ring, vs. constant per-GPU bandwidth inside a switched NVLink domain!).

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Network bisection bandwidth and diameter establish strict lower bounds on collective time. A switched all-to-all fabric (NVSwitch) avoids the $O(N)$ ring-bisection penalty of All-to-All traffic inside its domain, whereas a 3D torus scales total bisection bandwidth as $O(N^{2/3})$ across thousands of chips without expensive multi-tier electrical switches.

### Industrial Lab Signal
- **NVIDIA GB200 NVL72** (`raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`) pushes the flat switched NVLink 5.0 domain from 8 GPUs to **72 GPUs** (130 TB/s aggregate NVLink bandwidth, 1.8 TB/s bidirectional per chip), dramatically expanding the domain where high-frequency Tensor Parallelism and MoE Expert Parallelism avoid the InfiniBand cliff.
- **Google TPU v7 (Ironwood)** (`raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`) provides **9.6 Tb/s** ICI bandwidth per chip across up to **9,216 chips** (42.5 FP8 ExaFLOPS).
- **DeepSeek-V3** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`) explicitly co-designed its MoE router to respect the H800 topology cliff (160 GB/s NVLink vs. 50 GB/s IB = 3.2x ratio) by capping each token to at most **4 nodes**, ensuring intra-node NVLink absorbs the majority of expert dispatch traffic.

### Indus

## Source: `research/deep-surveys/transformer-flops-memory-accounting.md`

# Deep Survey: Transformer FLOPs, Activation Memory & Precision Scaling Laws

- **Theme Slug:** `transformer-flops-memory-accounting`
- **Fundamental Limit:** `information`
- **Primary Pinned Sources:**
  - `raw-material/extracted/04-transformers.md` (Part 4: All the Transformer Math You Need to Know)
  - `raw-material/extracted/06-applied-training.md` (Part 6: Training LLaMA 3 on TPUs)
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`
  - `raw-material/frontier-sources/05-kumar-scaling-laws-for-precision-iclr-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 4)
`raw-material/extracted/04-transformers.md` derives exact parameter, FLOP, and memory accounting for a decoder-only Transformer with $L$ layers, model dimension $D$, MLP hidden dimension $F$, $n_q$ query heads, $n_{kv}$ KV heads (GQA), head dimension $d_h$, and sequence length $S$:

### The $2ND$ / $6ND$ Law and the Quadratic Attention Term
- Every parameter in a linear projection participates in $2$ FLOPs per token in the forward pass ($y = xW$) and $4$ FLOPs per token in the backward pass ($2$ for activation gradient $\partial L / \partial x$, $2$ for weight gradient $\partial L / \partial W$), yielding **$2ND$ forward FLOPs** and **$6ND$ training FLOPs** for $N$ non-embedding parameters over $D$ tokens.
- Self-attention adds a sequence-length-dependent term: $4 L S D$ FLOPs per token in forward (and $12 L S D$ in training, or half with causal masking), which is negligible at short context ($S \ll D$) but dominates total compute once $S$ reaches tens of thousands of tokens.

### Training State Memory vs. Activation Memory
- **Model & Optimizer State (mixed-precision AdamW):** Weights in BF16 (2 B) + master weights in FP32 (4 B) + gradients in BF16/FP32 (2–4 B) + Adam first and second moments $m, v$ in FP32 (8 B) = **16–18 bytes per parameter** (e.g., a 70B model requires ~1.1–1.26 TB just to hold weights and optimizer state before a single activation is stored).
- **Activation Memory:** Scales with $B \cdot S \cdot L \cdot D$. Without activation checkpointing (rematerialization), activations easily exceed weight memory at large batch sizes or long contexts; checkpointing trades ~33% extra forward compute (recomputing activations during backward, turning $6ND$ into ~$8ND$) to slash activation HBM footprint.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Kumar et al. (*Scaling Laws for Precision*, ICLR 2025, `raw-material/frontier-sources/05-kumar-scaling-laws-for-precision-iclr-2025.md`, fitted over 465+ pretraining runs) prove that numeric precision $P$ enters scaling laws via an **effective parameter count** $N_{\text{eff}}(N, P) = N(1 - e^{-P/\gamma})$ whose gains flatten around 6–7 bits. Crucially, they uncover the **overtraining quantization trap**: as models are trained far past Chinchilla ($D/N \approx 20$) to $D/N \approx 1000\text{–}2000$ (like Llama-3-8B or Gemma-2), each weight packs more learned information per bit. Applying fixed low-bit post-training quantization (PTQ) to heavily overtrained models causes degradation to *grow* with $D/N$, eventually making additional pretraining tokens actively harmful after quantization.

### Industrial Lab Signal
DeepSeek-V3 (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`) demonstrated that training in FP8 at 671B scale (14.8T tokens) succeeds within **<0.25% relative loss** of BF16 *only* when quantization preserves local dynamic range and accumulation precision:
- **1x128 tile-wise activation scaling** and **128x128 block-wise weight scaling** prevent rare activation outliers from crushing the dynamic range of an entire tensor.
- **Periodic CUDA-core FP32 accumulation promotion** every 128 elements overcomes Hopper's 14-bit internal FP8 Tensor Core accumulation truncation (which otherwise reaches ~2% error at $K=4096$).

### Industry Production Reality & Gap Diagnosis
Production teams treat quantization as a free memory/FLOP multiplier, applying naive 4-bit PTQ to overtrained small models or per-tensor FP8 to pretraining runs. The underlying limit is **information**: finite bits per weight hold finite representational capacity (`information`), so shrinking bit-width without matching block granularity, high-precision accumulation, or parameter count expansion destroys signal.

---

## 3. Verification Target
In `labs/lab04_transformer_flops_memory_accounting.py`, we deterministically verify (a) LLaMA-3-70B para
