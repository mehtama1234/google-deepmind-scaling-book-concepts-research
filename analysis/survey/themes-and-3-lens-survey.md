# Unified 8-Theme & 3-Lens Survey: Google DeepMind's *How to Scale Your Model* ("The Scaling Book")

- **Primary Course Source:** Google DeepMind — *How to Scale Your Model: A Systems View of LLMs on TPUs* (`https://jax-ml.github.io/scaling-book/`, companion repo `https://github.com/jax-ml/scaling-book`, commit `173fb0851d7e`, 13 chapters / 500,798 chars SHA-256 pinned in `raw-material/extracted/index.json`).
- **External Frontier Scan:** 6 primary 2024–2026 sources SHA-256 pinned in `raw-material/frontier-sources/index.json` (TPU v6e/Ironwood, NVIDIA Blackwell GB200 NVL72, Hugging Face Ultra-Scale Playbook, DeepSeek-V3 FP8/MLA/DualPipe, Kumar et al. Scaling Laws for Precision, DistServe/Mooncake disaggregated serving).
- **Standard:** Every theme separates **Course First-Principles Anchor**, **Academia Signal**, **Industrial Lab Signal**, **Industry Production Signal**, **Gap Diagnosis**, and bottoms out in one of the **6 Fundamental Limits**.

---

## Master 8-Theme Map

| # | Wave | Slug | Primary Book Chapters | Fundamental Limit |
|---|------|------|-----------------------|-------------------|
| 1 | Wave 1 | `roofline-arithmetic-intensity` | Part 1 (`01-roofline.md`), Part 2 (`02-tpus.md`), Part 11 (`11-gpus.md`) | `waiting_or_movement` |
| 2 | Wave 1 | `tpu-gpu-interconnect-topology` | Part 2 (`02-tpus.md`), Part 11 (`11-gpus.md`) | `waiting_or_movement` |
| 3 | Wave 1 | `sharded-matmul-and-collectives` | Part 3 (`03-sharding.md`), Part 9 (`09-jax-stuff.md`) | `waiting_or_movement` |
| 4 | Wave 1 | `transformer-flops-memory-accounting` | Part 4 (`04-transformers.md`), Part 6 (`06-applied-training.md`) | `information` |
| 5 | Wave 2 | `distributed-training-parallelism-tradeoffs` | Part 5 (`05-training.md`), Part 6 (`06-applied-training.md`) | `boundary_constraint` |
| 6 | Wave 2 | `inference-prefill-decode-roofline` | Part 7 (`07-inference.md`) | `waiting_or_movement` |
| 7 | Wave 2 | `serving-latency-throughput-disaggregation` | Part 8 (`08-applied-inference.md`), Part 7 (`07-inference.md`) | `feedback_or_delay` |
| 8 | Wave 2 | `jax-sharding-and-xprof-bottleneck-diagnosis` | Part 9 (`09-jax-stuff.md`), Part 10 (`10-profiling.md`) | `incentive_or_proxy_gap` |

---

## Wave 1 (Themes 1–4): Hardware Rooflines, Interconnects, Sharded Matmuls & Transformer Accounting

### Theme 1: Rooflines, Critical Batch Size & Hardware Utilization (`roofline-arithmetic-intensity`)
- **Course / First-Principles Anchor:** `raw-material/extracted/01-roofline.md` derives the roofline model: execution time is $\max(T_{\text{math}}, T_{\text{comms}})$, where compute-bound vs. memory-bandwidth-bound behavior flips at the hardware's **critical arithmetic intensity** $\alpha^* = \text{Peak FLOPs/s} / \text{Memory Bandwidth (bytes/s)}$. For a matrix multiply $\text{bf16}[B, D] \times \text{bf16}[D, F]$, arithmetic intensity scales linearly with batch size $B$ (for $B \ll D, F$), setting a hard critical batch size below which the matrix unit sits idle waiting on HBM.
- **Academia Signal:** Classical roofline modeling (Williams et al.) and precision-aware scaling laws (`raw-material/frontier-sources/05-kumar-scaling-laws-for-precision-iclr-2025.md`) show that changing numeric precision alters both arithmetic throughput and byte traffic simultaneously, shifting the roofline knee.
- **Industrial Lab Signal:** Frontier 2025–2026 accelerators aggressively raised compute faster than HBM bandwidth: TPU v7 Ironwood reaches 4,614 FP8 TFLOP/s (2,307 BF16 TFLOP/s) against 7.37 TB/s HBM3e (`raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`, critical intensity ~626 FP8 / ~313 BF16 FLOPs/byte), while NVIDIA GB200 reaches 10,000 dense FP4 TFLOP/s against 8 TB/s HBM3e (`raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`, critical intensity 1,250 FLOPs/byte).
- **Industry Production Signal:** Teams buying FP8/FP4 hardware expecting proportional end-to-end speedups frequently hit a wall during low-batch serving or small-layer ops (layernorm, softmax, elementwise VPU work), where byte movement dominates and peak TFLOP/s remain unutilized.
- **Gap Diagnosis:** Hardware marketing headlines advertise peak sparse TFLOP/s, whereas real workloads are governed by the ratio of bytes moved to operations performed; raising FLOP/s without proportional HBM bandwidth pushes the critical batch size higher.
- **Fundamental Limit:** `waiting_or_movement`

### Theme 2: TPU Torus vs. GPU NVLink/InfiniBand Topology & Collectives (`tpu-gpu-interconnect-topology`)
- **Course / First-Principles Anchor:** `raw-material/extracted/02-tpus.md` and `raw-material/extracted/11-gpus.md` contrast TPU's direct chip-to-chip 2D/3D torus ICI (with optical circuit switches for large pods, uniform per-hop bandwidth, no switch fabric inside a pod) against GPU clusters' hierarchical two-tier network (high-bandwidth intra-node NVLink switches vs. lower-bandwidth inter-node InfiniBand/Ethernet fat-trees).
- **Academia Signal:** Collective communication lower bounds (ring, reduce-scatter, all-gather, all-to-all) prove that bandwidth-optimal collective time scales with message size divided by bisection/link bandwidth, while latency-bound small messages scale with network diameter (hops).
- **Industrial Lab Signal:** NVIDIA's GB200 NVL72 (`raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`) expands the single flat NVLink 5.0 domain from 8 GPUs (Hopper) to 72 GPUs (130 TB/s aggregate, 1.8 TB/s per GPU), narrowing the traditional TPU-vs-GPU scale-up gap, while Google TPU v7 Ironwood scales to 9,216 chips over 9.6 Tb/s ICI (`raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`).
- **Industry Production Signal:** On standard 8-GPU nodes (H100/H200/H800), crossing the node boundary drops bandwidth by 3–9x (e.g., 160 GB/s NVLink vs. 50 GB/s IB on H800 in `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`), causing catastrophic MFU drops whenever tensor parallelism or ungrouped MoE routing spills across nodes.
- **Gap Diagnosis:** Abstract distributed-training code treats all devices as an undifferentiated pool, ignoring the physical topology cliff between intra-domain links and cross-domain links.
- **Fundamental Limit:** `waiting_or_movement`

### Theme 3: Sharded Matrix Multiplications, Collective Communication & Overlapping (`sharded-matmul-and-collectives`)
- **Course / First-Principles Anchor:** `raw-material/extracted/03-sharding.md` introduces Einstein-style named-axis sharding notation (`A[I_X, J_Y] * B[J_Y, K]`) and derives the exact collective primitive (`AllGather`, `ReduceScatter`, `AllReduce`, `AllToAll`) triggered by each contraction pattern, plus exact byte-cost formulas on 1D/2D/3D meshes.
- **Academia Signal:** Communication-avoiding linear algebra shows that every matrix contraction over a sharded inner dimension requires a reduction across the contracting axis, whereas sharding an outer dimension avoids reduction at the cost of gathering inputs or keeping outputs sharded.
- **Industrial Lab Signal:** DeepSeek-V3 (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`) pairs fine-grained MoE routing with DualPipe and 20-SM warp-specialized PTX kernels to overlap cross-node All-to-All dispatch/combine directly with attention and MLP compute, achieving near-zero exposed communication overhead without using tensor parallelism.
- **Industry Production Signal:** Naive autosharding or sequential collective calls serialize communication behind compute; exposing even a single un-overlapped AllReduce per Transformer layer can consume 25–45% of step time on large clusters.
- **Gap Diagnosis:** Roofline math assumes perfect overlap (`max(T_math, T_comms)`), whereas naive execution suffers additive latency (`T_math + T_comms`) unless collectives are chunked, pipelined, and scheduled asynchronously.
- **Fundamental Limit:** `waiting_or_movement`

### Theme 4: Transformer FLOPs, Activation Memory & Precision Scaling Laws (`transformer-flops-memory-accounting`)
- **Course / First-Principles Anchor:** `raw-material/extracted/04-transformers.md` derives the canonical Transformer accounting equations: $2ND$ forward FLOPs and $6ND$ training FLOPs for dense models, attention's $O(S^2)$ term that overtakes MLP FLOPs at long sequence lengths, optimizer/gradient/weight state memory (typically 12–16 bytes/param in mixed precision), and activation memory scaling with batch, sequence length, and layers.
- **Academia Signal:** Kumar et al. (`raw-material/frontier-sources/05-kumar-scaling-laws-for-precision-iclr-2025.md`, ICLR 2025) formalize precision as an effective parameter count $N_{\text{eff}}(N, P)$ whose gains saturate around 6–7 bits, and prove an overtraining trap: as token-to-parameter ratio $D/N$ grows (e.g., Llama-3-8B at $D/N \approx 2000$), post-training quantization degradation worsens until extra pretraining data becomes actively harmful under fixed low-bit PTQ.
- **Industrial Lab Signal:** DeepSeek-V3 (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`) validates large-scale FP8 training (671B MoE, 14.8T tokens) within <0.25% relative loss of BF16 by using 1x128 activation tiles, 128x128 weight blocks, and periodic CUDA-core FP32 accumulation promotion every 128 elements to defeat Hopper's 14-bit Tensor Core accumulator truncation.
- **Industry Production Signal:** Teams blindly apply 4-bit PTQ to heavily overtrained 7B–8B models or naive per-tensor FP8 training and encounter silent perplexity collapse or divergence at >300B tokens.
- **Gap Diagnosis:** Treating numeric precision as a free post-hoc compression knob ignores that bits carry finite representational information and that overtrained weights saturate their bit capacity.
- **Fundamental Limit:** `information`

---

## Wave 2 (Themes 5–8): Training Parallelism, Inference Mechanics, Disaggregated Serving & Profiling

### Theme 5: 4D/5D Distributed Training: DP, FSDP, Tensor & Pipeline Parallelism (`distributed-training-parallelism-tradeoffs`)
- **Course / First-Principles Anchor:** `raw-material/extracted/05-training.md` and `raw-material/extracted/06-applied-training.md` derive the exact communication rooflines for Pure DP, FSDP (ZeRO-3), Tensor Parallelism (Megatron-style), and Pipeline Parallelism (with bubble fraction $(p-1)/(p-1+m)$), showing how to combine them to train LLaMA 3-70B on TPU v5p without exceeding HBM capacity or falling below the communication roofline.
- **Academia Signal:** Distributed training scaling theory establishes hard feasibility boundaries: per-chip batch size cannot shrink below the FSDP/DP critical token count without becoming comms-bound, TP cannot exceed the ratio of model dimension $d_{\text{model}}$ to hardware comms intensity, and PP cannot shrink micro-batches below the bubble threshold.
- **Industrial Lab Signal:** Hugging Face's *Ultra-Scale Playbook* (`raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`) ran >4,100 empirical experiments on up to 512 GPUs, confirming there is no single universal 5D parallelism recipe: optimal layout shifts sharply with model size, sequence length, global batch size, and intra- vs. inter-node interconnect bandwidth.
- **Industry Production Signal:** Production training runs frequently OOM from un-checkpointed activations or stall at <30% MFU because engineers scale chip count past the global batch size limit (forcing excessive TP across slow links or tiny micro-batches).
- **Gap Diagnosis:** Parallelism axes are coupled through global batch size, HBM capacity, and hardware topology; optimizing any single axis in isolation violates a hard boundary on another axis.
- **Fundamental Limit:** `boundary_constraint`

### Theme 6: Inference Roofline: Prefill vs. Decode, KV-Cache & Batching (`inference-prefill-decode-roofline`)
- **Course / First-Principles Anchor:** `raw-material/extracted/07-inference.md` separates inference into compute-bound **prefill** (processing all prompt tokens in parallel) and memory-bandwidth-bound **decode** (generating one token per step per sequence, where reading model weights and the growing KV cache dominates HBM traffic). It derives how GQA/MQA, quantization (INT8/FP8/INT4), and KV-cache sizing govern maximum batch size and decode arithmetic intensity.
- **Academia Signal:** Attention roofline analysis proves that while MLP arithmetic intensity grows with batch size $B$, standard decode attention arithmetic intensity is fundamentally capped by the number of query heads per KV head (GQA ratio) regardless of batch size or sequence length, because each sequence has its own unique KV cache.
- **Industrial Lab Signal:** DeepSeek-V3's Multi-head Latent Attention (MLA, `d_c = 512`, `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`) compresses KV states into a low-rank latent vector, cutting KV-cache HBM traffic dramatically and allowing much larger decode batches before hitting memory capacity or bandwidth walls.
- **Industry Production Signal:** Long-context and reasoning workloads (16K–128K tokens) blow up KV-cache memory, forcing serving engines to shrink batch size right when larger batches are needed to amortize weight reads—causing a double collapse in tokens/sec/chip.
- **Gap Diagnosis:** Model architectures designed purely for training FLOPs ignore per-token KV-cache bytes, which become the dominant physical movement bottleneck during long-context autoregressive decode.
- **Fundamental Limit:** `waiting_or_movement`

### Theme 7: Serving Pareto Frontier: TTFT/TPOT Goodput & Prefill-Decode Disaggregation (`serving-latency-throughput-disaggregation`)
- **Course / First-Principles Anchor:** `raw-material/extracted/08-applied-inference.md` maps the latency-throughput Pareto frontier for serving LLaMA 3 on TPUs, showing how tensor parallelism lowers step latency (at the cost of AllReduce overhead and lower throughput/chip) while larger batches raise throughput/chip (at the cost of higher per-token latency).
- **Academia Signal:** DistServe (Zhong et al., OSDI 2024, `raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`) reframes serving optimization around **goodput** (request rate simultaneously satisfying both TTFT and TPOT SLOs) rather than raw throughput, proving that collocating prefill and decode creates mutual interference that destroys tail latency.
- **Industrial Lab Signal:** Mooncake (`raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`) and DeepSeek-V3's production cluster (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`, 32-GPU prefill pools + 320-GPU decode pools) disaggregate prefill and decode onto separate hardware pools with phase-specific parallelism and cluster-wide DRAM/SSD KV-cache tiers.
- **Industry Production Signal:** Collocated serving engines (e.g., default vLLM without chunked prefill/disaggregation) suffer p99 TTFT and TPOT spikes under mixed prompt lengths even at 60% average GPU utilization; conversely, naive disaggregation strands capacity when prompt-to-generation ratios shift dynamically.
- **Gap Diagnosis:** Evaluating serving systems on average throughput hides queuing delay and cross-phase interference; separating fast-feedback decode loops from heavy prefill bursts is required to hold both latency SLAs simultaneously.
- **Fundamental Limit:** `feedback_or_delay`

### Theme 8: Compiler Sharding (GSPMD/JAX), Profiling & Closing the MFU Gap (`jax-sharding-and-xprof-bottleneck-diagnosis`)
- **Course / First-Principles Anchor:** `raw-material/extracted/09-jax-stuff.md` and `raw-material/extracted/10-profiling.md` walk through JAX's `Mesh`, `NamedSharding`, `shard_map`, and XLA/GSPMD auto-sharding, followed by XProf / Trace Viewer profiling (step-time breakdown, HLO memory viewer, roofline analyzer, MXU utilization, host-to-device input stalls, and un-overlapped collectives).
- **Academia Signal:** Roofline-guided performance attribution separates true hardware limits from software/compiler overhead (host-bound dispatch, memory fragmentation, suboptimal fusion, redundant rematerialization, or missing collective-compute overlap).
- **Industrial Lab Signal:** DeepSeek-V3 (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`) bypassed standard compiler abstractions with custom warp-specialized PTX kernels and manual SM partitioning (20 SMs for comms) to close the gap between theoretical roofline and achieved throughput, whereas Google's JAX/XLA stack (`09-jax-stuff.md`, `10-profiling.md`) pushes compiler-managed auto-sharding plus explicit `shard_map` escapes for critical collectives.
- **Industry Production Signal:** Teams routinely optimize proxy metrics (e.g., step count, raw GPU utilization `%`, or micro-benchmark kernel TFLOP/s) that look healthy while real MFU sits at 20–30% due to input-pipeline stalls, un-fused casts, padding waste, or communication bubbles.
- **Gap Diagnosis:** Coarse utilization proxies (`nvidia-smi` GPU-Util or wall-clock step time without FLOP accounting) mask whether silicon is doing useful matrix math or spinning on memory/comms stalls; only roofline-anchored profiling closes the gap.
- **Fundamental Limit:** `incentive_or_proxy_gap`
