# google-deepmind-scaling-book-concepts-research — Collection: analysis

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 1

## Source: `analysis/survey/themes-and-3-lens-survey.md`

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

### Theme 2: TPU Torus vs. GPU NVLink/InfiniBand Topol
