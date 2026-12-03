# Hugging Face Ultra-Scale Playbook: 512-GPU Empirical Distributed Training Findings (2025)

- **Primary URL:** https://huggingface.co/spaces/nanotron/ultrascale-playbook
- **Publication Date:** February 19, 2025
- **Lens:** Industrial Lab & Empirical Production Systems

## Verified Key Findings
- **Empirical Scale:** Over **4,100 distributed training experiments** (over 16,000 including test runs) on up to **512 GPUs** scanning 5D parallelism layouts (Data Parallelism, ZeRO/FSDP, Tensor Parallelism, Pipeline Parallelism, Context Parallelism) across multiple model sizes.
- **No Single Universal Parallelism Recipe:** Optimal MFU (Model FLOPs Utilization) depends tightly on hardware interconnect hierarchy (intra-node NVLink vs inter-node InfiniBand/EFA), model hidden dimension, sequence length, and global batch size.
- **Data Parallelism vs. Gradient Accumulation:** For a fixed global batch size, practitioners maximize data-parallel replicas before adding sequential gradient accumulation steps, because DP runs in parallel whereas gradient accumulation extends wall-clock step time sequentially.
- **Boundary Constraints Across Parallelism Axes:**
  - **Tensor Parallelism (TP):** Scales cleanly only inside a high-bandwidth intra-node NVLink domain (typically TP <= 8 on Hopper-class nodes); crossing inter-node links exposes AllReduce latency on every layer.
  - **ZeRO-3 / FSDP:** Overlaps weight AllGather and gradient ReduceScatter cleanly when per-device batch tokens exceed the communication roofline, but loses efficiency at very small micro-batches or high cross-node latency.
  - **Pipeline Parallelism (PP):** Requires careful micro-batch scheduling (1F1B, interleaved 1F1B) to shrink pipeline bubble fractions `(p - 1) / (p - 1 + m)` without exploding activation memory.
