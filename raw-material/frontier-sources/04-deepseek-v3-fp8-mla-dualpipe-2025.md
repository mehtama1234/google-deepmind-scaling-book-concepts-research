# DeepSeek-V3 Technical Report: FP8 Training, MLA KV-Cache Compression, and DualPipe Co-Design (2024–2025)

- **Primary URL:** https://arxiv.org/html/2412.19437v1 (arXiv:2412.19437)
- **Publication Date:** December 2024 (v2 February 2025)
- **Lens:** Industrial Lab & Full-Stack Hardware Co-Design

## Verified Key Facts & Recipes
- **Model & Training Cost:**
  - **671B total parameters, 37B active parameters per token** (61 Transformer layers, 256 routed experts + 1 shared expert, 8 active routed experts per token, node-limited routing capped at 4 nodes).
  - Full training on **14.8T tokens** required **2.788M H800 GPU-hours** total: 2.664M GPU-hours pretraining (~180K H800 GPU-hours per trillion tokens on 2,048 H800s), 119K GPU-hours context extension, and 5K GPU-hours post-training.
- **Fine-Grained FP8 Mixed-Precision Training:**
  - Standard per-tensor FP8 clips activation outliers, and Hopper's internal FP8 Tensor Core accumulation (~14-bit mantissa precision) introduces up to ~2% error at large K dimensions.
  - DeepSeek-V3 uses **online tile-wise (1x128) activation scaling**, **block-wise (128x128) weight scaling**, and **periodic promotion to CUDA-core FP32 accumulators every 128 elements**, achieving **<0.25% relative loss gap** vs BF16 on 16B and 230B ablations.
- **Multi-head Latent Attention (MLA):**
  - Compresses keys and values into a low-rank latent vector (`d_c = 512`), dramatically shrinking per-token KV-cache bytes compared to standard MHA/GQA and directly alleviating the inference memory-bandwidth wall.
- **DualPipe & PTX Communication Overlap:**
  - Bidirectional pipeline schedule overlaps forward and backward attention/MLP compute with cross-node MoE All-to-All dispatch/combine over 50 GB/s InfiniBand and 160 GB/s NVLink, dedicating 20 SMs to custom warp-specialized PTX communication kernels and avoiding tensor parallelism entirely during pretraining.
- **Production Serving Reality:**
  - Sparse 37B active FLOPs still require holding 671B parameters in memory. DeepSeek's disaggregated H800 serving uses a minimum of **4 nodes (32 GPUs) for prefill** and **40 nodes (320 GPUs) for decode** so each GPU hosts one expert without saturating HBM bandwidth.
