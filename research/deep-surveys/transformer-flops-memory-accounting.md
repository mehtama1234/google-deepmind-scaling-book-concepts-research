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
In `labs/lab04_transformer_flops_memory_accounting.py`, we deterministically verify (a) LLaMA-3-70B parameter/FLOP/memory accounting ($6ND$ vs. $O(S^2)$ attention crossover), and (b) Kumar et al.'s effective parameter count $N_{\text{eff}}(N, P)$ and overtraining PTQ degradation curve across $D/N \in [20, 2000]$.
