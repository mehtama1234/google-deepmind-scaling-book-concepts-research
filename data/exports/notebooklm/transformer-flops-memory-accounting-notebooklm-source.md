# google-deepmind-scaling-book-concepts-research — Why can training a small model longer make shrinking its numbers fail?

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

---

# Why can training a small model longer make shrinking its numbers fail?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notebook, notes, pages, rounding, blur

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does training a compact model on far more text make rounding its saved weights to four bits hurt quality more?

A small notebook packed with dense notes uses every bit of space on its pages. Heavy rounding after writing turns tight handwriting into blur, erasing details that a half-empty notebook could spare. When you use wider pages or adjust scale block by block during writing, however, rounding keeps the notes readable.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** Account for numeric precision directly inside scaling budgets via effective parameter count and fine-grained block scaling with high-precision accumulation (e.g., 1x128/128x128 FP8 with FP32 promotion) instead of naive post-training rounding.
2. **Why it helps:** Fine-grained block scales prevent rare large activations from compressing the dynamic range of neighboring values, and high-precision accumulation stops rounding drift across long dot products.
3. **Why that matters:** It preserves representational capacity per bit, avoiding information loss when weights are heavily saturated by overtraining.
4. **Simple picture:** Compressing a nearly blank photo to a tiny JPEG barely changes it, but compressing a dense map filled with tiny street names smears the labels into unreadable gray.
5. **What would disprove it:** If post-training 4-bit quantization produces identical perplexity loss on a model trained at D/N = 2000 as on the same architecture trained at D/N = 20, then weight information saturation from overtraining is not driving quantization degradation.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A pocket dictionary crammed with tiny abbreviations becomes unreadable if photocopied at low resolution, whereas a large-print book survives the same copy.
- **Where the analogy breaks:** During low-precision training (unlike post-hoc photocopying), gradient updates adapt weights around the quantization grid, so training a slightly larger model natively in FP8 can beat a smaller BF16 model at the same compute.
- **Boundary / counterexample:** Kumar et al.'s fitted constants depend on architecture and tokenizer and were validated up to 1.7B parameters; exact crossover points shift with block-wise FP formats and MoE sparsity.
- **Transfer puzzle:** An audio engineer packs 20 layered instruments into one narrow frequency band, then exports the track at an ultra-low MP3 bitrate. *Predict why adding even more musical detail before export makes the low-bitrate file sound muddier, and name two fixes.*
  - *Strong answer:* Predicts muddier audio because denser signal exceeds the bitrate's information capacity and suffers quantization distortion; proposes either raising bitrate/band capacity or mixing directly with the target encoder in the loop.
  - *Common misconception:* Assumes higher-quality studio input always yields strictly better output after fixed lossy compression.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **6ND Training FLOPs** (six multiply-add operations per saved number per training word), **Effective Parameter Count (N_eff)** (how much usable notebook capacity remains after rounding pages), **Overtraining Ratio (D/N)** (how densely training notes are crammed into each notebook page), **Block-Wise FP8 + FP32 Promotion** (setting a local ruler per small patch and tallying sums in full precision)
- **Source:** `research/deep-surveys/transformer-flops-memory-accounting.md` (SHA-256: `07166493e0b90599…`)
- **What proof does not establish:** Matches within 0.25% loss in FP8 on DeepSeek-V3 do not prove that 4-bit full pretraining matches BF16 at frontier token ratios without new microscaling hardware.
