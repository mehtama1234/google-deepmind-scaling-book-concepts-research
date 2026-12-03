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
