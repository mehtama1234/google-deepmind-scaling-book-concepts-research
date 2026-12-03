# google-deepmind-scaling-book-concepts-research — Why can a faster chip run a model no faster than an older one?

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

Notice the invariant: going from BF16 to FP8 (or FP4) halves (or quarters) weight bytes, *and* doubles (or quadruples) dense Tensor Core FLOP/s—meaning the **critical batch size $B^*$ in tokens stays roughly ~312–313 tokens** on both Ironwood and GB200 when both weights and compute move to lower precision, whereas *weight-only* quantization (e.g., W4A16) shrinks bytes without raising compute rate and genuinely cuts $B^*$!

### Industry Production Reality & Gap Diagnosis
Production teams routinely purchase next-generation accelerators based on advertised sparse FP4/FP8 PFLOPS, then observe <25% utilization on small-batch inference or unfused attention/norm kernels. The gap is structural: peak compute grows much faster than HBM pin bandwidth, so any workload operating left of the roofline knee ($\alpha < \alpha^*$) is strictly paying for idle multipliers waiting on HBM data movement (`waiting_or_movement`).

---

## 3. Verification Target
In `labs/lab01_roofline_arithmetic_intensity.py`, we deterministically verify the exact roofline curves, critical arithmetic intensities $\alpha^*$, and critical batch sizes $B^*$ across TPU v5p, TPU v7 Ironwood, and NVIDIA GB200 in BF16, FP8, and FP4, including the distinction between symmetric low-precision (FP8/FP4 compute) vs. weight-only quantization (W4A16).

---

# Why can a faster chip run a model no faster than an older one?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** kitchen, pantry, orders, trips, wait

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a chip with twice the math speed finish a small job in the exact same time as an older chip?

A fast kitchen still finishes slowly when cooks spend most of their time making trips to the pantry. If you bundle many orders together, each trip feeds many meals and the wait disappears. When the group of orders stays too small, however, extra cooking speed sits idle because pantry delivery sets the pace.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Compute the roofline ratio (peak math rate divided by memory bandwidth) to size the batch or shrink weight bytes per reuse before upgrading compute silicon.
2. **Why it helps:** Bundling more tokens per weight load or halving weight bytes per parameter raises the arithmetic work performed per byte fetched from memory until the math units stay continuously fed.
3. **Why that matters:** It removes idle compute cycles spent stalling on HBM data transfers, directly addressing the physical movement ceiling between memory and math units.
4. **Simple picture:** Two chefs who can chop twice as fast still serve dinner at the same speed if a single narrow doorway lets only one ingredient crate in per minute.
5. **What would disprove it:** If doubling batch size from 16 to 64 tokens while keeping model weights fixed on HBM fails to reduce per-token latency by roughly 3-4x in the memory-bound regime, then HBM byte movement was not the active bottleneck.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A bakery oven can bake 200 loaves per hour, but the baker walks to the flour shed one cup at a time for each single loaf order.
- **Where the analogy breaks:** In real chips, fetching weights and running matrix math can overlap concurrently in pipelines, and lowering numeric precision can change both the delivery rate and the oven speed at once.
- **Boundary / counterexample:** The idealized roofline assumes perfect overlap between memory transfers and math; small unaligned tiles, cache misses, or host dispatch latency can slow execution below both ceilings.
- **Transfer puzzle:** A warehouse upgrades its packing robots to tape boxes twice as fast, yet daily shipments stay flat because one conveyor belt feeds items from storage. *Predict whether buying even faster robots will raise shipments, and name what must change before robot speed matters.*
  - *Strong answer:* Predicts zero shipment gain from faster robots because the conveyor belt sets the ceiling, and specifies either widening the belt or batching more items per conveyor cycle.
  - *Common misconception:* Assumes faster robots will still shave time off every box and therefore noticeably increase daily output.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Arithmetic Intensity** (math work done per byte carried from the pantry), **Critical Batch Size** (the smallest bundle of orders that eliminates pantry wait), **Roofline Model** (the ceiling set by the slower of pantry delivery and kitchen speed), **Weight-Only Quantization (W4A16)** (packing pantry crates tighter without speeding up the oven so wait drops)
- **Source:** `research/deep-surveys/roofline-arithmetic-intensity.md` (SHA-256: `b67a37d686fc609e…`)
- **What proof does not establish:** Roofline bounds establish an upper speed limit and do not guarantee that a given compiler or kernel achieves 100% overlap.
