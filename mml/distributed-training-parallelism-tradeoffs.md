# Why can copying a winning cluster layout still crash or crawl?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** desks, folders, handoffs, idle, limits

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does a team layout that ran smoothly on one cluster crash out of memory or stall on another?

Splitting work across desks saves space in each worker's folders, yet adds handoffs between them. Push one way of splitting too far and workers sit idle waiting on messages or run past desk limits. When you balance all splits inside every room limit together, however, the whole floor stays busy.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Solve the coupled feasibility inequalities across Data, Fully-Sharded Data, Tensor, and Pipeline parallelism simultaneously instead of tuning one axis in isolation.
2. **Why it helps:** Sizing FSDP above the per-chip token roofline, capping TP inside fast intra-node links, and giving PP enough micro-batches keeps HBM usage under capacity while preventing any single collective from exceeding layer compute.
3. **Why that matters:** It places the training layout inside the feasible operating region defined by memory capacity, global batch size, and link bandwidth boundaries.
4. **Simple picture:** Loading a small truck with heavy crates cannot be fixed by piling higher once you hit the bridge height limit; you must split weight across length, width, and extra trucks together.
5. **What would disprove it:** If doubling FSDP shards past the point where per-chip tokens drop below the hardware communication critical batch size maintains constant step-time scaling with no drop in MFU, then the coupled roofline boundary is not binding.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A restaurant adds more line cooks to speed up dinner, but once the grill runs out of burners, extra cooks only crowd the aisle and wait for pans.
- **Where the analogy breaks:** In distributed training, changing the split also changes memory footprint per chip and pipeline bubble length, so you can trade one hard ceiling (memory) directly against another (micro-batch count).
- **Boundary / counterexample:** If the optimization-dictated global batch size is too small for the total chip count, no static parallelism layout can keep every chip compute-bound simultaneously.
- **Transfer puzzle:** A warehouse divides order picking into 12 sequential stations to save shelf space per worker, while only 12 orders arrive per wave. *Predict the fraction of time workers spend idle during startup and drain, and explain how changing station count versus batching fixes it.*
  - *Strong answer:* Calculates roughly half the wave time is lost to pipeline bubble (11 / (11 + 12) ~ 48%) and recommends either reducing sequential stations or increasing wave micro-batches.
  - *Common misconception:* Assumes splitting into 12 stations always makes the warehouse 12 times faster.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **FSDP Critical Batch Size** (the minimum tokens per desk needed to hide folder handoffs), **Pipeline Bubble Fraction** (the share of time desks sit idle while the first and last orders drain), **5D Parallelism Feasible Region** (the narrow zone where memory, handoff speed, and batch limits all hold at once)
- **Source:** `research/deep-surveys/distributed-training-parallelism-tradeoffs.md` (SHA-256: `af2bbb522f19275f…`)
- **What proof does not establish:** Analytical feasibility models do not capture dynamic stragglers, network congestion jitter, or MoE expert load imbalance.
