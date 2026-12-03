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
