# Why can a faster chip run a model no faster than an older one? — Clean Companion Writeup

> **Domain:** `google-deepmind-scaling-book-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can a chip with twice the math speed finish a small job in the exact same time as an older chip?

A fast kitchen still finishes slowly when cooks spend most of their time making trips to the pantry. If you bundle many orders together, each trip feeds many meals and the wait disappears. When the group of orders stays too small, however, extra cooking speed sits idle because pantry delivery sets the pace.

## 2. 5-Rung Why-Ladder
1. **What changed:** Compute the roofline ratio (peak math rate divided by memory bandwidth) to size the batch or shrink weight bytes per reuse before upgrading compute silicon.
2. **Why it helps:** Bundling more tokens per weight load or halving weight bytes per parameter raises the arithmetic work performed per byte fetched from memory until the math units stay continuously fed.
3. **Why that matters:** It removes idle compute cycles spent stalling on HBM data transfers, directly addressing the physical movement ceiling between memory and math units.
4. **Simple picture:** Two chefs who can chop twice as fast still serve dinner at the same speed if a single narrow doorway lets only one ingredient crate in per minute.
5. **What would disprove it:** If doubling batch size from 16 to 64 tokens while keeping model weights fixed on HBM fails to reduce per-token latency by roughly 3-4x in the memory-bound regime, then HBM byte movement was not the active bottleneck.

## 3. Analogy & Where It Breaks
- **Familiar example:** A bakery oven can bake 200 loaves per hour, but the baker walks to the flour shed one cup at a time for each single loaf order.
- **Where it breaks:** In real chips, fetching weights and running matrix math can overlap concurrently in pipelines, and lowering numeric precision can change both the delivery rate and the oven speed at once.

## 4. Active-Recall Transfer Check
- **Scenario:** A warehouse upgrades its packing robots to tape boxes twice as fast, yet daily shipments stay flat because one conveyor belt feeds items from storage.
- **Question:** *Predict whether buying even faster robots will raise shipments, and name what must change before robot speed matters.*
- **Strong answer:** Predicts zero shipment gain from faster robots because the conveyor belt sets the ceiling, and specifies either widening the belt or batching more items per conveyor cycle.
- **Common misconception:** Assumes faster robots will still shave time off every box and therefore noticeably increase daily output.
