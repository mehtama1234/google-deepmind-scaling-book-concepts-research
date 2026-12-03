# Why can a meter read ninety percent busy while real progress crawls? — Clean Companion Writeup

> **Domain:** `google-deepmind-scaling-book-concepts-research` · **Fundamental Limit:** `incentive_or_proxy_gap` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can a dashboard show ninety percent chip activity while a training run finishes three times slower than the chip speed limit predicts?

A simple busy meter counts any moment a chip is active, even when it is spinning on copies, waiting on messages, or redoing old work. Looking at a step trace and counting only useful math exposes where real time actually went. When you track useful math against hardware peak instead of the busy meter, however, the hidden waste becomes obvious.

## 2. 5-Rung Why-Ladder
1. **What changed:** Replace coarse device-utilization proxies with Model FLOPs Utilization (MFU) and XProf trace-level step attribution (separating useful MXU math, exposed collectives, host stalls, and unfused VPU copies), using shard_map or custom kernels where auto-sharding stalls.
2. **Why it helps:** Measuring useful model FLOPs per wall-clock second directly exposes non-productive device activity (padding, redundant copies, serialized collectives, input stalls) that device-active meters hide.
3. **Why that matters:** It closes the proxy measurement gap between looking busy and actually advancing training near the physical roofline.
4. **Simple picture:** A delivery truck's engine-hours meter reads 100% busy all afternoon even if the driver spent half the shift idling in traffic and repacking the same boxes.
5. **What would disprove it:** If eliminating exposed collectives and host input stalls identified in an XProf trace fails to raise measured MFU while device-active percentage stays above 85%, then the trace attribution did not identify the true bottleneck.

## 3. Analogy & Where It Breaks
- **Familiar example:** A factory tracks whether conveyor belts are turning rather than finished widgets shipped, missing that workers are re-running defective batches twice.
- **Where it breaks:** In ML accelerators, some extra compute (such as activation rematerialization) is an intentional trade to save HBM capacity, so MFU must be interpreted alongside memory feasibility.

## 4. Active-Recall Transfer Check
- **Scenario:** A software team measures developer productivity by hours spent with an IDE open, yet shipped features per month drop as engineers wait on slow CI builds and merge conflicts.
- **Question:** *Predict why optimizing the open-IDE metric fails to speed up delivery, and name the trace-like measurement that exposes the real bottleneck.*
- **Strong answer:** Explains that open-IDE hours count waiting and rework as busy time (proxy gap), and proposes breaking cycle time into coding, CI wait, and conflict rework to attack the largest non-productive bar.
- **Common misconception:** Assumes keeping engineers in their IDE for more hours will proportionally increase shipped features.
