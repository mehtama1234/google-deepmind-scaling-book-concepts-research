# Why does one long question make every other reader wait?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** checkout, carts, items, lane, delays

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a single long prompt make replies stutter for every other user on the same server even when average load looks moderate?

When giant carts and one-item shoppers share a single checkout lane, one full cart blocks everyone behind it and causes long delays. Splitting giant carts into a bulk lane and quick items into an express lane lets both groups meet their promise. When the mix of shoppers swings wildly without moving cashiers, however, one lane backs up while the other sits empty.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** Disaggregate compute-bound prefill and bandwidth-bound decode onto separate hardware pools with phase-specific parallelism and optimize goodput (joint TTFT + TPOT SLA compliance) instead of raw throughput.
2. **Why it helps:** Isolating long prefill bursts from active decode loops prevents prompt processing from stalling per-token decode steps and lets each pool pick its own optimal tensor-parallel and batch configuration.
3. **Why that matters:** It eliminates cross-phase queuing interference and tail-latency spikes in interactive user feedback loops.
4. **Simple picture:** An express lane for ten-item shoppers keeps moving smoothly only when shoppers with overflowing bulk carts are routed to a dedicated bulk register.
5. **What would disprove it:** If collocating 4K-token prefills with active decode batches on the same GPU pool achieves equal or higher goodput at 500 ms TTFT and 50 ms TPOT SLAs than a disaggregated pool with matched total chips, then prefill-decode interference is not limiting goodput.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A hospital emergency room separates rapid triage checks from multi-hour surgeries so routine patients are not stalled for hours behind one complex operation.
- **Where the analogy breaks:** Disaggregated LLM serving must physically ship the finished KV cache from the prefill pool to the decode pool over the network, adding transfer latency that has no equivalent when patients simply walk down a hall.
- **Boundary / counterexample:** On small clusters with slow inter-node links or workloads with very short prompts, KV-cache transfer overhead and static pool stranding can outweigh disaggregation gains.
- **Transfer puzzle:** A bakery runs one oven for both 90-minute wedding cakes and 3-minute croissants, promising customers hot croissants in under 5 minutes. *Predict why average daily pastry output can look high while croissant promises fail, and name the risk of splitting into two fixed ovens.*
  - *Strong answer:* Explains that wedding cakes lock the oven and violate croissant wait promises (low goodput despite high raw output), and warns that two fixed ovens risk stranding capacity when cake-vs-croissant demand shifts.
  - *Common misconception:* Believes raising oven temperature or maximizing total daily pastries guarantees fast croissant service.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **TTFT & TPOT** (wait for the first word versus steady gap between each generated word), **Goodput** (shoppers served who actually beat both wait-time promises), **Prefill-Decode Disaggregation** (separating bulk checkout lanes from express lanes and handing off the receipt)
- **Source:** `research/deep-surveys/serving-latency-throughput-disaggregation.md` (SHA-256: `4dd731e358b30450…`)
- **What proof does not establish:** DistServe's 7.4x goodput gains depend on workload prompt-to-output ratios and tight SLA targets; loose SLAs or homogeneous short prompts show smaller gaps.
