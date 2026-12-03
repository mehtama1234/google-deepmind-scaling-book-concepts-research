# Why does one long question make every other reader wait? — Clean Companion Writeup

> **Domain:** `google-deepmind-scaling-book-concepts-research` · **Fundamental Limit:** `feedback_or_delay` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can a single long prompt make replies stutter for every other user on the same server even when average load looks moderate?

When giant carts and one-item shoppers share a single checkout lane, one full cart blocks everyone behind it and causes long delays. Splitting giant carts into a bulk lane and quick items into an express lane lets both groups meet their promise. When the mix of shoppers swings wildly without moving cashiers, however, one lane backs up while the other sits empty.

## 2. 5-Rung Why-Ladder
1. **What changed:** Disaggregate compute-bound prefill and bandwidth-bound decode onto separate hardware pools with phase-specific parallelism and optimize goodput (joint TTFT + TPOT SLA compliance) instead of raw throughput.
2. **Why it helps:** Isolating long prefill bursts from active decode loops prevents prompt processing from stalling per-token decode steps and lets each pool pick its own optimal tensor-parallel and batch configuration.
3. **Why that matters:** It eliminates cross-phase queuing interference and tail-latency spikes in interactive user feedback loops.
4. **Simple picture:** An express lane for ten-item shoppers keeps moving smoothly only when shoppers with overflowing bulk carts are routed to a dedicated bulk register.
5. **What would disprove it:** If collocating 4K-token prefills with active decode batches on the same GPU pool achieves equal or higher goodput at 500 ms TTFT and 50 ms TPOT SLAs than a disaggregated pool with matched total chips, then prefill-decode interference is not limiting goodput.

## 3. Analogy & Where It Breaks
- **Familiar example:** A hospital emergency room separates rapid triage checks from multi-hour surgeries so routine patients are not stalled for hours behind one complex operation.
- **Where it breaks:** Disaggregated LLM serving must physically ship the finished KV cache from the prefill pool to the decode pool over the network, adding transfer latency that has no equivalent when patients simply walk down a hall.

## 4. Active-Recall Transfer Check
- **Scenario:** A bakery runs one oven for both 90-minute wedding cakes and 3-minute croissants, promising customers hot croissants in under 5 minutes.
- **Question:** *Predict why average daily pastry output can look high while croissant promises fail, and name the risk of splitting into two fixed ovens.*
- **Strong answer:** Explains that wedding cakes lock the oven and violate croissant wait promises (low goodput despite high raw output), and warns that two fixed ovens risk stranding capacity when cake-vs-croissant demand shifts.
- **Common misconception:** Believes raising oven temperature or maximizing total daily pastries guarantees fast croissant service.
