# Why can splitting one big table across chips cut speed in half? — Clean Companion Writeup

> **Domain:** `google-deepmind-scaling-book-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why can splitting one large multiplication across several chips waste half of every step waiting on messages?

When two chips split the same matching edge of a table, neither chip holds the full answer alone. Each chip finishes its slices and then must wait while partial totals travel across the wire. When work is broken into small chunks so math and shipping overlap, however, that wait largely vanishes.

## 2. 5-Rung Why-Ladder
1. **What changed:** Pair column-sharded and row-sharded layers (eliminating inner reductions), use ReduceScatter instead of AllReduce when outputs stay sharded, and chunk collectives to overlap with matrix compute.
2. **Why it helps:** Replacing an AllReduce with ReduceScatter halves wire bytes, pairing complementary shards removes one barrier per MLP block, and chunking runs wire transfers concurrently with math instead of sequentially.
3. **Why that matters:** It converts additive compute-plus-communication time into the maximum of the two, preventing wire movement from halving hardware utilization.
4. **Simple picture:** Two painters working on separate halves of a mural lose time if they both stop painting to pass buckets, instead of passing the next color while painting the current panel.
5. **What would disprove it:** If replacing serialized AllReduce with K-chunked collective matmul when T_math equals T_comms fails to reduce total step time below 0.75 * (T_math + T_comms), then communication overlap is not hiding wire transfer time.

## 3. Analogy & Where It Breaks
- **Familiar example:** A catering crew slices vegetables, stops completely to carry the whole bowl to the stove, and only starts cooking after the entire bowl arrives.
- **Where it breaks:** Splitting GPU/TPU collectives into tiny chunks incurs per-launch kernel latency and network header overhead, so infinitely small chunks eventually slow execution down.

## 4. Active-Recall Transfer Check
- **Scenario:** A construction site pours concrete in one giant batch, forcing the finishing crew to stand idle for two hours until every truck finishes dumping.
- **Question:** *Predict the speedup from pouring in 4 staggered sections while finishing earlier sections, and identify when staggering stops helping.*
- **Strong answer:** Predicts total time approaches max(pour_time, finish_time) plus one section's startup lag, and notes staggering stops helping once one stage strictly dominates or setup overhead per section exceeds savings.
- **Common misconception:** Assumes splitting into 100 tiny pours will make total job time drop toward zero.
