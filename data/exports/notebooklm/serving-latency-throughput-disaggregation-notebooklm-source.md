# google-deepmind-scaling-book-concepts-research — Why does one long question make every other reader wait?

# Deep Survey: Serving Pareto Frontier — TTFT/TPOT Goodput & Prefill-Decode Disaggregation

- **Theme Slug:** `serving-latency-throughput-disaggregation`
- **Fundamental Limit:** `feedback_or_delay`
- **Primary Pinned Sources:**
  - `raw-material/extracted/08-applied-inference.md` (Part 8: Serving LLaMA 3 on TPUs)
  - `raw-material/extracted/07-inference.md` (Part 7: All About Inference)
  - `raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 8)
`raw-material/extracted/08-applied-inference.md` maps the fundamental **latency-versus-throughput Pareto frontier** when serving LLaMA 3 on TPUs:

- **Per-user latency (TPOT — Time Per Output Token, or its inverse: tokens/sec/user)** is minimized at small batch size $B=1$ and higher Tensor Parallelism $Y$ (which multiplies aggregate HBM bandwidth by $Y$ to stream weights faster, until AllReduce latency overtakes HBM read time).
- **Cost efficiency (Throughput per chip — total tokens/sec/chip)** is maximized at large batch size $B \ge B^*$ and minimal Tensor Parallelism (just enough chips to fit weights + KV cache), because larger batches amortize weight reads and avoid TP communication overhead.
- **Two Separate User SLAs:** Interactive LLM applications enforce *both* **TTFT** (Time to First Token, governed by compute-bound prefill) and **TPOT** (Time Per Output Token, governed by bandwidth-bound decode).

### Why Collocating Prefill and Decode Breaks Tail Latency
When a single accelerator pool runs both prefill and decode:
1. A single long prompt (e.g., 8K tokens) entering prefill occupies the compute units for hundreds of milliseconds, **stalling every active decode request** on that chip and blowing their TPOT SLA.
2. Prefill wants high compute utilization (low TP, high batching), while decode wants high HBM bandwidth per token (higher TP or large EP, tight step time). Forcing both into one shared parallelism layout leaves one phase severely suboptimal.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
DistServe (Zhong et al., OSDI 2024, `raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`) replaces raw throughput with **goodput**—the maximum request rate where >90% of requests simultaneously satisfy *both* TTFT and TPOT SLAs. By disaggregating prefill and decode onto separate GPU pools with phase-specific parallelism and transferring KV caches over high-speed interconnect, DistServe serves up to **7.4x more requests** or achieves **12.6x tighter SLOs** than collocated serving baselines.

### Industrial Lab Signal
- **Mooncake** (`raw-material/frontier-sources/06-distserve-mooncake-disaggregated-serving-2024-2026.md`): Extends disaggregation into a **KVCache-centric architecture** that pools underutilized cluster CPU DRAM and SSDs as a shared KV tier, eliminating redundant prefill compute on multi-turn agentic prompts and shared system prefixes.
- **DeepSeek-V3 Production Serving** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Explicitly splits H800 clusters into minimum **4-node (32-GPU) prefill units** and **40-node (320-GPU) decode units** so decode can host one routed expert per GPU and keep per-token latency low while prefill saturates Tensor Cores.

### Industry Production Reality & Gap Diagnosis
Production serving teams optimizing average tokens/sec often ship collocated systems that hit 60% average GPU utilization while p99 TTFT spikes past 4 seconds and decode stutters (`feedback_or_delay`). Yet naive disaggregation also has a real failure mode: if the prompt-to-output token ratio shifts sharply (e.g., bursty RAG vs. long chain-of-thought reasoning), a static prefill/decode chip split strands one pool idle while the other queues up, requiring elastic pool rebalancing and fast KV transfer links.

---

## 3. Verification Target
In `labs/lab07_serving_latency_throughput_disaggregation.py`, we deterministically simulate a mixed-prompt serving stream comparing **collocated** vs. **disaggregated** prefill/decode pools under strict TTFT (<=500 ms) and TPOT (<=50 ms) SLAs, quantifying both raw throughput and SLA-compliant **goodput** across varying prefill/decode pool splits.

---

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
