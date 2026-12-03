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
