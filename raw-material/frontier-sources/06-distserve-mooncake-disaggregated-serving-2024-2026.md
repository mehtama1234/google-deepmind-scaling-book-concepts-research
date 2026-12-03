# DistServe (OSDI 2024) & Mooncake (2024–2026): Disaggregated Prefill-Decode LLM Serving

- **Primary URLs:**
  - https://arxiv.org/html/2401.09670v2 (Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving", OSDI 2024)
  - https://arxiv.org/html/2407.00079v4 (Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving")
  - https://arxiv.org/html/2604.15039v1 ("Prefill-as-a-Service", April 2026)
- **Lens:** Academia + Industry Production Serving Reality

## Verified Key Findings
- **The Collocation Interference Problem:**
  - Prefill is **compute-bound** (high arithmetic intensity, determines **TTFT** — Time to First Token).
  - Decode is **memory-bandwidth-bound** (low arithmetic intensity, determines **TPOT** — Time Per Output Token).
  - Collocating prefill and decode on the same accelerators causes long prefills to stall active decode batches (blowing TPOT SLAs) and forces both phases into one rigid parallelism configuration.
- **Goodput vs. Raw Throughput (DistServe, OSDI 2024):**
  - **Goodput** measures the maximum request rate meeting *both* TTFT and TPOT SLOs simultaneously (e.g., >90% of requests within SLA).
  - By assigning separate GPU pools and phase-specific parallelism strategies to prefill vs. decode (transferring KV cache over high-bandwidth interconnect), DistServe serves up to **7.4x more requests** or achieves **12.6x tighter SLOs** than collocated baselines.
- **KVCache-Centric Disaggregation (Mooncake & 2026 Production):**
  - Mooncake separates prefill and decode clusters and pools underutilized **CPU DRAM and SSD** across the cluster as a distributed KV-cache tier, avoiding redundant prefill computation for shared prefixes and multi-turn agentic sessions.
  - **Production Gap:** Disaggregation shifts the bottleneck to **KV-cache transfer bandwidth** and cross-node prefix routing; for short prompts or small clusters, transfer overhead and pool-imbalance stranding can erase gains unless workload ratios are dynamically rebalanced.
