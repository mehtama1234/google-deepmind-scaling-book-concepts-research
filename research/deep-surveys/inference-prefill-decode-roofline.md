# Deep Survey: Inference Roofline — Prefill vs. Decode, KV-Cache & Batching

- **Theme Slug:** `inference-prefill-decode-roofline`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/07-inference.md` (Part 7: All About Inference)
  - `raw-material/extracted/04-transformers.md` (Part 4: Transformer Math)
  - `raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 7)
`raw-material/extracted/07-inference.md` decomposes autoregressive LLM inference into two physically opposite regimes:

1. **Prefill (Prompt Processing):**
   - Processes all $S_{\text{prompt}}$ input tokens in parallel as a large matrix multiply of effective batch size $B \cdot S_{\text{prompt}}$ (typically thousands of tokens).
   - Sits far to the right of the hardware roofline knee ($\alpha \gg \alpha^*$), making prefill **compute-bound**.
2. **Decode (Autoregressive Token Generation):**
   - Generates one token per sequence per step, so linear layers multiply a thin matrix $[B, D]$ by $[D, F]$.
   - Must stream **every model weight** AND **every active sequence's entire KV cache** from HBM on *every single generated token*.
   - For typical interactive batch sizes ($B \ll \alpha^*$), decode is brutally **memory-bandwidth-bound**.

### The Attention Arithmetic Intensity Ceiling
A central insight of `raw-material/extracted/07-inference.md` is that **batching helps MLP layers, but cannot fix decode attention**:
- For MLP weights, all $B$ sequences share the same weight matrix $W$, so arithmetic intensity grows linearly with $B$.
- For decode self-attention, each of the $B$ sequences has its *own* distinct KV cache of length $S$. Reading one KV token (key + value vector) is shared only across the $g = n_q / n_{kv}$ query heads mapped to that KV head!
- Therefore, in BF16, decode attention arithmetic intensity is capped at $\alpha_{\text{attn}} \approx g = n_q / n_{kv}$ (independent of batch size $B$ and context length $S$!). For standard MHA ($g=1$), $\alpha_{\text{attn}} \approx 1$ FLOP/byte; for GQA-8 ($g=8$, as in LLaMA 3-70B), $\alpha_{\text{attn}} \approx 8$ FLOPs/byte—still 20–40x below modern HBM rooflines (~166–313 FLOPs/byte)!

### KV-Cache Memory Capacity Wall
For a model with $L$ layers, $n_{kv}$ KV heads, head dim $d_h$, and precision $b_{kv}$ bytes/element, each cached token consumes:

$$\text{KV bytes/token} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b_{kv}$$

As context length $S$ scales from 2K to 128K, the KV cache per request grows linearly until HBM capacity caps the maximum concurrent batch size $B_{\max}$, forcing even MLP layers left of the roofline knee.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Roofline analysis proves that autoregressive decode hits a dual memory wall: HBM bandwidth bounds per-step latency (`(Weights + B * KV) / HBM_bw`), while HBM capacity bounds maximum batch size $B_{\max}$. Because attention intensity is bounded by $n_q / n_{kv}$ regardless of $B$, architectural KV reduction (MQA, GQA, MLA, sliding-window attention) is the *only* way to reduce attention byte movement per generated token.

### Industrial Lab Signal
- **DeepSeek-V3 Multi-head Latent Attention (MLA)** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Compresses keys and values into a shared low-rank latent vector of dimension $d_c = 512$ (plus a small decoupled RoPE key), cutting per-token KV-cache bytes dramatically relative to standard MHA and enabling far larger decode batches in HBM.
- **Google TPU v7 Ironwood** (`raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`): Designed explicitly for inference with **192 GB HBM3e** and **7.37 TB/s** HBM bandwidth (4.5x Trillium's bandwidth), directly expanding both KV-cache capacity and decode token rate.

### Industry Production Reality & Gap Diagnosis
In long-context and agentic production serving, KV-cache growth crowds out batch size just when larger batches are needed to amortize weight reads. Teams that size inference clusters purely on parameter count (`70B * 2 bytes = 140 GB`) omit the KV-cache footprint and hit sudden throughput cliffs once context lengths pass 16K–32K tokens (`waiting_or_movement`).

---

## 3. Verification Target
In `labs/lab06_inference_prefill_decode_roofline.py`, we deterministically compare MHA, GQA-8 (LLaMA-3-70B), and MLA-style latent compression on HBM KV-cache footprint, maximum batch size $B_{\max}$ across context lengths $S \in [2\text{K}, 128\text{K}]$, and resulting decode throughput (tokens/sec).
