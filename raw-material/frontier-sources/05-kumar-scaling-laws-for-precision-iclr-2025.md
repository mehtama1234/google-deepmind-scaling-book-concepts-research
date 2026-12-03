# Kumar et al. (ICLR 2025): Scaling Laws for Precision and Overtraining Quantization Limits

- **Primary URLs:**
  - https://arxiv.org/html/2411.04330v1 (Kumar et al., "Scaling Laws for Precision", ICLR 2025)
  - https://arxiv.org/pdf/2501.02423 (Sun et al., "Scaling Laws for Floating Point Quantization Training", ICML 2025)
- **Lens:** Academia / Theoretical & Empirical Scaling Laws

## Verified Key Findings
- **Experimental Scope:** Fitted across **465+ pretraining runs** and validated up to **1.7B parameters** and **26B tokens**, analyzing token-to-parameter ratios up to $D/N pprox 10^3$ empirically and extrapolating to $D/N pprox 10^5$.
- **Effective Parameter Count ($N_{	ext{eff}}$):**
  - Lowering weight/activation bit precision $P$ reduces a model's effective parameter count $N_{	ext{eff}}(N, P) = N(1 - e^{-P/\gamma})$, with diminishing returns above roughly **6–7 bits** during training.
  - Because $N$ and $P$ trade off inside $N_{	ext{eff}}$, training a **larger parameter count in lower precision** (e.g., FP8 rather than BF16) can be strictly compute-optimal.
- **The Overtraining Quantization Trap (Negative Result):**
  - Modern inference-optimized models are heavily overtrained relative to Chinchilla ($D/N pprox 20$), e.g., Llama-3-8B at $D/N pprox 2000$ and Gemma-2 at $D/N > 1000$.
  - **Post-training quantization (PTQ) degradation grows as $D/N$ increases**: once a model is sufficiently overtrained, additional pretraining tokens can become **actively harmful** after fixed low-bit (e.g., INT4/FP4) PTQ because weights pack more information per bit and become harder to round without loss.
- **FP Format Granularity (Sun et al., 2025):**
  - Follow-up work shows exponent bits ($E$), mantissa bits ($M$), and scaling block size ($B$) affect loss differently, explaining why block-wise FP8 (as in DeepSeek-V3) outperforms coarse per-tensor quantization at identical bit-width.
