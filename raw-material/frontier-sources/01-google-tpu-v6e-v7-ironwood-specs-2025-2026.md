# Google Cloud TPU v6e (Trillium) and TPU v7 (Ironwood) Specifications (2025–2026)

- **Primary URLs:**
  - https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/ (April 2025)
  - https://docs.cloud.google.com/tpu/docs/v6e (TPU v6e Trillium documentation)
  - https://docs.cloud.google.com/tpu/docs/tpu7x (TPU7x Ironwood documentation)
  - https://developers.googleblog.com/tpu-model-design-considerations-and-optimization-guide/ (Nov 2026)
- **Lens:** Industrial Lab & Hardware Architecture

## Verified Key Facts & Specifications
- **TPU v6e (Trillium, 6th Gen):**
  - Introduces 2x ICI bandwidth and 2x HBM capacity and bandwidth over TPU v5e.
  - Widely deployed for production training and inference; public on-demand pricing listed around $2.70/chip-hour (~$1.22/chip-hour on 3-year commitment).
- **TPU v7 / TPU7x (Ironwood, 7th Gen, announced Cloud Next 2025, GA 2026):**
  - First Google TPU generation purpose-built for the age of inference and large-scale frontier training with **native FP8 hardware support**.
  - **Compute per chip:** 4,614 FP8 TFLOPS (2,307 BF16 TFLOPS) — >4x per-chip performance over Trillium (v6e) and 10x peak performance over TPU v5p.
  - **Memory:** 192 GB HBM3e per chip at **7.37 TB/s** HBM bandwidth (4.5x Trillium's HBM bandwidth).
  - **Interconnect (ICI):** 9.6 Tb/s bidirectional ICI bandwidth per chip.
  - **Superpod scale:** Up to 9,216 chips delivering 42.5 FP8 ExaFLOPS.
- **Roofline Implication:**
  - Critical arithmetic intensity on Ironwood is `4,614e12 / 7.37e12 ≈ 626 FLOPs/byte` in FP8 (or `2,307e12 / 7.37e12 ≈ 313 FLOPs/byte` in BF16), meaning BF16 decode batches still require >313 tokens per batch (or >626 in FP8) to saturate the MXU unless weights are quantized further or model architecture reduces byte traffic.
