# NVIDIA Blackwell B200 and GB200 NVL72 Architecture & Roofline Specs (2025–2026)

- **Primary URLs:**
  - https://www.nvidia.com/en-us/data-center/gb200-nvl72/
  - https://www.nvidia.com/en-us/data-center/dgx-b200/
  - https://www.primeline-solutions.com/media/categories/server/nach-gpu/nvidia-hgx-h200/nvidia-blackwell-b200-datasheet.pdf
- **Lens:** Industrial Lab & Production Hardware

## Verified Key Facts & Specifications
- **GB200 NVL72 Rack-Scale Domain:**
  - Connects **72 Blackwell GPUs** and **36 Grace CPUs** (2,592 Arm Neoverse V2 cores) inside a single liquid-cooled **NVLink 5.0** domain.
  - **Aggregate NVLink bandwidth:** 130 TB/s across the 72-GPU domain (**1.8 TB/s** bidirectional per GPU).
  - **Aggregate HBM3e bandwidth:** Up to 576 TB/s rack-wide (**8 TB/s** per GB200 GPU; 186 GB HBM3e per GPU; 180 GB / 7.7 TB/s on HGX/DGX B200).
- **Per-GPU Dense Tensor Core Throughput (GB200; sparse specs are 2x):**
  - **BF16/FP16 dense:** 2,500 TFLOP/s (5,000 TFLOP/s with 2:4 sparsity).
  - **FP8/FP6 dense:** 5,000 TFLOP/s (10,000 TFLOP/s sparse).
  - **FP4 dense:** 10,000 TFLOP/s (20,000 TFLOP/s sparse).
  - **TDP:** Configurable up to 1,200 W (GB200) / 1,000 W (B200).
- **Scaling Book Connection (GPUs vs TPUs):**
  - Expanding the single high-bandwidth NVLink domain from 8 GPUs (Hopper HGX) to 72 GPUs (GB200 NVL72) removes the InfiniBand cliff for tensor parallelism and expert parallelism up to 72 chips, directly reshaping the `Part 11: GPUs` communication roofline.
  - At dense FP4 (10,000 TFLOP/s) vs 8 TB/s HBM3e, critical intensity jumps to **1,250 FLOPs/byte** (compared to ~295 FLOPs/byte on H100 BF16), making memory-bandwidth saturation harder at small inference batches even as FP4 shrinks weight bytes by 4x relative to BF16.
