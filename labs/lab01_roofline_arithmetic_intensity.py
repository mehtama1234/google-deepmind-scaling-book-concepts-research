#!/usr/bin/env python3
"""Lab 01: Deterministic Roofline, Critical Arithmetic Intensity & Batch Size Verification."""
from __future__ import annotations


def simulate() -> dict:
    # Verified hardware specs from raw-material/extracted/02-tpus.md and frontier-sources 01 & 02
    chips = {
        "TPU_v5p_BF16": {"tflops": 459.0, "hbm_tb_s": 2.765, "bytes_per_weight": 2.0},
        "TPU_v7_Ironwood_BF16": {"tflops": 2307.0, "hbm_tb_s": 7.37, "bytes_per_weight": 2.0},
        "TPU_v7_Ironwood_FP8": {"tflops": 4614.0, "hbm_tb_s": 7.37, "bytes_per_weight": 1.0},
        "NVIDIA_GB200_BF16": {"tflops": 2500.0, "hbm_tb_s": 8.0, "bytes_per_weight": 2.0},
        "NVIDIA_GB200_FP8": {"tflops": 5000.0, "hbm_tb_s": 8.0, "bytes_per_weight": 1.0},
        "NVIDIA_GB200_FP4": {"tflops": 10000.0, "hbm_tb_s": 8.0, "bytes_per_weight": 0.5},
        "NVIDIA_GB200_W4A16": {"tflops": 2500.0, "hbm_tb_s": 8.0, "bytes_per_weight": 0.5},
    }

    # For X[B, D] @ W[D, F] with B << D, F: FLOPs = 2*B*D*F, Weight Bytes = bytes_per_weight * D * F
    # Arithmetic intensity alpha = (2 * B) / bytes_per_weight => critical batch B* = alpha* * bytes_per_weight / 2
    critical_intensity = {}
    critical_batch = {}
    for name, spec in chips.items():
        alpha_star = spec["tflops"] / spec["hbm_tb_s"]
        b_star = alpha_star * spec["bytes_per_weight"] / 2.0
        critical_intensity[name] = round(alpha_star, 1)
        critical_batch[name] = round(b_star, 1)

    # Check achieved TFLOP/s at B=64 tokens on GB200 BF16 vs W4A16 (D=8192, F=28672)
    B, D, F = 64, 8192, 28672
    flops = 2.0 * B * D * F

    def achieved_tflops(spec: dict) -> float:
        bytes_moved = spec["bytes_per_weight"] * (D * F) + 2.0 * (B * D + B * F)
        t_math = flops / (spec["tflops"] * 1e12)
        t_mem = bytes_moved / (spec["hbm_tb_s"] * 1e12)
        return round((flops / max(t_math, t_mem)) / 1e12, 1)

    gb200_bf16_b64 = achieved_tflops(chips["NVIDIA_GB200_BF16"])
    gb200_w4a16_b64 = achieved_tflops(chips["NVIDIA_GB200_W4A16"])
    gb200_fp4_b64 = achieved_tflops(chips["NVIDIA_GB200_FP4"])

    return {
        "lab_id": "lab01_roofline_arithmetic_intensity",
        "topic": "Rooflines, Critical Batch Size & Hardware Utilization",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "critical_intensity_flops_per_byte": critical_intensity,
            "critical_batch_tokens": critical_batch,
            "gb200_b64_bf16_tflops": gb200_bf16_b64,
            "gb200_b64_w4a16_tflops": gb200_w4a16_b64,
            "gb200_b64_fp4_tflops": gb200_fp4_b64,
            "w4a16_vs_bf16_speedup_at_b64": round(gb200_w4a16_b64 / gb200_bf16_b64, 2),
        },
        "takeaway": (
            "Symmetric FP4/FP8 scales compute and weight bytes together, keeping critical batch size ~312-313 tokens "
            "on both Ironwood and GB200; weight-only W4A16 shrinks bytes without raising compute rate, cutting critical "
            "batch size 4x to 78.1 tokens and speeding up B=64 decode by ~3.88x."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
