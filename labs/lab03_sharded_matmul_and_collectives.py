#!/usr/bin/env python3
"""Lab 03: Sharded Matmul Collective Volumes & K-Chunked Compute-Comms Overlap."""
from __future__ import annotations


def simulate() -> dict:
    # Transformer MLP output projection: X[B, F_Y] @ W_out[F_Y, D] -> Out[B, D]{U_Y}
    # B = 4096 tokens, D = 8192, F = 28672, BF16 = 2 bytes, Y = 8 chips
    B, D, F, Y = 4096, 8192, 28672, 8
    bytes_per_elem = 2
    out_bytes = B * D * bytes_per_elem  # 67.1 MB

    # Collective byte volumes per chip (ring algorithm)
    reducescatter_bytes = out_bytes * ((Y - 1) / Y)
    allreduce_bytes = 2.0 * reducescatter_bytes

    # Compute vs communication timing (normalized so T_math = 1.0 ms, T_comms = 0.8 ms for AllReduce)
    t_math_ms = 1.0
    t_allreduce_ms = 0.8
    t_reducescatter_ms = 0.4

    # Serialized vs K-chunked overlapped step time:
    # With K chunks and launch overhead per chunk (0.015 ms):
    # T_overlap(K) = max(t_math, t_comms) + min(t_math, t_comms) / K + K * launch_overhead
    launch_overhead_ms = 0.015

    def overlap_time(t_m: float, t_c: float, k: int) -> float:
        return max(t_m, t_c) + min(t_m, t_c) / k + k * launch_overhead_ms

    serialized_ar_ms = t_math_ms + t_allreduce_ms
    serialized_rs_ms = t_math_ms + t_reducescatter_ms

    sweep_k = {f"K={k}": round(overlap_time(t_math_ms, t_allreduce_ms, k), 3) for k in (1, 2, 4, 8, 16, 32)}
    best_k = min(sweep_k, key=sweep_k.get)
    best_overlap_ms = sweep_k[best_k]

    mfu_serialized_ar = round(t_math_ms / serialized_ar_ms, 3)
    mfu_best_overlap_ar = round(t_math_ms / best_overlap_ms, 3)

    return {
        "lab_id": "lab03_sharded_matmul_and_collectives",
        "topic": "Sharded Matrix Multiplications, Collective Communication & Overlapping",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "reducescatter_mb_per_chip": round(reducescatter_bytes / 1e6, 2),
            "allreduce_mb_per_chip": round(allreduce_bytes / 1e6, 2),
            "reducescatter_vs_allreduce_bytes_ratio": 0.5,
            "serialized_allreduce_step_ms": serialized_ar_ms,
            "serialized_reducescatter_step_ms": serialized_rs_ms,
            "chunked_overlap_sweep_ms": sweep_k,
            "optimal_chunk_count": best_k,
            "mfu_serialized_allreduce": mfu_serialized_ar,
            "mfu_overlapped_allreduce": mfu_best_overlap_ar,
        },
        "takeaway": (
            "Replacing AllReduce with ReduceScatter halves wire bytes, and pipelining K=8 chunks raises MFU from "
            "55.6% (serialized) to 82.0% before per-chunk launch overhead degrades performance at K=32."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
