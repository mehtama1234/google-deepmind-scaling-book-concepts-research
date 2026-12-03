#!/usr/bin/env python3
"""Lab 05: 4D Distributed Training Feasibility Polytope (FSDP, TP, PP) for 70B on 256 Chips."""
from __future__ import annotations


def simulate() -> dict:
    # 70B model on 256 TPU-v5p-like chips: 95 GB HBM, 459 BF16 TFLOP/s, 90 GB/s per-axis ICI
    total_chips = 256
    hbm_gb = 95.0
    state_gb = 1120.0  # 70B * 16 bytes/param (BF16 weights + FP32 master + grads + Adam m,v)
    global_batch_tokens = 4_194_304  # 4M tokens/step (e.g., 512 seqs * 8192)
    seq_len = 8192
    global_seqs = global_batch_tokens // seq_len  # 512 sequences

    # Communication rooflines (illustrative Scaling Book Part 5 thresholds)
    fsdp_critical_local_tokens = 20480  # ~2.5 seqs per FSDP shard to stay compute-bound
    tp_max_efficient = 8               # intra-domain TP ceiling before AllReduce dominates

    candidates = [
        ("Pure_DP_256", 1, 1, 1, 256),       # (fsdp, tp, pp, dp)
        ("FSDP_256_only", 256, 1, 1, 1),
        ("FSDP_32_TP_8", 32, 8, 1, 1),
        ("FSDP_16_TP_8_PP_2", 16, 8, 2, 1),
        ("FSDP_8_TP_4_PP_8", 8, 4, 8, 1),
        ("FSDP_16_TP_16", 16, 16, 1, 1),
    ]

    evaluated = {}
    for name, fsdp, tp, pp, dp in candidates:
        model_shard_factor = fsdp * tp * pp
        state_per_chip_gb = state_gb / model_shard_factor
        # Rough activation memory per chip with checkpointing (~18 GB / (tp * pp) * (local_seqs/16))
        data_replicas = fsdp * dp
        local_tokens = global_batch_tokens / data_replicas
        act_per_chip_gb = 12.0 * (local_tokens / 16384.0) / tp
        total_mem_gb = state_per_chip_gb + act_per_chip_gb
        fits_hbm = total_mem_gb <= hbm_gb

        # Efficiency penalties
        fsdp_eff = min(1.0, local_tokens / fsdp_critical_local_tokens) if fsdp > 1 else 1.0
        tp_eff = 1.0 if tp <= tp_max_efficient else (tp_max_efficient / tp)
        # Microbatches for PP = max(1, (global_seqs // data_replicas))
        microbatches = max(1, global_seqs // data_replicas)
        pp_eff = microbatches / (microbatches + pp - 1) if pp > 1 else 1.0

        est_mfu = round(0.55 * fsdp_eff * tp_eff * pp_eff, 3) if fits_hbm else 0.0
        evaluated[name] = {
            "fits_hbm": fits_hbm,
            "mem_gb": round(total_mem_gb, 1),
            "local_tokens": int(local_tokens),
            "est_mfu": est_mfu,
        }

    best_layout = max(evaluated, key=lambda k: evaluated[k]["est_mfu"])

    return {
        "lab_id": "lab05_distributed_training_parallelism_tradeoffs",
        "topic": "4D/5D Distributed Training: DP, FSDP, Tensor & Pipeline Parallelism",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "layouts": evaluated,
            "best_feasible_layout": best_layout,
            "best_est_mfu": evaluated[best_layout]["est_mfu"],
        },
        "takeaway": (
            "Pure DP OOMs immediately (1,120 GB > 95 GB), pure FSDP=256 drops below the per-chip token roofline, "
            "and TP=16 crosses the comms ceiling; hybrid FSDP=32 x TP=8 satisfies all boundaries and achieves peak MFU."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
