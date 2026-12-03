#!/usr/bin/env python3
"""Lab 08: XProf Step-Time Attribution — Device-Active Proxy % vs. True MFU."""
from __future__ import annotations


def simulate() -> dict:
    # Step-time decomposition (ms) for a 70B training step on a TPU/GPU slice:
    # Ideal useful 6ND math time at 100% peak FLOPs = 40.0 ms
    ideal_useful_math_ms = 40.0

    stages = {
        "baseline_unprofiled": {
            "useful_mxu_ms": 48.0,        # 83% kernel efficiency on useful GEMMs
            "remat_extra_ms": 14.0,       # redundant full-layer rematerialization
            "unfused_vpu_copy_ms": 26.0,  # unfused casts, reshapes, layernorm copies (device looks ACTIVE!)
            "exposed_comms_ms": 38.0,     # serialized AllReduce/AllGather (device looks ACTIVE!)
            "host_input_stall_ms": 14.0,  # dataloader wait (device idle)
        },
        "fix1_async_input_and_fusion": {
            "useful_mxu_ms": 48.0,
            "remat_extra_ms": 14.0,
            "unfused_vpu_copy_ms": 6.0,   # XLA fusion removes redundant HBM copies
            "exposed_comms_ms": 38.0,
            "host_input_stall_ms": 1.0,   # async host prefetching
        },
        "fix2_shard_map_overlap": {
            "useful_mxu_ms": 48.0,
            "remat_extra_ms": 8.0,        # selective remat only on attention
            "unfused_vpu_copy_ms": 6.0,
            "exposed_comms_ms": 7.0,      # chunked collective-matmul / DualPipe overlap
            "host_input_stall_ms": 1.0,
        },
    }

    summary = {}
    for name, s in stages.items():
        total_ms = sum(s.values())
        # Coarse "GPU-Util / Device-Active %" counts everything except host_input_stall_ms
        device_active_pct = round(100.0 * (total_ms - s["host_input_stall_ms"]) / total_ms, 1)
        true_mfu_pct = round(100.0 * ideal_useful_math_ms / total_ms, 1)
        summary[name] = {
            "step_ms": round(total_ms, 1),
            "device_active_proxy_pct": device_active_pct,
            "true_mfu_pct": true_mfu_pct,
            "proxy_gap_pct_points": round(device_active_pct - true_mfu_pct, 1),
        }

    return {
        "lab_id": "lab08_jax_sharding_and_xprof_bottleneck_diagnosis",
        "topic": "Compiler Sharding (GSPMD/JAX), Profiling & Closing the MFU Gap",
        "fundamental_limit": "incentive_or_proxy_gap",
        "metrics": {
            "stages": summary,
            "end_to_end_step_speedup": round(
                summary["baseline_unprofiled"]["step_ms"] / summary["fix2_shard_map_overlap"]["step_ms"], 2
            ),
        },
        "takeaway": (
            "The unprofiled baseline reports 90.0% device-active utilization while true MFU is only 28.6% (a 61.4-point "
            "proxy gap); XProf-guided fusion, async prefetch, and overlapped sharded collectives halve step time (2.0x) "
            "and lift true MFU to 57.1%."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
