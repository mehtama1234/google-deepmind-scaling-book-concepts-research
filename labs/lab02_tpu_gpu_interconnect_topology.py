#!/usr/bin/env python3
"""Lab 02: TPU 3D Torus vs. GPU NVLink/InfiniBand Topology & Collective Cliff."""
from __future__ import annotations


def simulate() -> dict:
    # Tensor message size: 256 MB (e.g., activation shard for TP AllReduce or MoE AllToAll)
    msg_gb = 0.256

    # Unidirectional per-axis / per-link bandwidths (GB/s) from Scaling Book & frontier sources
    # H800 HGX: 160 GB/s intra-node NVLink (unidirectional), 50 GB/s inter-node InfiniBand
    # GB200 NVL72: 900 GB/s unidirectional NVLink 5.0 (1.8 TB/s bidirectional) across 72 GPUs
    # TPU v5p 3D Torus: 90 GB/s unidirectional per axis (3 axes -> 270 GB/s total unidirectional)
    # TPU v7 Ironwood: 9.6 Tb/s bidirectional = 600 GB/s unidirectional aggregate (~200 GB/s per 3D axis)
    def allreduce_ms(bw_gb_s: float, n: int) -> float:
        # Ring AllReduce: 2 * ((n-1)/n) * msg / bw
        return round(2.0 * ((n - 1) / n) * (msg_gb / bw_gb_s) * 1000.0, 3)

    def alltoall_ring_ms(bw_gb_s: float, n: int) -> float:
        # 1D ring bisection-limited AllToAll: (msg * n) / (4 * bw)
        return round((msg_gb * n) / (4.0 * bw_gb_s) * 1000.0, 3)

    def alltoall_switched_ms(bw_gb_s: float, n: int) -> float:
        # Non-blocking switched fabric (NVSwitch): ((n-1)/n) * msg / bw
        return round(((n - 1) / n) * (msg_gb / bw_gb_s) * 1000.0, 3)

    # Compare TP=8 (intra-node) vs TP=16 (crosses node cliff on 8-GPU HGX, flat on GB200 NVL72)
    h800_tp8_ms = allreduce_ms(160.0, 8)
    h800_tp16_cross_node_ms = allreduce_ms(50.0, 16)
    gb200_nvl72_tp16_ms = allreduce_ms(900.0, 16)
    ironwood_3d_tp16_ms = allreduce_ms(600.0, 16)

    # Compare AllToAll across N=16 chips: 1D ring vs switched NVLink 5.0
    a2a_1d_ring_n16_ms = alltoall_ring_ms(200.0, 16)
    a2a_nvlink72_n16_ms = alltoall_switched_ms(900.0, 16)

    return {
        "lab_id": "lab02_tpu_gpu_interconnect_topology",
        "topic": "TPU Torus vs. GPU NVLink/InfiniBand Topology & Collectives",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "h800_tp8_intranode_allreduce_ms": h800_tp8_ms,
            "h800_tp16_crossnode_allreduce_ms": h800_tp16_cross_node_ms,
            "h800_node_cliff_slowdown_factor": round(h800_tp16_cross_node_ms / h800_tp8_ms, 2),
            "gb200_nvl72_tp16_allreduce_ms": gb200_nvl72_tp16_ms,
            "ironwood_3d_ici_tp16_allreduce_ms": ironwood_3d_tp16_ms,
            "alltoall_1d_ring_n16_ms": a2a_1d_ring_n16_ms,
            "alltoall_nvlink5_switched_n16_ms": a2a_nvlink72_n16_ms,
        },
        "takeaway": (
            "Crossing an 8-GPU H800 node boundary from TP=8 to TP=16 triggers a 3.43x AllReduce slowdown due to the "
            "160 GB/s NVLink -> 50 GB/s InfiniBand cliff, whereas GB200 NVL72 (72-GPU flat NVLink 5.0) and TPU 3D ICI "
            "keep TP=16 sub-millisecond."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
