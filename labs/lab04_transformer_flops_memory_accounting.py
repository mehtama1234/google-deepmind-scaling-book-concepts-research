#!/usr/bin/env python3
"""Lab 04: Transformer 6ND Accounting, Quadratic Attention Crossover & Precision Scaling Laws."""
from __future__ import annotations

import math


def simulate() -> dict:
    # LLaMA-3-70B-like geometry (from Scaling Book Part 6):
    # L=80, D=8192, F=28672 (SwiGLU 3 matrices: gate, up, down), n_q=64, n_kv=8, d_h=128
    L, D, F, n_q, n_kv, d_h = 80, 8192, 28672, 64, 8, 128
    attn_params_per_layer = D * (n_q * d_h) + 2 * D * (n_kv * d_h) + (n_q * d_h) * D
    mlp_params_per_layer = 3 * D * F
    n_non_embed = L * (attn_params_per_layer + mlp_params_per_layer)

    # State memory in mixed-precision AdamW (16 bytes/param: 2B BF16 w + 4B FP32 w + 2B grad + 8B Adam m,v)
    state_gb = round((n_non_embed * 16) / 1e9, 1)

    # Per-token training FLOPs: 6*N linear + 6*L*S*D causal attention (2*S*D forward * 3 for fwd+bwd)
    linear_flops_per_tok = 6 * n_non_embed
    attn_share_by_seq = {}
    for S in (2048, 8192, 32768, 131072):
        attn_flops = 6 * L * S * D
        attn_share_by_seq[f"S={S}"] = round(attn_flops / (linear_flops_per_tok + attn_flops), 3)

    # Kumar et al. (ICLR 2025) precision-aware effective parameter count N_eff(N, P) = N * (1 - exp(-P / gamma))
    # Illustrative gamma = 2.0 (gains flatten around 6-7 bits as reported in Kumar et al.)
    gamma = 2.0
    n_eff_ratio = {f"P={p}bit": round(1.0 - math.exp(-p / gamma), 4) for p in (4, 6, 8, 16)}

    # Overtraining PTQ penalty model: delta_loss_ptq ~ c * (D/N)^0.45 * 2^(-P)
    # Shows monotonic growth in 4-bit PTQ degradation from Chinchilla (D/N=20) to Llama-3-8B (D/N=2000)
    ptq_4bit_degradation = {
        f"D/N={ratio}": round(0.08 * (ratio ** 0.45) * (2.0 ** -4), 4)
        for ratio in (20, 200, 1000, 2000)
    }

    return {
        "lab_id": "lab04_transformer_flops_memory_accounting",
        "topic": "Transformer FLOPs, Activation Memory & Precision Scaling Laws",
        "fundamental_limit": "information",
        "metrics": {
            "non_embed_params_billions": round(n_non_embed / 1e9, 2),
            "mixed_precision_adam_state_gb": state_gb,
            "causal_attention_flop_share": attn_share_by_seq,
            "effective_param_ratio_neff_over_n": n_eff_ratio,
            "ptq_4bit_degradation_vs_overtraining": ptq_4bit_degradation,
        },
        "takeaway": (
            "At 70B scale, mixed-precision training state alone takes ~1.09 TB, causal attention grows from 1.9% "
            "of FLOPs at S=2K to 55.6% at S=128K, and 4-bit PTQ degradation rises ~7.9x between Chinchilla (D/N=20) "
            "and Llama-3-style overtraining (D/N=2000)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
