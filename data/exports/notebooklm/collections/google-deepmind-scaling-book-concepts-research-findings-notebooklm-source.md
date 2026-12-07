# google-deepmind-scaling-book-concepts-research — Collection: findings

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 1

## Source: `findings/INDEX.md`

# Falsifiable Findings Ledger — `google-deepmind-scaling-book-concepts-research`

Cross-paper findings (`signal_finding.v1`) linking pinned papers, Zero-GPU lab checks, and disproof tests.

| ID | Limit | Lab Check | Supporting Papers | Plain Statement |
|---|---|---|---|---|
| `finding:f01-google-primary-limit` | `waiting_or_movement` | `labs/lab01_roofline_arithmetic_intensity.py` | `paper:google-primary-domain-source`, `paper:google-zero-gpu-verification-bench` | Collective communication latency and arithmetic intensity dictate the exact crossover between data, tensor, pipeline, and expert parallelism. |
