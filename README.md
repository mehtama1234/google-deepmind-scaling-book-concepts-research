# Google DeepMind — *How to Scale Your Model* ("The Scaling Book") — First-Principles Research Repository

A **Signal-Desk OS** first-principles research repository turning Google DeepMind's [*How to Scale Your Model: A Systems View of LLMs on TPUs*](https://jax-ml.github.io/scaling-book/) (companion repo [`jax-ml/scaling-book`](https://github.com/jax-ml/scaling-book)) into SHA-256 pinned primary sources, a 2025–2026 3-Lens Frontier Scan, 8 deep surveys, 8 validated 5-Rung Why-Ladder + 3-Layer MML plain-language packets, 8 deterministic Zero-GPU Python verification labs, 24 NotebookLM podcast kit files, an Active Learning Workbench (`site/learn.html`), and automated weekly GitHub Actions ingestion.

- **Primary Book Source:** 13 chapters (500,798 chars, commit `173fb0851d7e`) SHA-256 pinned in `raw-material/extracted/index.json`
- **External Frontier Scan (2024–2026):** 6 verified primary sources (TPU v6e/Ironwood, NVIDIA Blackwell GB200 NVL72, Hugging Face Ultra-Scale Playbook 512-GPU findings, DeepSeek-V3 FP8/MLA/DualPipe, Kumar et al. Scaling Laws for Precision, DistServe/Mooncake disaggregated serving) SHA-256 pinned in `raw-material/frontier-sources/index.json`
- **3-Lens Survey:** [`analysis/survey/themes-and-3-lens-survey.md`](analysis/survey/themes-and-3-lens-survey.md)
- **Active Learning Workbench:** [`site/learn.html`](site/learn.html)
- **Google Drive NotebookLM Folder (24 synced Docs & prompts):** [Signal-Desk-NotebookLM/google-deepmind-scaling-book-concepts-research](https://drive.google.com/drive/folders/1OEYAscNvYhmXt1XBo6-R2OD1V8_j8e3I)

---

## 8 Thematic Pillars, Fundamental Limits & Lab Verification Highlights

| # | Wave | Theme Slug | Fundamental Limit | MML Gate | Lab Verification Highlight |
|---|------|-----------|-------------------|----------|----------------------------|
| 1 | Wave 1 | `roofline-arithmetic-intensity` | `waiting_or_movement` | PASS (draft) | Symmetric FP4/FP8 keeps critical batch ~312–313 tokens on Ironwood & GB200; weight-only W4A16 cuts $B^*$ 4x to 78.1 tokens (+3.88x at $B=64$). |
| 2 | Wave 1 | `tpu-gpu-interconnect-topology` | `waiting_or_movement` | PASS (draft) | Crossing an 8-GPU H800 node boundary (`TP=8 -> TP=16`) causes a 3.43x AllReduce cliff; GB200 NVL72 (0.533 ms) and Ironwood 3D ICI (0.800 ms) eliminate it. |
| 3 | Wave 1 | `sharded-matmul-and-collectives` | `waiting_or_movement` | PASS (draft) | `ReduceScatter` halves wire bytes vs. `AllReduce`; $K=8$ chunked overlap lifts MFU from 55.6% (serialized) to 82.0%. |
| 4 | Wave 1 | `transformer-flops-memory-accounting` | `information` | PASS (draft) | 70B mixed-precision Adam state takes ~1.10 TB; causal attention grows from 1.9% ($S=2\text{K}$) to 55.7% ($S=128\text{K}$) of FLOPs; 4-bit PTQ loss rises ~7.9x from $D/N=20$ to $D/N=2000$. |
| 5 | Wave 2 | `distributed-training-parallelism-tradeoffs` | `boundary_constraint` | PASS (draft) | On 256 chips (70B), Pure DP OOMs (1,132 GB), pure FSDP=256 starves per-chip tokens, and TP=16 hits comms ceiling; hybrid `FSDP=32 x TP=8` achieves peak 55.0% MFU. |
| 6 | Wave 2 | `inference-prefill-decode-roofline` | `waiting_or_movement` | PASS (draft) | At 32K context on 192 GB HBM, MHA fits $B=1$ (47.3 tok/s), GQA-8 fits $B=10$ (415.5 tok/s), and MLA latent compression fits $B=36$ (1,484.6 tok/s — 3.57x over GQA-8). |
| 7 | Wave 2 | `serving-latency-throughput-disaggregation` | `feedback_or_delay` | PASS (draft) | Collocated serving caps SLA goodput at 7.0 req/s (prefill bursts break 35 ms TPOT SLA); disaggregating 8 chips into `P=5 / D=3` lifts goodput 3.11x to 21.75 req/s. |
| 8 | Wave 2 | `jax-sharding-and-xprof-bottleneck-diagnosis` | `incentive_or_proxy_gap` | PASS (draft) | Baseline reports 90.0% device-active proxy while true MFU is 28.6% (61.4-point proxy gap); XProf-guided fusion, async prefetch, and `shard_map` overlap halve step time (2.0x) to 57.1% MFU. |

> **Review Gate Status:** All 8 MML packets in `mml/*.json` pass `why_ladder.py validate` with `exit 0` and remain in `review_status: "draft_awaiting_meaning_review"` (`claims_allowed: false`) pending human Meaning Review.

---

## Quick Verification Commands

```bash
# Validate all 8 MML + 5-Rung Why-Ladder packets
for f in mml/*.json; do
  python3 /home/antigravity/mehtama1234/frontier-signal-atlas/engine/why_ladder.py validate "$f"
done

# Run all 8 deterministic Zero-GPU Python verification labs
python3 labs/run_all_labs.py
```
