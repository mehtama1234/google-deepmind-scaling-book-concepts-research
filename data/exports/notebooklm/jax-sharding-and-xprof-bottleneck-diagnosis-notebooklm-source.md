# google-deepmind-scaling-book-concepts-research — Why can a meter read ninety percent busy while real progress crawls?

# Deep Survey: Compiler Sharding (GSPMD/JAX), Profiling & Closing the MFU Gap

- **Theme Slug:** `jax-sharding-and-xprof-bottleneck-diagnosis`
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Primary Pinned Sources:**
  - `raw-material/extracted/09-jax-stuff.md` (Part 9: How to Parallelize in JAX)
  - `raw-material/extracted/10-profiling.md` (Part 10: How to Profile TPU Programs)
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`
  - `raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Parts 9 & 10)
`raw-material/extracted/09-jax-stuff.md` and `raw-material/extracted/10-profiling.md` bridge theoretical roofline math to real compiled programs on accelerators:

### Declarative vs. Explicit Sharding in JAX
- **GSPMD / `jax.jit` with `NamedSharding` and `PartitionSpec`:** The programmer declares input/output shardings on a logical `Mesh` (e.g., `('data', 'model')`) and lets the XLA compiler propagate intermediate shardings and insert collectives (`AllGather`, `ReduceScatter`, `AllReduce`) automatically.
- **Explicit Escape Hatch (`shard_map`):** When auto-sharding inserts suboptimal collectives, fails to overlap communication, or mis-schedules ring attention / collective matmul, `shard_map` gives the programmer direct per-shard control over exact collective placement and chunking.

### Roofline-Anchored Profiling (XProf & Trace Viewer)
`raw-material/extracted/10-profiling.md` explains why looking at step time or coarse "accelerator utilization %" misleads engineers, and lays out a systematic XProf diagnostic workflow:
1. **MFU (Model FLOPs Utilization):** Ratio of *useful* model FLOPs per step ($6ND_{\text{step}}$) to hardware peak FLOPs over wall-clock step time. Unlike raw duty cycle or GPU-Util %, MFU exposes padding waste, redundant rematerialization, and non-matmul stalls.
2. **Step-Time Breakdown:** Separates device compute time, exposed collective communication time, host-to-device input pipeline stalls, and idle gaps between kernel launches.
3. **HLO Graph & Memory Viewer:** Reveals whether XLA fused elementwise ops into matmuls, whether unexpected reshapes/copies blew up HBM peak memory, and whether collectives actually overlapped with MXU execution on the trace timeline.

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Performance attribution theory shows that proxy metrics such as hardware duty cycle or `nvidia-smi` utilization measure only *whether any kernel is resident on the device*, not whether useful arithmetic is progressing near the roofline. A chip spinning on an un-fused cast, memory copy, or busy-wait collective can report >95% utilization while delivering <15% MFU.

### Industrial Lab Signal
- **JAX/XLA Compiler Stack** (`raw-material/extracted/09-jax-stuff.md`, `10-profiling.md`): Achieves high productivity via declarative GSPMD sharding while relying on XProf HLO/trace inspection and `shard_map` to fix compiler-inserted communication bubbles.
- **DeepSeek-V3 Custom PTX Stack** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Demonstrates the opposite extreme—bypassing standard compiler abstractions with hand-tuned warp-specialized PTX kernels (20 SMs dedicated to IB/NVLink routing, dynamic 4 KB chunking to avoid L2 cache thrashing) to squeeze ~180K H800 GPU-hours per trillion tokens.

### Industry Production Reality & Gap Diagnosis
Production ML teams routinely monitor dashboard proxies (GPU-Util %, step latency without FLOP baselines, or micro-benchmark GEMM TFLOP/s) that look healthy while real end-to-end MFU languishes at 20–30% due to dataloader starvation, un-overlapped AllReduces, or silent compiler copies. This is a classic **`incentive_or_proxy_gap`**: optimizing an easy proxy metric hides the true roofline gap until step-level MFU and trace-level attribution are measured directly.

---

## 3. Verification Target
In `labs/lab08_jax_sharding_and_xprof_bottleneck_diagnosis.py`, we deterministically simulate a training step's XProf trace decomposition (useful MXU math, rematerialization overhead, exposed collective stall, host input stall, and unfused VPU elementwise overhead), contrasting misleading "device-active %" against true **MFU** before and after three targeted compiler/profiling fixes.

---

# Why can a meter read ninety percent busy while real progress crawls?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** meter, busy, spinning, useful, trace

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a dashboard show ninety percent chip activity while a training run finishes three times slower than the chip speed limit predicts?

A simple busy meter counts any moment a chip is active, even when it is spinning on copies, waiting on messages, or redoing old work. Looking at a step trace and counting only useful math exposes where real time actually went. When you track useful math against hardware peak instead of the busy meter, however, the hidden waste becomes obvious.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** Replace coarse device-utilization proxies with Model FLOPs Utilization (MFU) and XProf trace-level step attribution (separating useful MXU math, exposed collectives, host stalls, and unfused VPU copies), using shard_map or custom kernels where auto-sharding stalls.
2. **Why it helps:** Measuring useful model FLOPs per wall-clock second directly exposes non-productive device activity (padding, redundant copies, serialized collectives, input stalls) that device-active meters hide.
3. **Why that matters:** It closes the proxy measurement gap between looking busy and actually advancing training near the physical roofline.
4. **Simple picture:** A delivery truck's engine-hours meter reads 100% busy all afternoon even if the driver spent half the shift idling in traffic and repacking the same boxes.
5. **What would disprove it:** If eliminating exposed collectives and host input stalls identified in an XProf trace fails to raise measured MFU while device-active percentage stays above 85%, then the trace attribution did not identify the true bottleneck.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A factory tracks whether conveyor belts are turning rather than finished widgets shipped, missing that workers are re-running defective batches twice.
- **Where the analogy breaks:** In ML accelerators, some extra compute (such as activation rematerialization) is an intentional trade to save HBM capacity, so MFU must be interpreted alongside memory feasibility.
- **Boundary / counterexample:** MFU compares against dense peak FLOPs and does not directly reward algorithmic sample efficiency; a run with higher MFU on padded or duplicate tokens can still waste total wall-clock time to target loss.
- **Transfer puzzle:** A software team measures developer productivity by hours spent with an IDE open, yet shipped features per month drop as engineers wait on slow CI builds and merge conflicts. *Predict why optimizing the open-IDE metric fails to speed up delivery, and name the trace-like measurement that exposes the real bottleneck.*
  - *Strong answer:* Explains that open-IDE hours count waiting and rework as busy time (proxy gap), and proposes breaking cycle time into coding, CI wait, and conflict rework to attack the largest non-productive bar.
  - *Common misconception:* Assumes keeping engineers in their IDE for more hours will proportionally increase shipped features.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Model FLOPs Utilization (MFU)** (share of peak chip speed spent on truly useful model math), **GSPMD / NamedSharding vs. shard_map** (automatic compiler splitting versus hand-guided per-chip control when traces show waste), **XProf Step-Time Breakdown** (the itemized trace separating useful math from spinning and waiting)
- **Source:** `research/deep-surveys/jax-sharding-and-xprof-bottleneck-diagnosis.md` (SHA-256: `28ef88cdf1408a92…`)
- **What proof does not establish:** Profiling fixes close hardware-efficiency gaps but do not resolve convergence or data-quality bottlenecks.
