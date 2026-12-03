# Deep Survey: TPU Torus vs. GPU NVLink/InfiniBand Topology & Collectives

- **Theme Slug:** `tpu-gpu-interconnect-topology`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/02-tpus.md` (Part 2: How to Think About TPUs)
  - `raw-material/extracted/11-gpus.md` (Part 11: How to Think About GPUs)
  - `raw-material/extracted/03-sharding.md` (Part 3: Sharded Matrices and How to Multiply Them)
  - `raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`
  - `raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Parts 2 & 11)
When a model outgrows one chip's HBM capacity or compute budget, communication bandwidth between chips replaces HBM bandwidth as the active roofline. `raw-material/extracted/02-tpus.md` and `raw-material/extracted/11-gpus.md` contrast the two dominant datacenter interconnect architectures:

1. **TPU Direct-Connected Torus (ICI):**
   - Each TPU chip connects directly to its nearest neighbors along 2D (`v5e`, `v6e`) or 3D (`v4`, `v5p`, `v7 Ironwood`) torus axes via dedicated Inter-Chip Interconnect (ICI) links, with Optical Circuit Switches (OCS) reconfiguring large pods.
   - Because there are no electrical packet switches between chips, every chip has uniform bidirectional link bandwidth to its neighbors, and pods scale smoothly to thousands of chips (up to 9,216 chips on Ironwood).
   - **Tradeoff:** Point-to-point latency grows with hop count (torus diameter), and global collectives must traverse rings along mesh axes.
2. **GPU Hierarchical Two-Tier Network (NVLink + InfiniBand/Ethernet):**
   - Inside a scale-up domain (historically 8 GPUs per HGX node; now 72 GPUs in GB200 NVL72), GPUs connect all-to-all through high-bandwidth NVSwitch fabrics (e.g., 450 GB/s unidirectional on H100, 900 GB/s unidirectional / 1.8 TB/s bidirectional on GB200 NVLink 5.0).
   - Across nodes (scale-out), traffic drops onto InfiniBand or RoCE NICs (e.g., 50 GB/s per GPU on H800/H100 class clusters), creating a sharp **3x to 9x bandwidth cliff** at the node boundary.

### Collective Cost Scaling
For a tensor of size $B$ bytes across $N$ devices on a ring/torus with unidirectional link bandwidth $W_{\text{link}}$ per axis (`raw-material/extracted/03-sharding.md`):
- **AllGather / ReduceScatter (1D ring):** $T \approx \frac{B}{W_{\text{link}}} \cdot \frac{N-1}{N} \approx \frac{B}{W_{\text{link}}}$ (bandwidth-bound, independent of $N$ for large $B$, split across $k$ torus axes as $B / (k \cdot W_{\text{link}})$).
- **AllReduce:** Implemented as `ReduceScatter` + `AllGather`, costing $2 \times \frac{B}{W_{\text{link}}}$.
- **AllToAll:** Each chip sends $(N-1)/N$ of its local shard across the network; on a 1D ring of $N$ chips, bisection bandwidth limits time to $T \approx \frac{B \cdot N}{4 W_{\text{link}}}$ (scaling linearly with $N$ on a 1D ring, vs. constant per-GPU bandwidth inside a switched NVLink domain!).

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Network bisection bandwidth and diameter establish strict lower bounds on collective time. A switched all-to-all fabric (NVSwitch) avoids the $O(N)$ ring-bisection penalty of All-to-All traffic inside its domain, whereas a 3D torus scales total bisection bandwidth as $O(N^{2/3})$ across thousands of chips without expensive multi-tier electrical switches.

### Industrial Lab Signal
- **NVIDIA GB200 NVL72** (`raw-material/frontier-sources/02-nvidia-blackwell-b200-gb200-nvl72-specs-2025-2026.md`) pushes the flat switched NVLink 5.0 domain from 8 GPUs to **72 GPUs** (130 TB/s aggregate NVLink bandwidth, 1.8 TB/s bidirectional per chip), dramatically expanding the domain where high-frequency Tensor Parallelism and MoE Expert Parallelism avoid the InfiniBand cliff.
- **Google TPU v7 (Ironwood)** (`raw-material/frontier-sources/01-google-tpu-v6e-v7-ironwood-specs-2025-2026.md`) provides **9.6 Tb/s** ICI bandwidth per chip across up to **9,216 chips** (42.5 FP8 ExaFLOPS).
- **DeepSeek-V3** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`) explicitly co-designed its MoE router to respect the H800 topology cliff (160 GB/s NVLink vs. 50 GB/s IB = 3.2x ratio) by capping each token to at most **4 nodes**, ensuring intra-node NVLink absorbs the majority of expert dispatch traffic.

### Industry Production Reality & Gap Diagnosis
Software frameworks present a flat device list (`world_size = 512`), masking the hardware's physical bandwidth hierarchy. When engineers map Tensor Parallelism (`TP=16`) across two 8-GPU nodes or route MoE tokens uniformly across 64 nodes, the slowest cross-node link throttles every chip (`waiting_or_movement`).

---

## 3. Verification Target
In `labs/lab02_tpu_gpu_interconnect_topology.py`, we deterministically compare collective times (`AllReduce` and `AllToAll`) across (a) a 3D TPU torus, (b) an 8-GPU HGX node + InfiniBand cluster (showing the exact node-boundary cliff), and (c) a 72-GPU GB200 NVL72 flat NVLink 5.0 domain.
