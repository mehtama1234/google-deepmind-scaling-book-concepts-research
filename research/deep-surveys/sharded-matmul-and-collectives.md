# Deep Survey: Sharded Matrix Multiplications, Collective Communication & Overlapping

- **Theme Slug:** `sharded-matmul-and-collectives`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/extracted/03-sharding.md` (Part 3: Sharded Matrices and How to Multiply Them)
  - `raw-material/extracted/09-jax-stuff.md` (Part 9: How to Parallelize in JAX)
  - `raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`
  - `raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`

---

## 1. First-Principles Mechanics (Scaling Book Part 3)
`raw-material/extracted/03-sharding.md` formalizes distributed linear algebra with Einstein-style named-axis sharding notation: a tensor $A[I_X, J_Y]$ has dimension $I$ sharded across mesh axis $X$ and dimension $J$ sharded across mesh axis $Y$. Multiplying $A[I, J] \cdot B[J, K] \to C[I, K]$ falls into four canonical sharding cases:

1. **Neither contracting dimension ($J$) sharded ($A[I_X, J] \cdot B[J, K_Y] \to C[I_X, K_Y]$):**
   - Zero communication required! Each chip multiplies its local slice independently.
2. **One input sharded on the contracting dimension ($A[I, J_X] \cdot B[J, K]$ or $A[I_X, J] \cdot B[J_Y, K]$):**
   - Must `AllGather` the sharded input along the contracting axis so both operands align on $J$, then multiply locally.
3. **Both inputs sharded on the same contracting axis ($A[I, J_X] \cdot B[J_X, K] \to C[I, K]\{\text{U}_X\}$):**
   - Each chip computes a partial sum locally (`U_X` = unreduced along $X$). Obtaining the true output requires either `AllReduce` (if $C$ is replicated) or `ReduceScatter` (if $C$ is sharded on $I$ or $K$, costing **half** the communication of `AllReduce`).
4. **Both inputs sharded on different mesh axes ($A[I, J_X] \cdot B[J_Y, K]$):**
   - Requires resharding via `AllGather` or `AllToAll` before contraction.

### Megatron MLP Pairing & Collective-Compute Overlap
In a Transformer MLP (`X[B, D] -> W_in[D, F] -> W_out[F, D]`), Megatron-style Tensor Parallelism pairs `W_in[D, F_Y]` (column-sharded, Case 1: no comms) with `W_out[F_Y, D]` (row-sharded, Case 3: one `AllReduce` or `ReduceScatter` at the end), cutting communication to a single collective per two-layer MLP block.

Even more critically, `raw-material/extracted/03-sharding.md` distinguishes **exposed** vs. **overlapped** communication:
- Without overlap: $T_{\text{step}} = T_{\text{math}} + T_{\text{comms}}$.
- With chunked/asynchronous overlap (e.g., overlapping weight `AllGather` for layer $l+1$ with compute for layer $l$, or collective matmul): $T_{\text{step}} = \max(T_{\text{math}}, T_{\text{comms}})$.
When $T_{\text{math}} = T_{\text{comms}}$, perfect overlap doubles effective throughput (from 50% to 100% of peak)!

---

## 2. Three-Lens Frontier Triangulation (2025–2026)

### Academia Signal
Communication-avoiding matmul theory shows that `ReduceScatter` + `AllGather` (equivalent to `AllReduce`) achieves the bandwidth lower bound on rings, and that pairing column-parallel and row-parallel layers eliminates intermediate synchronizations. However, any contraction across a sharded reduction axis must pay at least one synchronization barrier unless micro-batches or chunks are pipelined.

### Industrial Lab Signal
- **DeepSeek-V3 DualPipe & PTX Overlap** (`raw-material/frontier-sources/04-deepseek-v3-fp8-mla-dualpipe-2025.md`): Splits each Transformer step into fine-grained chunks (attention, All-to-All dispatch, MLP, All-to-All combine, with backward split into activation-grad and weight-grad) and runs bidirectional micro-batches so communication runs concurrently on 20 dedicated warp-specialized SMs while the remaining SMs execute Tensor Core GEMMs—achieving near-zero exposed cross-node communication.
- **JAX / XLA Collective Matmul** (`raw-material/extracted/03-sharding.md`, `09-jax-stuff.md`): Splits a sharded matmul into $N$ ring steps so step $k$ computes on shard $k$ while ICI asynchronously shifts shard $k+1$, hiding `AllGather`/`ReduceScatter` latency inside the matmul itself.

### Industry Production Reality & Gap Diagnosis
In production training (`raw-material/frontier-sources/03-huggingface-ultrascale-playbook-2025.md`), default PyTorch/JAX execution often serializes collectives or stalls on small message latency when overlap chunks are too fine or too coarse. The gap between roofline theory ($\max$) and un-overlapped practice ($+$) directly wastes up to half of cluster compute waiting on wire movement (`waiting_or_movement`).

---

## 3. Verification Target
In `labs/lab03_sharded_matmul_and_collectives.py`, we deterministically simulate all 4 sharded matmul cases, compute exact `AllGather` vs. `ReduceScatter` vs. `AllReduce` byte volumes, and quantify the exact MFU gain of $K$-chunked collective-compute overlap versus serialized execution.
