---
course: google-deepmind-scaling-book-concepts-research
fundamental_limit: waiting_or_movement
review_status: draft_awaiting_meaning_review
claims_allowed: false
---

# Scaling AI Chips & Clusters From First Principles

> Training and serving huge models across thousands of chips is governed by one simple ratio: how many math operations you do for every byte you move across memory and network links.

## Arithmetic Intensity Decides Whether Silicon Computes or Waits
<!-- section:core -->
*Every chip and cluster has a balance point between math speed and wire speed; staying above that balance point keeps hardware productive, while falling below leaves silicon idle.*

**The Question:** How can an engineer predict — before spending millions on a training run — whether a model will keep a giant cluster busy or stall waiting on wires?

Every accelerator chip has two headline numbers: how many multiplications it can finish per second, and how many bytes per second can cross its memory wires and inter-chip links. Dividing those two numbers gives the chip's critical balance point. If a task performs fewer multiplications per byte loaded than that threshold, the chip is wire-bound and sits waiting. Choosing batch sizes, splitting weights across chips along the right dimensions, and hiding collective network transfers behind local math keeps every chip near its true roofline.

## Five Whys: From Idle Multi-Chip Clusters Down to Roofline Ratios
<!-- section:whys -->
*Five steps from expensive cluster bills down to simple byte-to-math arithmetic.*

1. **Why do two clusters with the same total chip count often finish the same training job at wildly different speeds?**
   Poor splitting choices force chips to wait on slow cross-chip links instead of overlapping transfers with local math.
2. **Why does one simple ratio — math operations per byte moved — predict whether a workload will stall?**
   Comparing that ratio to the chip's hardware balance point immediately tells you whether arithmetic units or memory wires hit the ceiling first.
3. **Why does training usually stay math-bound while live single-user serving gets wire-bound?**
   Training processes giant batches of thousands of words together, reusing every loaded weight thousands of times; single-user replies load the whole model to write one word.
4. **Why does splitting a model across too many chips eventually make training slower?**
   Once each chip's local slice gets too small, the time spent sending partial sums over network cables exceeds the local math time it was meant to hide behind.
5. **What hard limit sits at the bottom?**
   Physical memory bandwidth and inter-chip link speed set a hard roof on throughput; scaling cleanly requires matching model shape and batch size directly to those wire limits.

## Where Roofline Scaling Works — and Where It Stops
<!-- section:boundary -->
*The exact boundary between clean cluster efficiency and communication collapse.*

- **What Works Today:** Roofline byte-and-math budgeting before launch, hybrid multi-axis sharding, overlapped collective communication, and compact low-bit weights.
- **Physical Reality:** Measuring total bytes transferred divided by link bandwidth gives an exact lower bound on step time that no software optimizer can beat without moving fewer bytes.
- **Where This Rule Stops:** When a cluster hits frequent hardware faults or software stragglers, recovery and sync pauses dominate even if every healthy chip hits its roofline.
- **What Would Prove This Wrong:** If a cluster ran faster than its total memory bytes divided by wire bandwidth without changing batch size or weight size, the roofline model would fail.

*Draft under human review.*
