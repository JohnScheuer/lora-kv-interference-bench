# DESIGN — lora-kv-interference-bench

**Author:** João Felipe De Souza
**Year:** 2026
**License:** MIT

---

## Motivation

Two prior projects studied LoRA serving and KV fragmentation separately:

- multi-lora-serving-sim showed that adapter swap costs 29% of TTFT
- continuous-batching-fragmentation-sim showed fragmentation reaches 52% in 60min

Neither measured how adapter swap churn affects KV cache fragmentation.

When a LoRA adapter is swapped in, it allocates a block in the shared dynamic
GPU memory region. When it is swapped out, it frees that block. This creates
holes in the same address space used by KV cache blocks.

This benchmark measures that second-order interference directly.

---

## Goals

1. Quantify how much adapter swap churn increases KV fragmentation
2. Measure the throughput penalty of multi-adapter serving
3. Compare swap policies including a hotset resident cache
4. Show how adapter size determines the severity of the tradeoff

---

## Non-Goals

- Does not measure real GPU memory allocation
- Does not implement actual LoRA adapter loading
- Does not test adapter quantization
- Does not cover models beyond Qwen2-0.5B and 1.5B

---

## Stack

- Pure Python event-driven simulation (no GPU required)
- NumPy for random generation
- Pandas for data aggregation
- Matplotlib for visualization
- Calibrated from prior portfolio benchmarks

---

## Project Structure

    lora-kv-interference-bench/
    ├── src/
    │   ├── __init__.py
    │   ├── config.py        models, workloads, scenarios, calibration
    │   ├── workload.py      Poisson arrivals, Zipf adapter popularity
    │   ├── allocator.py     ContiguousAllocator with KV/adapter tracking
    │   ├── policies.py      scheduling (round_robin, batch_swap)
    │   ├── simulator.py     main event loop, AdapterResidentCache
    │   ├── bench.py         sweep orchestration
    │   └── analysis.py      plots and tables
    ├── results/
    ├── plots/
    ├── run.py
    ├── SUMMARY.txt
    ├── DESIGN.md
    ├── LICENSE
    └── requirements.txt

---

## Model Design

### Shared dynamic memory region

KV cache blocks and LoRA adapter weights share the same contiguous address space.
This is the key assumption: when an adapter is loaded, it allocates from the same
pool that KV blocks use. When it is evicted, it leaves a hole.

This models systems where GPU VRAM is managed by a single allocator for all
dynamic objects, which is common in serving frameworks before paged attention.

### Adapter sizes

Adapter sizes follow a realistic range:
  Qwen2-0.5B: [4, 6, 8, 10, 12, 16, 20, 24] MB
  Qwen2-1.5B: [8, 12, 16, 24, 32, 40, 48, 64] MB

Sizes are heterogeneous by design to create realistic fragmentation pressure.

### Adapter popularity

Zipf distribution over 8 adapters. Adapter 0 is most popular, adapter 7 is
least popular. This matches empirical observations that in production LoRA
deployments, a small number of adapters handle the majority of traffic.

### Compaction policy

Adaptive compaction from continuous-batching-fragmentation-sim:
- Trigger if frag >= 0.15 AND (queue >= 8 OR free space insufficient)
- Cooldown of 5 seconds between compactions
- Bandwidth: 8 GB/s

---

## Scenario Design

### single_adapter
One adapter always loaded. No swap. Baseline for fragmentation and throughput.

### round_robin_k1
Serve each request's adapter. If the needed adapter is not resident, swap out
the current one and swap in the new one. One adapter resident at a time.

### batch_t4_k2
Prefer requests whose adapter is already resident. If no resident-adapter
request is waiting, batch-select based on adapter popularity in queue.
Starvation protection: serve any request waiting >= 2000ms.
Two resident adapter slots allowed.

### hotset_32mb / hotset_64mb
Pre-allocate and permanently keep the most popular adapters that fit within
the hotset memory budget. Adapters not in the hotset are swapped dynamically.

The hotset is computed once at startup using the Zipf popularity distribution.
For Qwen2-1.5B with 32 MB budget: adapters 0 and 1 (sizes 8 and 12 MB).
For Qwen2-1.5B with 64 MB budget: adapters 0, 1, 2, 3 (total 60 MB).

### hotset_batch_t4
Combines hotset_32mb with the batch_t4 swap policy for non-hotset adapters.

---

## Key Design Decisions

### Why contiguous allocator?

The core hypothesis is that adapter churn creates fragmentation in a shared
address space. A contiguous allocator makes this effect visible and measurable.
Paged allocation would hide the effect entirely.

### Why Zipf adapter popularity?

Zipf is well-established for LoRA adapter popularity distributions in practice.
It also creates a natural optimization opportunity for the hotset policy:
keeping the top-k adapters resident captures a large fraction of requests.

### Why separate KV and adapter kinds in the allocator?

To track how much of the memory is used by adapters vs KV blocks at any time.
This allows measuring the memory competition directly.

---

## Calibration Sources

  KV bytes per token: kv-cache-tiering-bench
  Swap bandwidth: model-cold-start-bench (3.1 GB/s measured)
  Compaction policy: continuous-batching-fragmentation-sim (adaptive settings)
  Workload lengths: multi-lora-serving-sim patterns

---

## Limitations

1. Single allocator for KV and adapters
   Real systems may use separate memory pools. This simulation shows the
   worst case where they share a single contiguous region.

2. No adapter quantization
   Smaller adapters would change the tradeoff significantly.

3. Static hotset
   A dynamic hotset that adapts to observed traffic could outperform
   the static Zipf-based selection.

4. No prefetch for adapters
   Analogous to kv-cache-prefetch-bench, adapter prefetch during decode
   could reduce swap stalls without reserving static memory.

---

## Reproduction

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python run.py

Runtime: approximately 5-10 minutes on any modern CPU.

---

## Connection to Related Projects

    multi-lora-serving-sim              swap cost calibration
    continuous-batching-fragmentation   compaction policy and fragmentation model
    serving-cost-model-v2               fragmentation as cost lever
    kv-cache-prefetch-bench             prefetch analogy for adapters
    attention-sink-eviction-policy      structured eviction of KV blocks
