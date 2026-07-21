SIM_DURATION_MS = 60 * 60 * 1000
TICK_MS = 100
RANDOM_SEED = 42

MODELS = [
    "Qwen/Qwen2-0.5B-Instruct",
    "Qwen/Qwen2-1.5B-Instruct",
]

KV_BYTES_PER_TOKEN = {
    "Qwen/Qwen2-0.5B-Instruct": 12288,
    "Qwen/Qwen2-1.5B-Instruct": 28672,
}

GPU_DYNAMIC_BUDGET_MB = {
    "Qwen/Qwen2-0.5B-Instruct": 160,
    "Qwen/Qwen2-1.5B-Instruct": 320,
}

PREFILL_TOKENS_PER_MS = {
    "Qwen/Qwen2-0.5B-Instruct": 8.0,
    "Qwen/Qwen2-1.5B-Instruct": 4.0,
}
DECODE_TOKENS_PER_MS = {
    "Qwen/Qwen2-0.5B-Instruct": 0.12,
    "Qwen/Qwen2-1.5B-Instruct": 0.07,
}

ADAPTER_SWAP_BW_GBPS = 3.1

ADAPTER_SIZES_MB = {
    "Qwen/Qwen2-0.5B-Instruct": [4, 6, 8, 10, 12, 16, 20, 24],
    "Qwen/Qwen2-1.5B-Instruct": [8, 12, 16, 24, 32, 40, 48, 64],
}

WORKLOADS = {
    "light":       {"arrivals_per_sec": 1.0, "length_mode": "default"},
    "medium":      {"arrivals_per_sec": 2.5, "length_mode": "default"},
    "heavy":       {"arrivals_per_sec": 4.5, "length_mode": "default"},
    "heavy_mixed": {"arrivals_per_sec": 4.5, "length_mode": "bimodal",
                    "long_turn_prob": 0.30},
}

PROMPT_LEN_DIST = {"p50": 320, "p90": 1100}
OUTPUT_LEN_DIST = {"p50": 96, "p90": 320}

NUM_ADAPTERS = 8

SCENARIOS = [
    {
        "name": "single_adapter",
        "policy": "single_adapter",
        "resident_policy": "lru",
        "resident_adapters": 1,
        "hotset_mb": None,
        "batch_queue_threshold": None,
        "starvation_limit_ms": None,
    },
    {
        "name": "round_robin_k1",
        "policy": "round_robin",
        "resident_policy": "lru",
        "resident_adapters": 1,
        "hotset_mb": None,
        "batch_queue_threshold": None,
        "starvation_limit_ms": None,
    },
    {
        "name": "batch_t4_k2",
        "policy": "batch_swap",
        "resident_policy": "lru",
        "resident_adapters": 2,
        "hotset_mb": None,
        "batch_queue_threshold": 4,
        "starvation_limit_ms": 2000,
    },
    # Hotset policies: keep most popular adapters resident within MB budget
    {
        "name": "hotset_32mb",
        "policy": "round_robin",
        "resident_policy": "hotset",
        "resident_adapters": None,
        "hotset_mb": 32,
        "batch_queue_threshold": None,
        "starvation_limit_ms": None,
    },
    {
        "name": "hotset_64mb",
        "policy": "round_robin",
        "resident_policy": "hotset",
        "resident_adapters": None,
        "hotset_mb": 64,
        "batch_queue_threshold": None,
        "starvation_limit_ms": None,
    },
    {
        "name": "hotset_batch_t4",
        "policy": "batch_swap",
        "resident_policy": "hotset",
        "resident_adapters": None,
        "hotset_mb": 32,
        "batch_queue_threshold": 4,
        "starvation_limit_ms": 2000,
    },
]

COMPACTION_POLICY = {
    "frag_threshold": 0.15,
    "queue_threshold": 8,
    "cooldown_ms": 5000,
    "bandwidth_gbps": 8.0,
}

MAX_QUEUE_WAIT_MS = 30 * 1000
