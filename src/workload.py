import math
import numpy as np
from src.config import PROMPT_LEN_DIST, OUTPUT_LEN_DIST, NUM_ADAPTERS


def _fit_lognormal_from_p50_p90(p50, p90):
    mu = math.log(p50)
    sigma = (math.log(p90) - mu) / 1.28155
    return mu, sigma


PROMPT_MU, PROMPT_SIGMA = _fit_lognormal_from_p50_p90(
    PROMPT_LEN_DIST["p50"], PROMPT_LEN_DIST["p90"]
)
OUTPUT_MU, OUTPUT_SIGMA = _fit_lognormal_from_p50_p90(
    OUTPUT_LEN_DIST["p50"], OUTPUT_LEN_DIST["p90"]
)

ADAPTER_RANKS = np.arange(1, NUM_ADAPTERS + 1)
ADAPTER_PROBS = 1.0 / ADAPTER_RANKS
ADAPTER_PROBS = ADAPTER_PROBS / ADAPTER_PROBS.sum()


def sample_prompt_len(rng):
    x = int(round(rng.lognormal(PROMPT_MU, PROMPT_SIGMA)))
    return int(min(max(x, 64), 4096))


def sample_output_len(rng):
    x = int(round(rng.lognormal(OUTPUT_MU, OUTPUT_SIGMA)))
    return int(min(max(x, 16), 2048))


def sample_prompt_len_bimodal(rng, long_prob):
    if rng.random() < long_prob:
        return int(rng.integers(1200, 2600))
    return int(rng.integers(96, 384))


def sample_output_len_bimodal(rng, long_prob):
    if rng.random() < long_prob:
        return int(rng.integers(300, 900))
    return int(rng.integers(24, 128))


def sample_adapter_id(rng):
    return int(rng.choice(NUM_ADAPTERS, p=ADAPTER_PROBS))


def generate_arrivals(arrivals_per_sec: float, sim_duration_ms: int, seed: int):
    rng = np.random.default_rng(seed)
    t = 0.0
    arrivals = []
    mean_interarrival_ms = 1000.0 / arrivals_per_sec
    while t < sim_duration_ms:
        dt = rng.exponential(mean_interarrival_ms)
        t += dt
        if t < sim_duration_ms:
            arrivals.append(int(t))
    return arrivals


def build_requests(arrivals, seed: int, scenario_policy: str, workload_cfg: dict | None = None):
    rng = np.random.default_rng(seed + 999)
    reqs = []
    length_mode = (workload_cfg or {}).get("length_mode", "default")
    long_prob = float((workload_cfg or {}).get("long_turn_prob", 0.30))

    for rid, at in enumerate(arrivals):
        if length_mode == "bimodal":
            prompt_len = sample_prompt_len_bimodal(rng, long_prob)
            output_len = sample_output_len_bimodal(rng, long_prob)
        else:
            prompt_len = sample_prompt_len(rng)
            output_len = sample_output_len(rng)

        if scenario_policy == "single_adapter":
            adapter_id = 0
        else:
            adapter_id = sample_adapter_id(rng)

        reqs.append({
            "request_id": rid,
            "arrival_ms": at,
            "prompt_len": prompt_len,
            "output_len": output_len,
            "adapter_id": adapter_id,
        })
    return reqs
