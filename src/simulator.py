import numpy as np
import pandas as pd
from collections import OrderedDict

from src.config import (
    GPU_DYNAMIC_BUDGET_MB, KV_BYTES_PER_TOKEN,
    PREFILL_TOKENS_PER_MS, DECODE_TOKENS_PER_MS,
    ADAPTER_SIZES_MB, COMPACTION_POLICY, MAX_QUEUE_WAIT_MS,
    NUM_ADAPTERS,
)
from src.workload import ADAPTER_PROBS
from src.allocator import ContiguousAllocator
from src.policies import choose_next_request


def kv_bytes(model_name, prompt_len, output_len):
    return int((prompt_len + output_len) * KV_BYTES_PER_TOKEN[model_name])


def request_duration_ms(model_name, prompt_len, output_len):
    return (prompt_len / PREFILL_TOKENS_PER_MS[model_name] +
            output_len / DECODE_TOKENS_PER_MS[model_name])


def adapter_bytes(model_name, adapter_id):
    return int(ADAPTER_SIZES_MB[model_name][adapter_id] * 1e6)


def swap_cost_ms(size_bytes, bw_gbps=3.1):
    return (size_bytes / (bw_gbps * 1e9)) * 1000.0


def should_compact(allocator, pending_req_size, queue_depth, time_since_last):
    frag = allocator.external_fragmentation()
    can_rescue = allocator.free_bytes() >= pending_req_size
    if time_since_last < COMPACTION_POLICY["cooldown_ms"]:
        return False
    if can_rescue and frag >= COMPACTION_POLICY["frag_threshold"]:
        return True
    if queue_depth >= COMPACTION_POLICY["queue_threshold"] and frag >= COMPACTION_POLICY["frag_threshold"]:
        return True
    return False


def build_hotset(model_name: str, hotset_mb: float) -> set:
    """
    Select adapters by popularity (Zipf) that fit within hotset_mb budget.
    Returns set of adapter_ids to keep permanently resident.
    """
    budget_bytes = int(hotset_mb * 1e6)
    # sort by descending popularity
    order = sorted(range(NUM_ADAPTERS), key=lambda i: -ADAPTER_PROBS[i])
    hotset = set()
    used = 0
    for aid in order:
        size = adapter_bytes(model_name, aid)
        if used + size <= budget_bytes:
            hotset.add(aid)
            used += size
        else:
            break
    return hotset


class AdapterResidentCache:
    def __init__(self, k, model_name, allocator, hotset_mb=None, hotset_ids=None):
        self.k = k  # max adapters for LRU; ignored when hotset_ids is set
        self.model_name = model_name
        self.allocator = allocator
        self.hotset_ids = hotset_ids or set()  # always-resident
        self._lru = OrderedDict()  # non-hotset residents

        # Pre-allocate hotset adapters
        for aid in sorted(self.hotset_ids):
            sz = adapter_bytes(model_name, aid)
            obj = f"adapter_{aid}"
            self.allocator.allocate(obj, sz, kind="adapter")
            self._lru[aid] = obj

    def resident_ids(self) -> set:
        return set(self._lru.keys())

    def ensure_resident(self, adapter_id):
        """
        Returns (was_already_resident, cost_ms, bytes_loaded).
        Hotset adapters are always resident → zero cost.
        """
        if adapter_id in self._lru:
            self._lru.move_to_end(adapter_id)
            return True, 0.0, 0

        size_bytes = adapter_bytes(self.model_name, adapter_id)
        obj_id = f"adapter_{adapter_id}"

        # evict LRU non-hotset adapters to make room (never evict hotset)
        if self.k is not None:
            non_hotset = [aid for aid in self._lru if aid not in self.hotset_ids]
            while len(non_hotset) >= (self.k - len(self.hotset_ids)) and non_hotset:
                old_id = non_hotset.pop(0)
                old_obj = self._lru.pop(old_id)
                self.allocator.free(old_obj)

        ok = self.allocator.allocate(obj_id, size_bytes, kind="adapter")
        if not ok:
            return False, 0.0, 0

        cost_ms = swap_cost_ms(size_bytes)
        self._lru[adapter_id] = obj_id
        return False, cost_ms, size_bytes

    def live_mb(self):
        total = 0
        for aid, oid in self._lru.items():
            if oid in self.allocator.allocs:
                _, sz, _ = self.allocator.allocs[oid]
                total += sz
        return total / 1e6


def _snapshot(ms, model, workload, scenario, active, queue, allocator, acache, completed, rejected, swaps, compacting):
    return {
        "time_ms": ms, "model": model, "workload": workload, "scenario": scenario["name"],
        "active_reqs": len(active), "queue_depth": len(queue),
        "live_mb": allocator.live_bytes() / 1e6,
        "kv_live_mb": allocator.live_bytes_by_kind("kv") / 1e6,
        "adapter_live_mb": acache.live_mb(),
        "free_mb": allocator.free_bytes() / 1e6,
        "largest_free_mb": allocator.largest_free_span() / 1e6,
        "external_frag": allocator.external_fragmentation(),
        "compacting": compacting,
        "completed_so_far": completed,
        "rejected_so_far": rejected,
        "swaps_so_far": swaps,
    }


def run_one_sim(model_name, workload_name, scenario, requests):
    capacity_bytes = int(GPU_DYNAMIC_BUDGET_MB[model_name] * 1e6)
    allocator = ContiguousAllocator(capacity_bytes)

    resident_policy = scenario.get("resident_policy", "lru")
    hotset_mb = scenario.get("hotset_mb")
    k = scenario.get("resident_adapters", 1)

    hotset_ids = set()
    if resident_policy == "hotset" and hotset_mb:
        hotset_ids = build_hotset(model_name, hotset_mb)
        k = None  # k irrelevant; managed by hotset + LRU for non-hotset

    acache = AdapterResidentCache(
        k=k,
        model_name=model_name,
        allocator=allocator,
        hotset_mb=hotset_mb,
        hotset_ids=hotset_ids,
    )

    queue, active, events, rows = [], {}, [], []
    current_ms = 0
    next_req_idx = 0
    compacting_until = -1.0
    last_compaction_at = -1e18

    completed = rejected = admission_failures = swaps = 0
    swap_ms_total = cum_wait_ms = adapter_churn_mb = 0.0
    sim_duration_ms = 60 * 60 * 1000

    while current_ms <= sim_duration_ms:
        while next_req_idx < len(requests) and requests[next_req_idx]["arrival_ms"] <= current_ms:
            req = dict(requests[next_req_idx])
            req["enqueued_ms"] = current_ms
            req["kv_bytes"] = kv_bytes(model_name, req["prompt_len"], req["output_len"])
            req["duration_ms"] = request_duration_ms(model_name, req["prompt_len"], req["output_len"])
            queue.append(req)
            next_req_idx += 1

        if current_ms < compacting_until:
            rows.append(_snapshot(current_ms, model_name, workload_name, scenario, active, queue, allocator, acache, completed, rejected, swaps, 1.0))
            current_ms += 100
            continue

        done = [rid for rid, r in active.items() if r["finish_ms"] <= current_ms]
        for rid in done:
            allocator.free(f"kv_{rid}")
            del active[rid]
            completed += 1

        kept = []
        for req in queue:
            if current_ms - req["enqueued_ms"] > MAX_QUEUE_WAIT_MS:
                rejected += 1
            else:
                kept.append(req)
        queue = kept

        idx = choose_next_request(
            queue=queue,
            resident_adapters=acache.resident_ids(),
            policy_name=scenario["policy"],
            batch_queue_threshold=scenario.get("batch_queue_threshold") or 8,
            starvation_limit_ms=scenario.get("starvation_limit_ms"),
            current_ms=current_ms,
        )

        if idx is not None and queue:
            req = queue[idx]
            req_adapter = req["adapter_id"]

            was_resident, cost_ms, loaded_bytes = acache.ensure_resident(req_adapter)

            if loaded_bytes > 0:
                swaps += 1
                swap_ms_total += cost_ms
                adapter_churn_mb += loaded_bytes / 1e6
                compacting_until = current_ms + cost_ms
                events.append({"time_ms": current_ms, "event": "adapter_swap",
                                "adapter_id": req_adapter, "swap_ms": cost_ms,
                                "adapter_mb": loaded_bytes / 1e6})
            elif not was_resident and loaded_bytes == 0:
                size_bytes = adapter_bytes(model_name, req_adapter)
                if should_compact(allocator, size_bytes, len(queue), current_ms - last_compaction_at):
                    moved = allocator.compact()
                    comp_ms = (moved / (COMPACTION_POLICY["bandwidth_gbps"] * 1e9)) * 1000.0
                    compacting_until = current_ms + comp_ms
                    last_compaction_at = current_ms
                    events.append({"time_ms": current_ms, "event": "compact",
                                   "bytes_moved": moved, "compaction_ms": comp_ms,
                                   "queue_depth": len(queue)})
                else:
                    admission_failures += 1
                rows.append(_snapshot(current_ms, model_name, workload_name, scenario, active, queue, allocator, acache, completed, rejected, swaps, 1.0))
                current_ms += 100
                continue

            ok = allocator.allocate(f"kv_{req['request_id']}", req["kv_bytes"], kind="kv")
            if ok:
                queue.pop(idx)
                wait_ms = current_ms - req["enqueued_ms"]
                cum_wait_ms += wait_ms
                req["finish_ms"] = current_ms + req["duration_ms"]
                active[req["request_id"]] = req
                events.append({"time_ms": current_ms, "event": "admit",
                                "request_id": req["request_id"], "adapter_id": req_adapter,
                                "wait_ms": wait_ms, "kv_mb": req["kv_bytes"] / 1e6})
            else:
                admission_failures += 1
                if should_compact(allocator, req["kv_bytes"], len(queue), current_ms - last_compaction_at):
                    moved = allocator.compact()
                    comp_ms = (moved / (COMPACTION_POLICY["bandwidth_gbps"] * 1e9)) * 1000.0
                    compacting_until = current_ms + comp_ms
                    last_compaction_at = current_ms
                    events.append({"time_ms": current_ms, "event": "compact",
                                   "bytes_moved": moved, "compaction_ms": comp_ms,
                                   "queue_depth": len(queue)})

        rows.append(_snapshot(current_ms, model_name, workload_name, scenario, active, queue, allocator, acache, completed, rejected, swaps, 0.0))
        current_ms += 100

    ts = pd.DataFrame(rows)
    ev = pd.DataFrame(events)

    comp_df = ev[ev["event"] == "compact"] if not ev.empty else pd.DataFrame()
    swap_df = ev[ev["event"] == "adapter_swap"] if not ev.empty else pd.DataFrame()

    hotset_ids_sorted = sorted(hotset_ids)
    hotset_sizes_mb = [ADAPTER_SIZES_MB[model_name][aid] for aid in hotset_ids_sorted]

    summary = {
        "model": model_name, "workload": workload_name, "scenario": scenario["name"],
        "throughput_rps": completed / (sim_duration_ms / 1000.0),
        "completed": completed, "rejected": rejected,
        "admission_failures": admission_failures,
        "avg_wait_ms": (cum_wait_ms / completed) if completed > 0 else 0.0,
        "avg_external_frag": float(ts["external_frag"].mean()),
        "p95_external_frag": float(ts["external_frag"].quantile(0.95)),
        "avg_queue_depth": float(ts["queue_depth"].mean()),
        "max_queue_depth": int(ts["queue_depth"].max()),
        "swap_events": int(len(swap_df)),
        "swap_ms_total": float(swap_ms_total),
        "compaction_events": int(len(comp_df)),
        "compaction_ms_total": float(comp_df["compaction_ms"].sum()) if not comp_df.empty else 0.0,
        "adapter_churn_mb": float(adapter_churn_mb),
        "avg_adapter_live_mb": float(ts["adapter_live_mb"].mean()),
        "avg_kv_live_mb": float(ts["kv_live_mb"].mean()),
        "hotset_size": len(hotset_ids),
        "hotset_adapters": ",".join(str(x) for x in hotset_ids_sorted),
        "hotset_total_mb": float(sum(hotset_sizes_mb)),
    }

    return ts, ev, summary
