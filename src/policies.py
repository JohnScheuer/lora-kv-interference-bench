from collections import Counter


def choose_next_request(
    queue,
    resident_adapters: set,
    policy_name: str,
    batch_queue_threshold: int = 8,
    starvation_limit_ms: float = None,
    current_ms: int = 0,
):
    if not queue:
        return None

    if policy_name == "single_adapter":
        return 0

    if policy_name == "round_robin":
        for i, req in enumerate(queue):
            if req["adapter_id"] in resident_adapters:
                return i
        return 0

    if policy_name == "batch_swap":
        if starvation_limit_ms is not None:
            for i, req in enumerate(queue):
                if current_ms - req["enqueued_ms"] >= starvation_limit_ms:
                    return i

        for i, req in enumerate(queue):
            if req["adapter_id"] in resident_adapters:
                return i

        counts = Counter(req["adapter_id"] for req in queue)
        best_adapter, best_count = counts.most_common(1)[0]
        threshold = batch_queue_threshold or 8
        if best_count >= threshold:
            for i, req in enumerate(queue):
                if req["adapter_id"] == best_adapter:
                    return i

        return 0

    raise ValueError(f"Unknown policy: {policy_name}")
