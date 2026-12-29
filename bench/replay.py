"""Simulate expert reuse without assuming physical SSD throughput."""

from collections import OrderedDict
import heapq
import json
from pathlib import Path
import sys

from .routes import validate

EXPERT_KIB = 1856


def slots(gib):
    return int(gib * 1024**2 // EXPERT_KIB)


def misses(ids, capacity, policy):
    if capacity < 1 or policy not in {"lru", "oracle"}:
        raise ValueError("Invalid cache or policy")
    cache = OrderedDict()
    # Belady's offline comparison needs future positions. No online decision
    # reads them. Stale heap entries are discarded when a slot is needed.
    if policy == "oracle":
        upcoming = {}
        future = [0] * len(ids)
        heap = []
        for i in reversed(range(len(ids))):
            future[i] = upcoming.get(ids[i], len(ids))
            upcoming[ids[i]] = i
    result = []
    for i, key in enumerate(ids):
        result.append(int(key not in cache))
        if key not in cache and len(cache) == capacity:
            if policy == "lru":
                cache.popitem(last=False)
            else:
                while heap:
                    neg, victim = heapq.heappop(heap)
                    if cache.get(victim) == -neg:
                        del cache[victim]
                        break
        if policy == "oracle":
            cache[key] = future[i]
            heapq.heappush(heap, (-future[i], key))
        else:
            cache[key] = None
            cache.move_to_end(key)
    return result


def schedule(rows, gib, policy="lru"):
    validate(rows)
    ids = [layer*256 + expert for row in rows
           for layer, selection in enumerate(row["layers"]) for expert in selection]
    # All experts have the same payload. Prefill seeds the cache but only
    # decode requests contribute to the reported per-token cost.
    start = sum(row["prompt"] for row in rows)
    if not 0 <= start < len(rows) or not all(row["prompt"] for row in rows[:start]):
        raise ValueError("Expected prompt prefix and generated suffix")
    cold = misses(ids, slots(gib), policy)[start*320:]
    flags = iter(cold)
    return [[[expert for expert in selection if next(flags)] for selection in row["layers"]]
            for row in rows[start:]]


def replay(rows, gib, policy):
    plan = schedule(rows, gib, policy)
    count = sum(len(group) for step in plan for group in step)
    mib = count*EXPERT_KIB / 1024 / len(plan)
    return {"hit_pct": 100*(1-count/(320*len(plan))), "miss_mib_per_step": mib}


if __name__ == "__main__":
    for path in sys.argv[1:]:
        rows = json.loads(Path(path).read_text())
        for budget in [2, 4, 6, 8]:
            print(path, budget, {p: replay(rows, budget, p) for p in ("lru", "oracle")})
