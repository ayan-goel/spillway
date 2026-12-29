"""Replay an aging expert-frequency policy without using future routes."""

from collections import Counter
import heapq
import json
from pathlib import Path

from .replay import misses


def miss_plan(rows, capacity, interval=8):
    if capacity < 8 or interval < 1:
        raise ValueError("Invalid slot count or decay period")
    counts = Counter()
    resident = {}
    victims = []
    stamp = 0
    for position, row in enumerate(rows):
        if position and position % interval == 0:
            # Halving retains recurring choices while letting the working set
            # adapt when the conversation shifts topics.
            counts = Counter({k: v//2 for k, v in counts.items() if v > 1})
            victims = [(counts[k], age, k) for k, age in resident.items()]
            heapq.heapify(victims)
        step = []
        for layer, ids in enumerate(row["layers"]):
            keys = [layer*256 + i for i in ids]
            if len(keys) != 8 or len(set(keys)) != 8:
                raise ValueError("Expected eight unique experts")
            # Remove current hits from the eviction pool before filling any
            # missing slots. No live member of the current group is eligible.
            hits = set(keys).intersection(resident)
            for key in hits:
                del resident[key]
            step.append([key % 256 for key in keys if key not in hits])
            while len(resident) + 8 > capacity:
                _, age, key = heapq.heappop(victims)
                if resident.get(key) == age:
                    del resident[key]
            for key in keys:
                stamp += 1
                counts[key] += 1
                resident[key] = stamp
                heapq.heappush(victims, (counts[key], stamp, key))
        yield step


def simulate(rows, capacity, interval=8):
    return [sum(map(len, step)) for step in miss_plan(rows, capacity, interval)]


def table(rows, capacity):
    prefix = sum(row["prompt"] for row in rows)
    ids = [layer*256+i for row in rows for layer, group in enumerate(row["layers"]) for i in group]
    requests = (len(rows)-prefix)*320
    lru = sum(misses(ids, capacity, "lru")[prefix*320:])
    aged = sum(simulate(rows, capacity)[prefix:])
    return {"requests": requests, "lru_misses": lru, "aged_misses": aged}


if __name__ == "__main__":
    for label in ("code", "prose", "math", "synthetic"):
        rows = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
        for slots in (96, 384, 768):
            print(label, slots, table(rows, slots))
