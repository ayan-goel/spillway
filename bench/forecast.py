"""Estimate prefetch usefulness before issuing speculative reads."""

from collections import OrderedDict
import json
import sys
from pathlib import Path


def replay(rows, capacity, width):
    """Yield per-step read counts and uncovered IDs in demand order."""
    cache = OrderedDict()
    for row in rows:
        misses = issued = useful = 0
        demand = []
        for layer, (actual, guesses) in enumerate(zip(row["layers"], row["forecast"], strict=True)):
            # Snapshot residency before routing. Predicted reads use separate
            # staging and cannot displace a real cache hit before selection.
            predicted = {(layer, key) for key in guesses[:width] if (layer, key) not in cache}
            issued += len(predicted)
            needed = []
            for expert in actual:
                key = layer, expert
                if key not in cache:
                    misses += 1
                    if key in predicted:
                        useful += 1
                    else:
                        needed.append(expert)
                    if len(cache) == capacity:
                        cache.popitem(last=False)
                cache[key] = None
                cache.move_to_end(key)
            demand.append(needed)
        yield misses, issued, useful, demand


def evaluate(rows, capacity, width, prefix=0):
    # Prompt requests populate the same cache but do not contribute to decode.
    misses = issued = useful = 0
    for i, (cold, proposed, hits, _) in enumerate(replay(rows, capacity, width)):
        if i >= prefix:
            misses += cold
            issued += proposed
            useful += hits
    return misses, issued, useful


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    for width in (1, 2, 4, 8):
        print(width, evaluate(rows, int(sys.argv[2]), width, int(sys.argv[3])))
