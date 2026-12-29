"""Estimate prefetch usefulness before issuing speculative reads."""

from collections import OrderedDict
import json
import sys
from pathlib import Path


def evaluate(rows, capacity, width, prefix=0):
    cache = OrderedDict()
    misses = issued = useful = 0
    for i, row in enumerate(rows):
        for layer, (actual, guesses) in enumerate(zip(row["layers"], row["forecast"], strict=True)):
            # Snapshot residency before routing. Predicted reads use separate
            # staging and cannot displace a real cache hit before selection.
            predicted = {(layer, key) for key in guesses[:width] if (layer, key) not in cache}
            if i >= prefix:
                issued += len(predicted)
            for expert in actual:
                key = layer, expert
                if key not in cache:
                    if i >= prefix:
                        misses += 1
                        useful += key in predicted
                    if len(cache) == capacity:
                        cache.popitem(last=False)
                cache[key] = None
                cache.move_to_end(key)
    return misses, issued, useful


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    for width in (1, 2, 4, 8):
        print(width, evaluate(rows, int(sys.argv[2]), width, int(sys.argv[3])))
