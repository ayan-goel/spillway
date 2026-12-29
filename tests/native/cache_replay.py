"""Check the native eviction policy against an independent heap simulation."""

from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.frequency import simulate
from bench.replay import misses

for label in ("code", "math", "synthetic", "prose"):
    rows = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    values = " ".join(str(i) for row in rows for layer in row["layers"] for i in layer)
    keys = [layer*256+i for row in rows for layer, ids in enumerate(row["layers"]) for i in ids]
    for capacity in (8, 96, 384, 768):
        flags = misses(keys, capacity, "lru")
        lru = [sum(flags[i:i+320]) for i in range(0, len(flags), 320)]
        for policy, expected in (("lru", lru), ("frequency", simulate(rows, capacity))):
            args = [sys.argv[1], str(capacity), policy]
            output = subprocess.check_output(args, input=values, text=True)
            if list(map(int, output.split())) != expected:
                raise ValueError(f"Mismatch on {label} at {capacity} slots with {policy}")
