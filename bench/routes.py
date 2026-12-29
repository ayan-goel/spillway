"""Acquire a fixed, public routing workload for SSD replay."""

from datetime import datetime, timezone
from pathlib import Path
import sys

from .host import Host
from .reference import MODELS, capture

PROMPTS = {
    "synthetic": "--tg64",
    "code": "Write a Python function that merges two sorted lists. Explain the running time.",
    "prose": "Explain why the sky is blue in terms a ten year old would understand.",
    "math": "Find all positive integers n such that n squared plus 20n plus 11 is a perfect square.",
}


def validate(rows):
    # Reject incomplete traces so early exits cannot inflate cache hit rates.
    if len(rows) != 64:
        raise ValueError("Expected 64 token steps")
    for row in rows:
        if len(row["layers"]) != 40:
            raise ValueError("Missing MoE layer")
        for ids in row["layers"]:
            if len(ids) != 8 or len(set(ids)) != 8 or any(type(i) is not int or not 0 <= i < 256 for i in ids):
                raise ValueError("Invalid expert selection")


if __name__ == "__main__":
    label, = sys.argv[1:]
    args = ["build/router-trace", ".local/models/" + MODELS["qwen"][0], PROMPTS[label]]
    host = Host.read()
    if reason := host.blocker():
        raise SystemExit(f"Deferred: {reason}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(".local/runs") / f"{stamp}-trace-{label}"
    directory.mkdir(parents=True)
    print(directory, flush=True)
    rows = capture(args, directory, host, timeout=180)
    validate(rows)
    print(f"{label}: {len(rows)} positions, {sum(r['prompt'] for r in rows)} prompt tokens")
