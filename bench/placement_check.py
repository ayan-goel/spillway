"""Inspect llama.cpp CPU and Metal choices on identical recorded prefixes."""

import json
import math
from pathlib import Path
import time

from .long import placement
from .reference import MODELS, capture
from .repeat import ready_until


def compare_scores(cpu, gpu, expected_cpu, expected_gpu):
    differences = []
    for pos, (a, b, x, y) in enumerate(zip(cpu, gpu, expected_cpu, expected_gpu, strict=True), 1):
        for row, expected in ((a, x), (b, y)):
            if row["position"] != pos or row["best"] != expected:
                raise ValueError(f"Failed to reproduce recorded choice at {pos}")
            if (row["best"] == row["second"] or row["score"] < row["runner_up"]
                    or not all(math.isfinite(row[k]) for k in ("score", "runner_up"))):
                raise ValueError("Invalid candidate ranking")
        if x != y:
            differences.append(pos)
    return differences


def diagnose(root, ready):
    results = Path("docs/results")
    cpu = json.loads((results/"pairs/code-cpu-warning.json").read_text())["samples"]["reference"]
    metal = json.loads((results/"code-metal-24-reference.json").read_text())["samples"]
    if [r["token"] for r in cpu] != [r["token"] for r in metal]:
        raise ValueError("Different reference input IDs")
    # Reproduce every previously observed split, ending at the final one.
    # The fixed inputs keep a different greedy choice from changing later state.
    end = max(i for i, (x, y) in enumerate(zip(cpu, metal), 1) if x["next"] != y["next"])
    inputs = ["s"+str(row["token"]) for row in cpu[:end]]
    samples = []
    baseline = None
    for layers in (0, 24):
        path = root/str(layers)
        args = [f"build/context/score-ref-{layers}", ".local/models/"+MODELS["qwen"][0], *inputs]
        h = ready(baseline)
        if baseline is None:
            baseline = h.swap
        path.mkdir(parents=True)
        rows = capture(args, path, h, timeout=180, swap_baseline=baseline)
        print("Metal MiB", placement((path/"stderr.log").read_text(), layers), flush=True)
        samples.append(rows)
    differences = compare_scores(*samples, *[[row["next"] for row in r[:end]] for r in (cpu, metal)])
    for i in differences:
        print(i, samples[0][i-1], samples[1][i-1], flush=True)


if __name__ == "__main__":
    root = Path(".local/runs")/f"placement-check-{time.time_ns()}"
    print(root, flush=True)
    deadline = time.time()+7200
    diagnose(root, lambda base: ready_until(deadline, base))
