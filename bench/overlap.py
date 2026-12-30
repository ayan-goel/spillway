"""Measure matched demand and compute scheduling on fixed 35B inputs."""

import json
from pathlib import Path
import time

from .conditions import summary
from .profile import check_pair, profile
from .repeat import ready_until


def compare(root, label, first, deadline):
    modes = ["hybrid", "overlap"]
    if first not in modes:
        raise ValueError("Unknown schedule")
    runs, memory, samples = {}, {}, {}
    baseline = None
    for mode in sorted(modes, key=lambda m: m != first):
        h = ready_until(deadline, baseline)
        if baseline is None:
            baseline = h.swap
        runs[mode] = profile(label, mode, lambda: h, root=root, baseline=baseline)
        folder, = root.glob(f"*-profile-{label}-{mode}-384")
        memory[mode] = json.loads((folder/"memory.json").read_text())
        samples[mode] = json.loads((folder/"samples.json").read_text())
    check_pair(samples["hybrid"], samples["overlap"])
    result = dict(label=label, first=first, runs=runs, memory=memory, **summary(memory))
    result["ratio"] = runs["overlap"]["tokens_per_sec"] / runs["hybrid"]["tokens_per_sec"]
    with (root/"comparison.json").open("x") as out:
        json.dump(result, out, indent=2)
    print(label, first, result["ratio"], summary(memory), flush=True)
    return result


if __name__ == "__main__":
    root = Path(".local/runs")/f"overlap-{time.time_ns()}"
    print(root, flush=True)
    deadline = time.time()+7200
    # Reverse both prompt and launch order in the second block. Preserve
    # every pair separately to expose drift and cache warming effects.
    for index, (label, first) in enumerate([("code", "hybrid"), ("prose", "overlap"),
                                            ("prose", "hybrid"), ("code", "overlap")]):
        result = compare(root/str(index), label, first, deadline)
        if result["swap_growth_mib"] >= 128:
            raise SystemExit("Pause after elevated swap growth")
