"""Time the read side of a simulated 6 GiB global LRU trace."""

import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from .host import Host
from .reference import MODELS, capture
from .replay import schedule


def trial(root, label, mode, baseline):
    trace = Path("docs/results/routes") / f"{label}.json"
    plan = schedule(json.loads(trace.read_text()), 6)
    folder = root / f"{label}-{mode}"
    folder.mkdir(parents=True)
    path = folder / "plan.txt"
    with path.open("w") as out:
        print(len(plan), file=out)
        for step in plan:
            for ids in step:
                print(len(ids), *ids, file=out)

    host = Host.read()
    if reason := host.blocker() or host.blocker(baseline):
        raise SystemExit(f"Deferred: {reason}")
    args = ["build/read-trace", ".local/models/" + MODELS["qwen"][0], str(path), mode]
    rows = capture(args, folder, host, timeout=120, swap_baseline=baseline)
    for (count, ns), step in zip(rows, plan, strict=True):
        if count != sum(map(len, step)) or ns < 0:
            raise ValueError("Incomplete storage replay")
    # The mean accounts for every stall, including the slowest layers, when
    # estimating the time left for compute at a fixed end-to-end target rate.
    print(label, mode, mean(ns for _, ns in rows)/1e6, "ms per token", flush=True)


if __name__ == "__main__":
    directory = Path(".local/runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-io")
    print(directory, flush=True)
    baseline = Host.read().swap
    for item in ("code", "prose", "math"):
        for method in (("parallel", "serial") if item == "prose" else ("serial", "parallel")):
            trial(directory, item, method, baseline)
