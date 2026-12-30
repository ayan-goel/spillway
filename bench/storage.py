"""Time the exact demand reads of a simulated expert cache."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from .forecast import replay
from .frequency import miss_plan
from .host import Host
from .routes import validate
from .reference import MODELS, capture
from .replay import schedule


def decode_start(rows):
    validate(rows)
    prefix = sum(row["prompt"] for row in rows)
    if prefix == len(rows) or not all(row["prompt"] for row in rows[:prefix]):
        raise ValueError("Expected a decode suffix after the prompt")
    return prefix


def demand_plan(trace, rows, slots):
    prefix = decode_start(trace)
    validate([{"layers": row["forecast"]} for row in rows])
    if slots < 12 or any(r["layers"] != t["layers"] for r, t in zip(rows, trace, strict=True)):
        raise ValueError("Invalid prefetch capacity or route mismatch")
    # Only the four staged predictions can cover reads. Late arrivals
    # still count as covered, so this isolates demand traffic, not stalls.
    return [step for _, _, _, step in replay(rows, slots-4, 4)][prefix:]


def retention_plan(rows, policy):
    prefix = decode_start(rows)
    if policy == "frequency":
        return list(miss_plan(rows, 96))[prefix:]
    if policy == "lru":
        # Every reuse crosses 39 other layers with eight distinct keys each.
        # With 96 slots the LRU control must read every requested expert.
        return [row["layers"] for row in rows[prefix:]]
    raise ValueError("Unknown retention policy")


def trial(root, label, mode, baseline, *, policy=None):
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    plan = retention_plan(trace, policy) if policy else schedule(trace, 6)
    return measure(root, label, mode, baseline, plan, policy)


def measure(root, label, mode, baseline, plan, policy=None):
    folder = root / f"{label}-{policy or mode}"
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
        if count != sum(map(len, step)) or ns <= 0:
            raise ValueError("Incomplete storage replay")
    # The mean accounts for every stall, including the slowest layers, when
    # estimating the time left for compute at a fixed end-to-end target rate.
    duration = mean(ns for _, ns in rows)/1e6
    print(label, policy or mode, duration, "ms per step", flush=True)
    return duration


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--forecast", type=Path, help="Saved spillway-moe --forecast samples")
    parser.add_argument("--label", choices=["code", "prose", "math", "synthetic"])
    parser.add_argument("--slots", type=int, default=1280)
    source.add_argument("--retention", action="store_true", help="Compare 96-slot policies")
    opts = parser.parse_args()
    directory = Path(".local/runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-io")
    print(directory, flush=True)
    baseline = Host.read().swap
    if opts.forecast:
        if not opts.label:
            parser.error("--forecast requires --label")
        trace = json.loads(Path(f"docs/results/routes/{opts.label}.json").read_text())
        plan = demand_plan(trace, json.loads(opts.forecast.read_text()), opts.slots)
        # Reverse the first mode on prose to distribute launch-order effects.
        modes = ("split", "parallel") if opts.label == "prose" else ("parallel", "split")
        for i, mode in enumerate(modes + modes[::-1]):
            measure(directory/str(i), opts.label, mode, baseline, plan)
        raise SystemExit(0)
    if opts.retention:
        for item, order in [("code", ("lru", "frequency")), ("prose", ("frequency", "lru"))]:
            for policy in order:
                trial(directory, item, "parallel", baseline, policy=policy)
        raise SystemExit(0)
    for item in ("code", "prose", "math"):
        for method in (("parallel", "serial") if item == "prose" else ("serial", "parallel")):
            trial(directory, item, method, baseline)
