"""Counterbalanced replications of the original 64-position hybrid trials."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
import time

from .host import Host
from .pairs import commands, score
from .reference import capture


def schedule():
    # Rotate workload order to separate launch order from thermal drift.
    # Each label has two trials per order, independent of the original pilots.
    labels = ["synthetic", "code", "prose", "math"]
    for turn in range(4):
        for label in labels[turn:] + labels[:turn]:
            first = "native" if (labels.index(label) + turn) % 2 == 0 else "reference"
            yield turn, label, first


def statistics_for(runs):
    if not runs or any(first not in ("reference", "native") or
                       not all(math.isfinite(x) and x > 0 for x in (a, b)) for first, a, b in runs):
        raise ValueError("Invalid timing pair")
    # Compare within-pair ratios. This preserves paired cache/load effects
    # and avoids skew from one unusually slow reference process.
    ratios = [a/b for _, a, b in runs]
    groups = {key: [a/b for first, a, b in runs if first == key] for key in ("native", "reference")}
    return {"pairs": len(runs), "median_ratio": median(ratios),
            "range": [min(ratios), max(ratios)],
            "by_order": {k: median(v) for k, v in groups.items() if v},
            "balanced": len(groups["native"]) == len(groups["reference"])}


def ready_until(deadline, baseline=None):
    # No timed work on battery, during calls or at critical pressure. Two quiet
    # readings reduce startup races with short-lived background jobs.
    clear = False
    while time.time() < deadline:
        host = Host.read()
        ok = not host.blocker() and not host.blocker(baseline) and host.background_cpu_pct < 225
        if clear and ok:
            return host
        clear = ok
        time.sleep(12 if ok else (180 if not host.ac else 60))
    raise TimeoutError("No stable window before the cutoff")


def trial(directory, label, first, ready, slots=384, *, layers=0):
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    ids = [row["token"] for row in trace]
    prefix = sum(row["prompt"] for row in trace)
    binaries = commands(ids, slots, True, layers=layers)
    order = ["native", "reference"] if first == "native" else ["reference", "native"]
    samples = {}
    baseline = None
    for name in order:
        h = ready(baseline)
        if baseline is None:
            baseline = h.swap
        if reason := h.blocker() or h.blocker(baseline):
            raise RuntimeError(reason)
        part = directory / name
        part.mkdir(parents=True)
        samples[name] = capture(binaries[name], part, h, timeout=180, swap_baseline=baseline)
    return score(samples["native"], samples["reference"], ids, prefix)


def run(deadline, turns):
    root = Path(".local/runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-repeat")
    root.mkdir(parents=True)
    print(root, flush=True)
    for turn, label, first in schedule():
        if turn not in turns:
            continue
        directory = root / f"{turn}-{label}-{first}"
        rates = trial(directory, label, first, lambda base: ready_until(deadline, base))
        print(directory.name, rates, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=range(4), nargs="+", default=list(range(4)))
    parser.add_argument("--minutes", type=int, default=60, help="Latest launch, not a per-run timeout")
    args = parser.parse_args()
    run(time.time() + 60 * args.minutes, args.rounds)
