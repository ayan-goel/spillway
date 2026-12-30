"""Resume the fixed 16-pair schedule in separate quiet windows."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from .archive_pair import archive
from .pairs import commands
from .memory import BUDGET, verify
from .conditions import ALLOWED
from .reference import GPU_LAYERS
from .repeat import ready_until, schedule, statistics_for, trial


def fingerprint(layers=0):
    # Rebuilding the engine mid-series would mix implementations. Hash only
    # the drivers and fixed input traces to avoid warming the model file.
    files = [Path(args[0]) for args in commands([], 384, True, layers=layers).values()]
    files.extend(Path(f"docs/results/routes/{label}.json") for _, label, _ in schedule())
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in set(files)}


def check_attempts(root):
    for path in root.glob("*/*/cleanup.json"):
        if json.loads(path.read_text()).get("reaped") is not True:
            raise RuntimeError(f"Previous child exit unconfirmed in {path.parent}")
    for path in root.glob("*/running"):
        raise RuntimeError(f"Previous attempt unconfirmed in {path.parent}")


def resume(root, deadline, count, *, layers=0):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root/"inputs.json"
    stamp = {**fingerprint(layers), "memory_budget_bytes": BUDGET, "allowed_pressure": list(ALLOWED)}
    if manifest.exists():
        if json.loads(manifest.read_text()) != stamp:
            raise ValueError("Binaries or traces changed during replication")
    else:
        with manifest.open("x") as f:
            json.dump(stamp, f, indent=2, sort_keys=True)
    check_attempts(root)
    completed = {}
    for turn, label, first in schedule():
        name = f"{turn}-{label}-{first}"
        result = root/f"{name}.pair.json"
        if not result.exists():
            if not count:
                break
            # Start a fresh pair after any guard interruption. Never combine
            # a prior half with a new process from another attempt.
            attempt = root/f"{name}-{time.time_ns()}"
            attempt.mkdir()
            print(attempt, flush=True)
            marker = attempt/"running"
            marker.touch(exist_ok=False)
            try:
                trial(attempt, label, first, lambda base: ready_until(deadline, base), layers=layers)
            except TimeoutError:
                marker.rename(attempt/"interrupted")
                raise
            except RuntimeError:
                # Only a confirmed shutdown permits another attempt. Other
                # failures retain the running marker for investigation.
                if any(attempt.glob("*/cleanup.json")):
                    marker.rename(attempt/"interrupted")
                raise
            archive(attempt, label, result, hybrid=True, first=first, layers=layers)
            marker.rename(attempt/"completed")
            count -= 1
        evidence = json.loads(result.read_text())
        if evidence.get("metal_layers", 0) != layers:
            raise ValueError("Reference layer count changed")
        if (evidence["first"], evidence["label"]) != (first, label):
            raise ValueError("Stored trial does not match schedule")
        for engine in ("native", "reference"):
            verify(evidence["memory"][engine])
        a, b, _ = evidence["rates_and_ratio"]
        completed.setdefault(label, []).append((first, a, b))
    return {label: statistics_for(rows) for label, rows in completed.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--pairs", type=int, choices=range(17), default=16)
    parser.add_argument("--metal-layers", type=int, choices=GPU_LAYERS, default=0)
    options = parser.parse_args()
    print(resume(options.directory, time.time()+60*options.minutes, options.pairs, layers=options.metal_layers))
