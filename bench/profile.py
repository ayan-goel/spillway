"""Split exposed 35B model-step latency into nonoverlapping stage intervals."""

from datetime import datetime, timezone
from pathlib import Path
import json
import sys

from .host import Host
from .prefetch import validate
from .reference import MODELS, capture


def report(rows, prefix):
    suffix = rows[prefix:]
    if not suffix:
        raise ValueError("Empty decode suffix")
    totals = dict.fromkeys(suffix[0]["stage_ns"], 0)
    elapsed = 0
    for row in suffix:
        stages = row["stage_ns"]
        if (stages.keys() != totals.keys() or any(v < 0 for v in stages.values())
                or sum(stages.values()) > row["ns"] or row["ns"] <= 0):
            raise ValueError("Incomplete or overlapping stage intervals")
        elapsed += row["ns"]
        for name, duration in stages.items():
            totals[name] += duration
    # Ratios use total elapsed time so a rare slow read gets its real weight.
    # Any timer overhead outside measured intervals remains visible.
    totals["residual_overhead"] = elapsed - sum(totals.values())
    return {k: {"mean_ms": v / (len(suffix)*1e6), "pct": v*100/elapsed} for k, v in totals.items()}


def profile(label, backend="hybrid", ready=Host.read):
    if backend not in {"hybrid", "cpu"}:
        raise ValueError("Unknown profile backend")
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    args = ["build/context/spillway-moe", ".local/models/"+MODELS["qwen"][0], "384",
            "--profile-"+backend, *[str(row["token"]) for row in trace]]
    h = ready()
    if reason := h.blocker():
        raise SystemExit(reason)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(".local/runs") / f"{stamp}-profile-{label}-{backend}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    rows = capture(args, folder, h, timeout=180)
    validate(trace, rows)
    summary = report(rows, sum(row["prompt"] for row in trace))
    (folder/"profile.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary, flush=True)


if __name__ == "__main__":
    profile(*sys.argv[1:])
