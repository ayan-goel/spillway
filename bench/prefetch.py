"""Compare demand and speculative reads under the same total slot budget."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from .check_moe import expected_tokens
from .host import Host
from .reference import MODELS, capture


def validate(trace, actual):
    expected = expected_tokens(trace)
    for i, (ref, row) in enumerate(zip(trace, actual, strict=True)):
        if row["layers"] != ref["layers"] or (i in expected and expected[i] != row["next"]):
            raise ValueError(f"Route or prediction mismatch at position {i}")
        if row["ns"] <= 0 or not 0 <= row["useful"] <= min(row["issued"], row["misses"]):
            raise ValueError("Invalid timing or read counts")


def compare(label, slots, first, ready=Host.read):
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    ids = [str(r["token"]) for r in trace]
    prefix = sum(row["prompt"] for row in trace)
    root = Path(".local/runs") / datetime.now(timezone.utc).strftime(f"%Y%m%dT%H%M%SZ-a-b-{label}")
    print(root, flush=True)
    baseline = ready().swap
    order = ["demand", "prefetch"]
    if first == "prefetch":
        order.reverse()
    for mode in order:
        h = ready()
        if reason := h.blocker() or h.blocker(baseline):
            raise SystemExit(reason)
        directory = root / mode
        directory.mkdir(parents=True)
        flags = ["--prefetch"] if mode == "prefetch" else []
        args = ["build/spillway-moe", ".local/models/"+MODELS["qwen"][0], str(slots), *flags, *ids]
        rows = capture(args, directory, h, timeout=180, swap_baseline=baseline)
        validate(trace, rows)
        # Include all waits and prediction overhead. Prompt positions warm the
        # two caches independently and are excluded from the suffix timings.
        suffix = rows[prefix:]
        counts = {key: sum(r[key] for r in suffix) for key in ("misses", "issued", "useful")}
        print(label, mode, len(suffix)*1e9/sum(r["ns"] for r in suffix), counts, flush=True)


if __name__ == "__main__":
    compare(sys.argv[1], int(sys.argv[2]), sys.argv[3])
