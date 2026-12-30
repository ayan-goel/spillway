"""Compare a fixed 64-position sequence in independent processes."""

from datetime import datetime, timezone
import json
from pathlib import Path

from .host import Host
from .reference import GPU_LAYERS, MODELS, capture


def score(native, reference, ids, prefix):
    # An incomplete pass or different greedy choice disqualifies the comparison.
    if len(ids) != 64 or not 0 <= prefix < 64:
        raise ValueError("Expected 64 steps with a decode suffix")
    for rows in (native, reference):
        if [r["token"] for r in rows] != ids or any(r["ns"] <= 0 for r in rows):
            raise ValueError("Input or timing mismatch")
    for i, (a, b) in enumerate(zip(native, reference)):
        if a["next"] != b["next"]:
            raise ValueError(f"Greedy mismatch at position {i}: {a['next']} vs {b['next']}")
    # Include all decode stalls. Averaging instantaneous rates would underweight misses.
    a, b = [(64-prefix)*1e9 / sum(r["ns"] for r in rows[prefix:]) for rows in (native, reference)]
    return a, b, a/b


def commands(ids, slots, hybrid=False, *, layers=0, overlap=False):
    programs = ("hybrid", "reference8") if hybrid else ("native", "reference")
    common = [".local/models/"+MODELS["qwen"][0], str(slots), *map(str, ids)]
    if layers not in GPU_LAYERS or ((layers or overlap) and not hybrid):
        raise ValueError("Unsupported pair configuration")
    reference = f"build/context/pair-ref-{layers}" if layers else "build/pair-"+programs[1]
    native = "build/tuned/pair-overlap" if overlap else "build/pair-"+programs[0]
    return {"native": [native, *common], "reference": [reference, *common]}


def compare(label, slots, first, hybrid=False, ready=Host.read, *, layers=0, overlap=False):
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    ids = [row["token"] for row in trace]
    prefix = sum(row["prompt"] for row in trace)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(".local/runs") / f"{stamp}-pair-{label}"
    print(root, flush=True)
    baseline = ready().swap
    binaries = commands(ids, slots, hybrid, layers=layers, overlap=overlap)
    samples = {}
    order = ["native", "reference"]
    if first == "reference":
        order.reverse()
    for name in order:
        host = ready()
        if reason := host.blocker() or host.blocker(baseline):
            raise SystemExit(reason)
        path = root / name
        path.mkdir(parents=True)
        args = binaries[name]
        samples[name] = capture(args, path, host, timeout=180, swap_baseline=baseline)
    if overlap or layers:
        # Require measured budget and actual offload evidence before reporting
        # a tuned pair. Keep the original replay entry points available.
        from .archive_pair import archive
        archive(root, label, root/"pair.json", hybrid, first, layers=layers, overlap=overlap)
    else:
        print(label, score(samples["native"], samples["reference"], ids, prefix), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=("code", "prose", "math", "synthetic"))
    parser.add_argument("slots", type=int)
    parser.add_argument("first", choices=("native", "reference"))
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--metal-layers", type=int, choices=GPU_LAYERS, default=0)
    opts = parser.parse_args()
    compare(opts.label, opts.slots, opts.first, opts.hybrid or opts.overlap,
            layers=opts.metal_layers, overlap=opts.overlap)
