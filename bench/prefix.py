"""Diagnose a greedy split by replaying only the shared conversation state."""

import json
from pathlib import Path
import sys
import time

from .long import difference
from .reference import MODELS, capture
from .repeat import ready_until


def path_to_difference(native, reference, limit):
    split = difference(native, reference)
    if not split or None in split:
        raise ValueError("Expected two different visible choices")
    path = []
    expected = {"native": [], "reference": []}
    for i, (a, b) in enumerate(zip(native["turns"], reference["turns"], strict=True), 1):
        if not a["input"] or a["input"] != b["input"]:
            raise ValueError("Different prompts")
        path.extend(f"i{x}" for x in a["input"][:-1])
        count = split[1] if i == split[0] else len(a["output"])
        path.append(f"s{a['input'][-1]}")
        path.extend(f"s{x}" for x in a["output"][:count-1])
        for name, row in (("native", a), ("reference", b)):
            expected[name].extend(row["output"][:count])
        if i == split[0]:
            return path, expected
        # At a length cap, consume the final prediction without logits.
        # An uncapped reply instead scores it to discover the stop token.
        if count:
            path.append(("i" if count == limit else "s")+str(a["output"][-1]))
        if count < limit:
            expected["native"].append(None)
            expected["reference"].append(None)
        path.append("i248046")
    raise ValueError("No common path")


def diagnose(root, limit):
    names = ("native", "reference")
    runs = [json.loads((root/name/"samples.json").read_text()) for name in names]
    path, expected = path_to_difference(*runs, limit)
    folder = root/f"prefix-{time.time_ns()}"
    print(folder, len(path), "input steps", flush=True)
    deadline = time.time() + 6000
    traces = {}
    baseline = None
    for name in names:
        args = ["build/context/prefix-"+name, ".local/models/"+MODELS["qwen"][0], *path]
        h = ready_until(deadline, baseline)
        if baseline is None:
            baseline = h.swap
        dest = folder/name
        dest.mkdir(parents=True)
        rows = capture(args, dest, h, timeout=600, swap_baseline=baseline)
        for row, token in zip(rows, expected[name], strict=True):
            if row["best"] not in ((248044, 248046) if token is None else (token,)):
                raise ValueError(f"Failed to reproduce {name} at {row['position']}")
        traces[name] = rows
        print(name, rows[-1], flush=True)
    pairs = zip(traces["native"], traces["reference"], strict=True)
    print("First different logit fingerprint at step", next(
        (a["position"] for a, b in pairs if a["hash"] != b["hash"]), None))


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]), int(sys.argv[2]))
