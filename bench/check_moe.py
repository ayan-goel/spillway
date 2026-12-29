"""Validate native 35B routes and predictions on a saved input path."""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys

from .reference import MODELS, capture
from .host import Host


def expected_tokens(rows):
    # The original prompt traces stored the next greedy choice only as
    # the following input. Teacher-forced prompt IDs carry no such evidence.
    expected = {}
    for i, row in enumerate(rows):
        if "next" in row:
            expected[i] = row["next"]
        elif i+1 < len(rows) and not rows[i+1]["prompt"]:
            expected[i] = rows[i+1]["token"]
    return expected


def check(label, length, slots, forecast=False):
    rows = json.loads(Path(f"docs/results/routes/{label}.json").read_text())[:length]
    if not 1 <= length <= 64:
        raise ValueError("Expected one to 64 positions")
    args = ["build/spillway-moe", ".local/models/"+MODELS["qwen"][0], str(slots),
            *[str(row["token"]) for row in rows]]
    if forecast:
        args.insert(3, "--forecast")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(".local/runs") / f"{stamp}-moe-{label}"
    host = Host.read()
    if reason := host.blocker():
        raise SystemExit(reason)
    folder.mkdir(parents=True)
    print(folder, flush=True)
    actual = capture(args, folder, host, timeout=180)
    if len(actual) != length:
        raise ValueError("Missing token output")
    count = 0
    for index, (ref, result) in enumerate(zip(rows, actual, strict=True)):
        for layer, (expected, ids) in enumerate(zip(ref["layers"], result["layers"], strict=True)):
            if expected != ids:
                if not count:
                    print("First routing difference", index, layer, expected, ids)
                count += 1
    expected = expected_tokens(rows)
    wrong = [(i, token, actual[i]["next"]) for i, token in expected.items() if actual[i]["next"] != token]
    print(f"{count} differing groups in {length*40}, {len(wrong)}/{len(expected)} differing predictions",
          wrong[:8])
    if count or wrong:
        raise ValueError("Reference mismatch")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--forecast" in sys.argv[4:])
