"""Validate native 35B routes and predictions on a saved input path."""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys

from .reference import MODELS, capture
from .host import Host


def check(label, length, slots):
    rows = json.loads(Path(f"docs/results/routes/{label}.json").read_text())[:length]
    if not 1 <= length <= 64:
        raise ValueError("Expected one to 64 positions")
    args = ["build/spillway-moe", ".local/models/"+MODELS["qwen"][0], str(slots),
            *[str(row["token"]) for row in rows]]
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
    wrong = [(i, r["next"], a["next"]) for i, (r, a) in enumerate(zip(rows, actual))
             if "next" in r and r["next"] != a["next"]]
    print(f"{count} differing groups in {length*40}, differing predictions {wrong[:8]}")
    if count or wrong:
        raise ValueError("Reference mismatch")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
