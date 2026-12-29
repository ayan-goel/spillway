"""Validate and compact a successful pair for inclusion in benchmark evidence."""

import json
from pathlib import Path
import sys

from .pairs import score, commands


def archive(root, label, destination, hybrid=False):
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    ids = [r["token"] for r in trace]
    prefix = sum(r["prompt"] for r in trace)
    samples, host = {}, {}
    for name in ("native", "reference"):
        source = root / name
        samples[name] = json.loads((source/"samples.json").read_text())
        readings = [json.loads(line) for line in (source/"host.jsonl").read_text().splitlines()]
        args = readings[0]["args"]
        # Verify the complete launch contract against the requested pair.
        # A valid hybrid capture must never be relabeled as the CPU-only run.
        if len(args) != len(ids)+3 or args != commands(ids, int(args[2]), hybrid)[name]:
            raise ValueError("Different model, program or inputs")
        if len(readings) < 2 or any(not h["ac"] or h["call"] or h["pressure"] != 1 or h["busy"]
                                    for h in readings):
            raise ValueError("Incomplete host checks or interference")
        host[name] = readings
    if host["native"][0]["args"][2] != host["reference"][0]["args"][2]:
        raise ValueError("Different slot settings")
    rates = score(samples["native"], samples["reference"], ids, prefix)
    print(label, rates)
    evidence = {"label": label, "prefix": prefix, "rates_and_ratio": rates, "host": host, "samples": samples}
    with destination.open("x") as output:
        json.dump(evidence, output, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    archive(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), "--hybrid" in sys.argv[4:])
