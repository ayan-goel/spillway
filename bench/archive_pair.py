"""Validate and compact a successful pair for inclusion in benchmark evidence."""

from dataclasses import fields
import json
import math
from pathlib import Path
import sys

from .conditions import summary
from .host import Host
from .long import placement
from .memory import BUDGET, verify
from .pairs import score, commands


def verify_readings(readings, baseline):
    if len(readings) < 2:
        raise ValueError("Missing in-run host samples")
    elapsed = 0
    previous_high = False
    for i, row in enumerate(readings):
        # Reuse the launch and in-flight rules, including the allowance for
        # one short CPU spike. Both processes share the first swap baseline.
        host = Host(**{f.name: row[f.name] for f in fields(Host)})
        if not all(math.isfinite(v) for v in (host.swap, host.free_gib, host.background_cpu_pct)):
            raise ValueError("Invalid host sample")
        if i == 0 and host.blocker():
            raise ValueError("Invalid launch conditions")
        if reason := host.blocker(baseline, previous_high=previous_high):
            raise ValueError(reason)
        previous_high = host.high_load
        if i:
            if not elapsed < row["seconds"] < 180:
                raise ValueError("Nonmonotonic host log or timeout")
            elapsed = row["seconds"]


def archive(root, label, destination, hybrid=False, first=None, *, layers=0, overlap=False):
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    ids = [r["token"] for r in trace]
    prefix = sum(r["prompt"] for r in trace)
    samples, host, memory = {}, {}, {}
    for name in ("native", "reference"):
        source = root / name
        # The final guard can fire after a child has flushed valid JSON.
        if (source/"cleanup.json").exists():
            raise ValueError("Interrupted capture")
        samples[name] = json.loads((source/"samples.json").read_text())
        readings = [json.loads(line) for line in (source/"host.jsonl").read_text().splitlines()]
        args = readings[0]["args"]
        # Verify the complete launch contract against the requested pair.
        # A valid hybrid capture must never be relabeled as the CPU-only run.
        if len(args) != len(ids)+3 or args != commands(
                ids, int(args[2]), hybrid, layers=layers, overlap=overlap)[name]:
            raise ValueError("Different model, program or inputs")
        if readings[0].get("memory_budget_bytes") != BUDGET:
            raise ValueError("Missing or changed launch budget")
        memory[name] = json.loads((source/"memory.json").read_text())
        verify(memory[name])
        recorded = memory[name]["conditions"]
        if (recorded["peak_pressure"] < max(r["pressure"] for r in readings)
                or recorded["swap_peak_mib"] < max(r["swap"] for r in readings)
                or recorded["swap_start_mib"] != readings[0]["swap"]
                or recorded["swap_last_mib"] != readings[-1]["swap"]):
            raise ValueError("Memory summary contradicts host readings")
        host[name] = readings
    # Legacy directories have no order marker. Use the stricter baseline.
    baseline = host[first][0]["swap"] if first else min(rows[0]["swap"] for rows in host.values())
    for rows in host.values():
        verify_readings(rows, baseline)
    if host["native"][0]["args"][2] != host["reference"][0]["args"][2]:
        raise ValueError("Different slot settings")
    rates = score(samples["native"], samples["reference"], ids, prefix)
    evidence = {"label": label, "prefix": prefix, "rates_and_ratio": rates, "host": host,
                "samples": samples, "memory": memory, **summary(memory)}
    if overlap:
        evidence["schedule"] = "overlap"
    if layers:
        log = (root/"reference"/"stderr.log").read_text()
        evidence["metal_layers"] = layers
        evidence["metal_mib"] = placement(log, layers)
    print(label, rates, summary(memory))
    if first:
        evidence["first"] = first
    with destination.open("x") as output:
        json.dump(evidence, output, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    archive(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), "--hybrid" in sys.argv[4:])
