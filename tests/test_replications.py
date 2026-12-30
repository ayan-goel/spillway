"""Recompute every published short replication from its raw observations."""

import hashlib
import json
from pathlib import Path
import unittest
from statistics import median

from bench.archive_pair import verify_readings
from bench.conditions import summary
from bench.memory import BUDGET, verify
from bench.pairs import commands, score
from bench.repeat import schedule


class Replications(unittest.TestCase):
    def test_all_completed_pairs_follow_the_frozen_schedule(self):
        root = Path("docs/results/repeats")
        stamp = json.loads((root/"inputs.json").read_text())
        self.assertEqual(stamp["memory_budget_bytes"], BUDGET)
        # Require the whole schedule so neither omitted runs nor extra pilots
        # can change the balance between launch orders.
        files = list(root.glob("*.pair.json"))
        plan = list(schedule())
        self.assertEqual(len(files), len(plan))
        self.assertEqual(len(files), 16)
        for turn, label, first in plan:
            with self.subTest(turn=turn, label=label, first=first):
                path = root/f"{turn}-{label}-{first}.pair.json"
                data = json.loads(path.read_text())
                self.assertEqual((data["label"], data["first"]), (label, first))
                source = Path(f"docs/results/routes/{label}.json")
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), stamp[str(source)])
                trace = json.loads(source.read_text())
                ids = [r["token"] for r in trace]
                prefix = sum(r["prompt"] for r in trace)
                self.assertEqual(data["prefix"], prefix)
                baseline = data["host"][first][0]["swap"]
                for engine, args in commands(ids, 384, True).items():
                    readings = data["host"][engine]
                    self.assertEqual(readings[0]["args"], args)
                    verify_readings(readings, baseline)
                    verify(data["memory"][engine])
                for key, value in summary(data["memory"]).items():
                    self.assertEqual(data[key], value)
                samples = data["samples"]
                measured = score(samples["native"], samples["reference"], ids, prefix)
                self.assertEqual(list(measured), data["rates_and_ratio"])

    def test_published_summary_is_paired_and_balanced(self):
        root = Path("docs/results/repeats")
        runs = [json.loads(path.read_text()) for path in root.glob("*.pair.json")]
        self.assertEqual(sum(64-r["prefix"] for r in runs), 808)
        self.assertEqual(sum(r["swap_growth_mib"] > 0 for r in runs), 1)
        self.assertTrue(all(r["pressure"] == "warning" for r in runs))
        self.assertTrue(all(r["rates_and_ratio"][2] > 1 for r in runs))
        # Ratios are calculated within each pair before taking the median.
        # The published table rounds to two decimal places.
        for label, expected in [("synthetic", 1.72), ("code", 2.39), ("prose", 2.57), ("math", 2.61)]:
            rows = [r for r in runs if r["label"] == label]
            self.assertEqual(len(rows), 4)
            self.assertEqual(sum(r["first"] == "native" for r in rows), 2)
            self.assertEqual(round(median(r["rates_and_ratio"][2] for r in rows), 2), expected)
        self.assertEqual(round(median(r["rates_and_ratio"][2] for r in runs), 2), 2.49)
