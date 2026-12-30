"""Recompute every published short replication from its raw observations."""

import hashlib
import json
from pathlib import Path
import unittest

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
        # Only a contiguous prefix can be published. Omitting an inconvenient
        # pair or adding pilots would change the order distribution.
        files = list(root.glob("*.pair.json"))
        plan = list(schedule())
        self.assertTrue(0 < len(files) <= len(plan))
        for turn, label, first in plan[:len(files)]:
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
