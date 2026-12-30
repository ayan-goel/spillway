import json
from pathlib import Path
from statistics import mean, median
import unittest

from bench.archive_pair import verify_readings
from bench.memory import verify


class ProjectionReplayTests(unittest.TestCase):
    def test_isolated_pairs_match_decode_demand_and_budget(self):
        root = Path("docs/results")
        data = json.loads((root/"projection-replay.json").read_text())
        profiles = json.loads((root/"rows-1280.json").read_text())
        self.assertEqual(set(data), {"code", "prose", "head"})
        for pair in profiles:
            label = pair["label"]
            run = pair["runs"]["rows"]
            # Compare every suffix position. Totals alone could hide shifted
            # layer boundaries or accidentally timed prompt reads.
            counts = [s["misses"]-s["useful"] for s in run["steps"][run["prefix"]:]]
            order = ["parallel", "split"] if label == "code" else ["split", "parallel"]
            self.assertEqual([r["mode"] for r in data[label]], order + order[::-1])
            for row in data[label]:
                self.check_budget(row)
                actual, ns = zip(*row["samples"])
                self.assertEqual(list(actual), counts)
                self.assertGreater(min(ns), 0)
                self.assertEqual(row["ms"], mean(ns)/1e6)

    def test_metal_medians_exclude_warmup(self):
        rows = json.loads(Path("docs/results/projection-replay.json").read_text())["head"]
        self.assertEqual([r["mode"] for r in rows], ["base", "packed", "packed", "base"])
        for row in rows:
            self.check_budget(row)
            self.assertEqual(len(row["samples"]), 5)
            self.assertTrue(all(min(cpu, gpu) > 0 for cpu, gpu in row["samples"]))
            self.assertEqual(row["ms"], median(gpu for _, gpu in row["samples"]))

    def check_budget(self, row):
        memory = row["memory"]
        verify(memory)
        verify_readings(row["host"], memory["conditions"]["pair_swap_mib"])
        self.assertEqual(memory["conditions"]["swap_growth_mib"], 0)

    def test_whole_pages_preserve_the_uncovered_read_sequence(self):
        root = Path("docs/results")
        data = json.loads((root/"page-replay.json").read_text())
        control = json.loads((root/"projection-replay.json").read_text())
        self.check_budget(data["check"])
        self.assertEqual(data["check"]["samples"], 36)
        for label in ("code", "prose"):
            expected = [count for count, _ in control[label][0]["samples"]]
            order = ["original", "aligned"] if label == "code" else ["aligned", "original"]
            self.assertEqual([r["mode"] for r in data[label]], order + order[::-1])
            for row in data[label]:
                self.check_budget(row)
                actual, ns = zip(*row["samples"])
                self.assertEqual(list(actual), expected)
                self.assertGreater(min(ns), 0)
                self.assertEqual(row["ms"], mean(ns)/1e6)
