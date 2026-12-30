from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from bench.host import Host
from bench.overlap import compare


class OverlapTests(TestCase):
    def test_reversed_order_and_mismatches(self):
        host = Host(True, 2, False, False, 60, 10)
        calls = []

        def run(label, mode, ready, *, root, baseline):
            calls.append(mode)
            self.assertEqual(ready(), host)
            self.assertEqual(baseline, 10)
            path = root/f"0-profile-{label}-{mode}-384"
            path.mkdir(parents=True)
            sample = dict(next=9, layers=[], issued=4, useful=3, misses=6)
            if label == "bad" and mode == "overlap":
                sample["useful"] = 2
            (path/"samples.json").write_text(json.dumps([sample]))
            conditions = dict(peak_pressure=2, swap_growth_mib=0)
            (path/"memory.json").write_text(json.dumps(dict(conditions=conditions)))
            return {"tokens_per_sec": 6 if mode == "hybrid" else 7}

        with TemporaryDirectory() as temp, patch("bench.overlap.ready_until", return_value=host), \
             patch("bench.overlap.profile", side_effect=run), patch("builtins.print"):
            root = Path(temp)
            result = compare(root/"good", "code", "overlap", 100)
            self.assertEqual(calls, ["overlap", "hybrid"])
            self.assertEqual(result["ratio"], 7/6)
            self.assertEqual(result["pressure"], "warning")
            with self.assertRaises(ValueError):
                compare(root/"bad", "bad", "hybrid", 100)
            self.assertFalse((root/"bad/comparison.json").exists())
