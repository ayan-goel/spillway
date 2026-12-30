import unittest

from bench.placement_check import compare_scores


class PlacementTests(unittest.TestCase):
    def test_scores_must_reproduce_both_saved_paths(self):
        a = {"position": 1, "best": 3, "score": 10.5, "second": 8, "runner_up": 10, "hash": "a"}
        b = dict(a, best=8, score=10.1, second=3, hash="b")
        self.assertEqual(compare_scores([a], [b], [3], [8]), [1])
        for changed in ([], [dict(b, position=2)], [dict(b, score=9)], [a]):
            with self.assertRaises(ValueError):
                compare_scores([a], changed, [3], [8])

    def test_common_input_can_preserve_argmax_after_numeric_drift(self):
        a = {"position": 1, "best": 3, "score": 10.5, "second": 8, "runner_up": 10, "hash": "a"}
        self.assertEqual(compare_scores([a], [dict(a, hash="b")], [3], [3]), [])

    def test_unpaired_capture_contains_both_differences(self):
        import json
        from pathlib import Path
        from bench.archive_pair import verify_readings
        from bench.memory import verify
        root = Path("docs/results")
        r = json.loads((root/"code-metal-24-reference.json").read_text())
        cpu = json.loads((root/"pairs/code-cpu-warning.json").read_text())["samples"]["reference"]
        verify(r["memory"])
        verify_readings(r["host"], r["host"][0]["swap"])
        self.assertFalse(r["paired"])
        self.assertNotIn("ratio", r)
        self.assertEqual([a["token"] for a in cpu], [b["token"] for b in r["samples"]])
        diff = [i for i,(a,b) in enumerate(zip(cpu,r["samples"],strict=True),1) if a["next"] != b["next"]]
        self.assertEqual(diff, [4,31])
        self.assertEqual(diff, r["different_choices"])

    def test_independent_reference_diagnostic_reproduces_split(self):
        import json
        from pathlib import Path
        from bench.archive_pair import verify_readings
        from bench.conditions import summary
        from bench.memory import verify
        root = Path("docs/results")
        evidence = json.loads((root/"code-placement-scores.json").read_text())
        cpu = json.loads((root/"pairs/code-cpu-warning.json").read_text())["samples"]["reference"]
        gpu = json.loads((root/"code-metal-24-reference.json").read_text())["samples"]
        for name in ("0", "24"):
            verify(evidence["memory"][name])
            records = evidence["host"][name]
            verify_readings(records, evidence["host"]["0"][0]["swap"])
            self.assertEqual(records[0]["args"][2:], [f"s{r['token']}" for r in cpu[:31]])
        self.assertEqual(summary(evidence["memory"]), {"pressure": "warning", "swap_growth_mib": 0})
        self.assertEqual(compare_scores(evidence["scores"]["0"], evidence["scores"]["24"],
                         [r["next"] for r in cpu[:31]], [r["next"] for r in gpu[:31]]), [4, 31])
