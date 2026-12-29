import unittest
from bench.profile import report


class ProfileTests(unittest.TestCase):
    def test_excludes_prefill_and_retains_unattributed_time(self):
        data = [{"ns": 1000, "stage_ns": {"reads": 999}},
                {"ns": 100, "stage_ns": {"reads": 50}},
                {"ns": 200, "stage_ns": {"reads": 100}}]
        summary = report(data, 1)
        self.assertEqual(summary["reads"]["pct"], 50)
        self.assertEqual(summary["residual_overhead"]["mean_ms"], 0.000075)

    def test_rejects_overlap(self):
        with self.assertRaises(ValueError):
            report([{"ns": 100, "stage_ns": {"reads": 99, "output": 5}}], 0)
