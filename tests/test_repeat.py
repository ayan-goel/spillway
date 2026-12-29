from unittest import TestCase
from bench.repeat import schedule, statistics_for


class RepeatTests(TestCase):
    def test_each_input_is_balanced(self):
        plan = list(schedule())
        self.assertEqual(len(plan), 16)
        for label in ("synthetic", "code", "prose", "math"):
            orders = [first for _, name, first in plan if name == label]
            self.assertEqual(orders.count("native"), 2)
            self.assertEqual(orders.count("reference"), 2)
            self.assertNotEqual(orders[0], orders[1])
        for i in range(4):
            self.assertEqual(len({name for turn, name, first in plan if turn == i}), 4)

    def test_compute_per_pair_ratios_and_stratify(self):
        runs = [("native", 5, 5), ("reference", 2, 1),
                ("native", 18, 6), ("reference", 12, 3)]
        result = statistics_for(runs)
        self.assertEqual(result["pairs"], 4)
        self.assertEqual(result["median_ratio"], 2.5)
        self.assertEqual(result["range"], [1, 4])
        self.assertEqual(result["by_order"], {"native": 2, "reference": 3})
        self.assertTrue(result["balanced"])
        self.assertFalse(statistics_for(runs[:3])["balanced"])
        with self.assertRaises(ValueError):
            statistics_for([("native", 1, 0)])

    def test_rejects_guarded_start_before_capture(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from bench.repeat import trial
        from bench.host import Host
        with TemporaryDirectory() as d, patch("bench.repeat.capture") as launch:
            for host in (Host(False, 1, False, False, 60, 0), Host(True, 2, False, False, 60, 0),
                         Host(True, 1, True, False, 60, 0)):
                with self.assertRaises(RuntimeError):
                    trial(Path(d), "code", "native", lambda baseline: host)
            launch.assert_not_called()
