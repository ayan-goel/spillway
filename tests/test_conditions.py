from dataclasses import asdict
import unittest
from bench.conditions import Conditions, validate


class ConditionTests(unittest.TestCase):
    def test_warning_and_transient_swap_growth_are_retained(self):
        c = Conditions()
        for level, swap in [(1, 100), (2, 112), (1, 99)]:
            c.observe(True, level, swap)
        self.assertEqual(c.label, "warning")
        self.assertEqual(c.peak_pressure, 2)
        self.assertEqual(c.swap_growth_mib, 12)
        self.assertEqual(c.swap_last_mib, 99)
        validate(asdict(c))
        for change in [dict(label="normal"), dict(swap_growth_mib=256), dict(peak_pressure=4)]:
            with self.assertRaises(ValueError):
                validate(dict(asdict(c), **change))

    def test_critical_battery_and_swap_still_stop(self):
        for event in [(True, 4, 10), (True, 0, 10), (False, 2, 10), (True, 2, 266)]:
            c = Conditions()
            c.observe(True, 2, 10)
            with self.assertRaises(RuntimeError):
                c.observe(*event)

    def test_pair_baseline_cannot_hide_growth_in_second_process(self):
        for baseline in (10, 300):
            c = Conditions(pair_swap_mib=baseline)
            c.observe(True, 1, 100)
            with self.assertRaises(RuntimeError):
                c.observe(True, 2, min(100, baseline)+256)
