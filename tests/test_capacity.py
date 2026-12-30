import json
from pathlib import Path
import unittest

from bench.capacity import inventory, private_slots


class CapacityTests(unittest.TestCase):
    def test_largest_fitting_capacity_accounts_for_other_applications(self):
        self.assertEqual(private_slots(8_000_000_000), 3157)
        self.assertEqual(private_slots(13_000_000_000), 1024)
        self.assertIsNone(private_slots(15_000_000_000))

    def test_only_the_demand_slots_contribute_to_reuse(self):
        trace = json.loads(Path("docs/results/routes/code.json").read_text())
        self.assertEqual(inventory(trace, 384)["misses"], 9330)
        large = inventory(trace, 3157)
        self.assertEqual(large["misses"], 2699)
        self.assertEqual(large["payload_bytes"], 6_000_017_408)
        self.assertEqual(large["requests"], 15680)
        with self.assertRaises(ValueError):
            inventory(trace, 11)
