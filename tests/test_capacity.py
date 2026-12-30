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

    def test_mapped_cache_profile_uses_four_predictive_slots(self):
        from bench.profile import check_retention
        trace = [{"layers":[list(range(8)), list(range(8))]}]*2
        check_retention(trace, [{"misses":16},{"misses":16}],16,"mapped")
        with self.assertRaises(ValueError):
            check_retention(trace, [{"misses":16},{"misses":0}],16,"mapped")

    def test_different_cache_budgets_may_change_reads_but_never_tokens(self):
        from bench.capacity import verify_path
        trace = json.loads(Path('docs/results/routes/code.json').read_text())
        cpu = json.loads(Path('docs/results/pairs/code-cpu-warning.json').read_text())['samples']['reference']
        rows = [dict(next=r["next"],layers=t["layers"]) for r,t in zip(cpu,trace)]
        verify_path("code",rows)
        rows[0]["next"] += 1
        with self.assertRaises(ValueError):
            verify_path("code",rows)
