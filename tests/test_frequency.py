import unittest
from bench.frequency import simulate


class FrequencyTests(unittest.TestCase):
    def test_keeps_reused_choices_across_layer_scans(self):
        rows = [{"layers": [[0,1,2,3,4,5,6,7], [0,1,2,3,4,5,6,7]]} for _ in range(6)]
        # The two layers use disjoint keys. With eight slots one layer has
        # to evict the other, regardless of the retention heuristic.
        self.assertEqual(simulate(rows,8),[16]*6)
        self.assertEqual(simulate(rows,16),[16]+[0]*5)

    def test_do_not_consult_future_routes(self):
        rows = [{"layers": [list(range(i, i+8))]} for i in range(20)]
        self.assertEqual(simulate(rows,9)[:10],simulate(rows[:10],9))
        with self.assertRaises(ValueError):
            simulate(rows,7)

    def test_miss_plan_preserves_order_and_layer_identity(self):
        from bench.frequency import miss_plan
        a = list(range(8))
        b = [8, 5, 6, 7, 4, 2, 10, 0]
        rows = [{"layers": [a, a]}, {"layers": [b, a]}]
        self.assertEqual(list(miss_plan(rows, 18)), [[a, a], [[8, 10], []]])

    def test_physical_plan_matches_published_misses(self):
        import json
        from pathlib import Path
        from bench.storage import retention_plan
        root = Path("docs/results")
        expected = json.loads((root/"frequency.json").read_text())
        for label, cases in expected.items():
            rows = json.loads((root/f"routes/{label}.json").read_text())
            for mode, key in [("lru", "lru_misses"), ("frequency", "aged_misses")]:
                plan = retention_plan(rows, mode)
                self.assertEqual(320*len(plan), cases["96"]["requests"])
                self.assertEqual(sum(len(layer) for step in plan for layer in step),
                                 cases["96"][key])
        with self.assertRaises(ValueError):
            retention_plan(rows, "oracle")

    def test_archived_replay_matches_each_step_and_duration(self):
        import json
        from pathlib import Path
        from bench.storage import retention_plan
        from bench.archive_pair import verify_readings
        root = Path("docs/results")
        data = json.loads((root/"retention-io-96.json").read_text())
        self.assertEqual(list(data), ["code-lru", "code-frequency", "prose-frequency", "prose-lru"])
        baseline = data["code-lru"]["host"][0]["swap"]
        for key, run in data.items():
            label, policy = key.split("-")
            rows = json.loads((root/f"routes/{label}.json").read_text())
            plan = retention_plan(rows, policy)
            verify_readings(run["host"], baseline)
            counts, times = zip(*run["samples"])
            self.assertEqual(list(counts), [sum(map(len, step)) for step in plan])
            self.assertEqual(sum(counts), run["misses"])
            self.assertTrue(all(t > 0 for t in times))
            self.assertAlmostEqual(sum(times)/len(times)/1e6, run["ms"])
