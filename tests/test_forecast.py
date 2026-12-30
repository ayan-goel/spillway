import unittest
from bench.forecast import evaluate


class ForecastTests(unittest.TestCase):
    def test_only_uncached_predictions_count(self):
        # A resident prediction need not be fetched. Wrong guesses do not
        # change eviction order, even if a later token requests the same key.
        rows = [{"layers": [[0, 1]], "forecast": [[0, 3]]},
                {"layers": [[1, 3]], "forecast": [[1, 3]]}]
        self.assertEqual(evaluate(rows, 2, 2), (3, 3, 2))

    def test_prefix_warms_without_counting(self):
        rows = [{"layers": [[0, 1]], "forecast": [[0, 3]]},
                {"layers": [[1, 3]], "forecast": [[1, 3]]}]
        self.assertEqual(evaluate(rows, 2, 1, prefix=1), (1, 0, 0))

    def test_only_uncovered_misses_remain_in_router_order(self):
        from bench.forecast import replay
        rows = [{"layers": [[1, 2], [1, 2]], "forecast": [[1, 7], [2, 3]]},
                {"layers": [[1, 5, 3, 6], [2, 4]], "forecast": [[1, 3], [4, 5]]}]
        warm, step = replay(rows, 8, 2)
        self.assertEqual(warm, (4, 4, 2, [[2], [1]]))
        self.assertEqual(step, (4, 3, 2, [[5, 6], []]))

    def test_resident_guess_evicted_before_use_is_a_demand_read(self):
        from bench.forecast import replay
        rows = [{"layers": [[1, 2]], "forecast": [[1, 2]]},
                {"layers": [[3, 1]], "forecast": [[1, 3]]}]
        self.assertEqual(list(replay(rows, 2, 2))[-1], (2, 1, 1, [[1]]))

    def test_storage_replay_excludes_prompt_and_rejects_route_changes(self):
        from bench.storage import demand_plan
        trace = [{"prompt": i == 0, "layers": [list(range(8)) for _ in range(40)]}
                 for i in range(64)]
        rows = [dict(layers=r["layers"], forecast=r["layers"]) for r in trace]
        plan = demand_plan(trace, rows, 384)
        self.assertEqual(len(plan), 63)
        self.assertTrue(all(step == [[] for _ in range(40)] for step in plan))
        rows[0] = dict(rows[0], layers=rows[0]["layers"][::-1])
        rows[0]["layers"][0] = list(reversed(range(8)))
        with self.assertRaises(ValueError):
            demand_plan(trace, rows, 384)
