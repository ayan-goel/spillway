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
