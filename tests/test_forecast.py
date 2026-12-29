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
