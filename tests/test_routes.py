from copy import deepcopy
import unittest

from bench.routes import validate


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"token": 1, "layers": [list(range(8)) for _ in range(40)]} for _ in range(64)]

    def test_complete(self):
        validate(self.rows)

    def test_bad_paths(self):
        for invalid in ([-1] + list(range(7)), list(range(7)), [1]*8, list(range(7)) + [256]):
            rows = deepcopy(self.rows)
            rows[0]["layers"][0] = invalid
            with self.assertRaises(ValueError):
                validate(rows)
        self.rows[-1]["layers"].pop()
        for rows in [[], self.rows, self.rows[:-1]]:
            with self.assertRaises(ValueError):
                validate(rows)
