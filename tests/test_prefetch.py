import unittest
from bench.prefetch import validate


class PrefetchTest(unittest.TestCase):
    def test_strict_route_and_output_check(self):
        ref = [{"token": 10, "prompt": False, "layers": [[0, 1]], "next": 3}]
        row = {"next": 3, "layers": [[0, 1]], "issued": 2, "useful": 1, "misses": 1, "ns": 100}
        validate(ref, [row])
        for change in [dict(next=2), dict(layers=[[1, 0]]), dict(issued=0), dict(misses=0), dict(ns=0)]:
            with self.assertRaises(ValueError):
                validate(ref, [dict(row, **change)])
