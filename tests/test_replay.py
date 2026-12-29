import unittest

from bench.replay import misses, slots


class ReplayTests(unittest.TestCase):
    def test_working_set(self):
        requests = [1, 2, 3, 1, 2, 3]
        self.assertEqual(misses(requests, 3, "lru"), [1, 1, 1, 0, 0, 0])
        self.assertEqual(misses(requests, 2, "lru"), [1] * 6)
        self.assertEqual(misses(requests, 2, "oracle"), [1, 1, 1, 0, 1, 0])

    def test_layer_identity_and_eviction(self):
        self.assertEqual(misses([0, 256, 0], 1, "lru"), [1, 1, 1])
        self.assertEqual(misses([0, 256, 0], 2, "lru"), [1, 1, 0])
        self.assertEqual(slots(1), 564)
