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

    def test_schedule_uses_prompt_for_warmup_only(self):
        from bench.replay import schedule
        rows = [{"token": 1, "prompt": i == 0,
                 "layers": [list(range(8)) for _ in range(40)]} for i in range(64)]
        rows[-1]["layers"][39][-1] = 11
        plan = schedule(rows, 6)
        self.assertEqual(len(plan), 63)
        self.assertEqual(plan[-1][-1], [11])
        self.assertEqual(sum(len(ids) for step in plan for ids in step), 1)

    def test_synthetic_starts_with_empty_cache(self):
        from bench.replay import schedule
        rows = [{"token": 1, "prompt": False, "layers": [list(range(8)) for _ in range(40)]}
                for _ in range(64)]
        plan = schedule(rows, 6)
        self.assertEqual(len(plan), 64)
        self.assertEqual(sum(map(len, plan[0])), 320)
        self.assertEqual(sum(map(len, plan[1])), 0)
