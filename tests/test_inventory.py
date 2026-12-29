import unittest

from bench.inventory import routed_bytes


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [(f"blk.{layer}.ffn_{part}_exps.weight", (2048, 512, 256, 1), 256 * size)
                     for layer in range(40) for part, size in [("gate", 10), ("up", 10), ("down", 12)]]

    def test_counts_only_main_model_routed_weights(self):
        self.rows.extend([("blk.1.ffn_down_shexp.weight", (2048, 512, 1, 1), 100),
                          ("blk.40.ffn_down_exps.weight", (2048, 512, 256, 1), 1024)])
        self.assertEqual(routed_bytes(self.rows), 40 * 256 * 32)

    def test_missing_and_duplicate_projections(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                routed_bytes(rows)

    def test_rejects_invalid_expert_axis_or_stride(self):
        name, dims, size = self.rows[0]
        for shape, n in [((2048, 512, 128, 1), size), (dims, size + 1)]:
            with self.assertRaises(ValueError):
                routed_bytes([(name, shape, n)] + self.rows[1:])
