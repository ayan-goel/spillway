from unittest import TestCase
from bench.long import metrics, placement


class LongTests(TestCase):
    def sample(self, generated):
        return {"turns": [{"input": [1, 2], "output": generated, "ttft_ns": 100, "decode_ns": 200},
                          {"input": [5], "output": [8, 9], "ttft_ns": 200, "decode_ns": 100}]}

    def test_excludes_first_tokens_from_decode(self):
        record = self.sample([3, 4, 5])
        result = metrics(record, record, [[1, 2], [5]])
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["rates"], [1e7, 1e7])

    def test_refuses_mismatched_or_short_answers(self):
        data = self.sample([3, 4, 5])
        for bad in (self.sample([3, 4, 7]), self.sample([3, 4]), {"turns": []}):
            with self.assertRaises(ValueError):
                metrics(data, bad, [[1, 2], [5]])
        with self.assertRaises(ValueError):
            metrics(data, data, [[1, 2], [6]])

    def test_metal_claim_needs_real_offload(self):
        self.assertEqual(placement("offloaded 4/41 layers to GPU\n MTL0_Mapped model buffer size = 182.23 MiB\nCPU_Mapped model buffer size = 20803.41 MiB", 4), 182.23)
        for log in ("offloaded 0/41 layers to GPU", "offloaded 4/41 layers to GPU",
                    "offloaded 4/41 layers to GPU\n MTL0_Mapped model buffer size = 0.00 MiB"):
            with self.assertRaises(ValueError):
                placement(log, 4)

    def test_first_difference_reports_turn_and_output_position(self):
        from bench.long import difference
        a = self.sample([3, 4, 5])
        b = self.sample([3, 4, 5])
        self.assertIsNone(difference(a, b))
        b["turns"][1]["output"] = [8, 11]
        self.assertEqual(difference(a, b), (2, 2, 9, 11))
        b["turns"][1]["output"] = [8]
        self.assertEqual(difference(a, b), (2, 2, 9, None))
