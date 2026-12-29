import unittest
from bench.isolated import single_decode, single_rate


class IsolatedTests(unittest.TestCase):
    def test_preserves_context_for_independent_runs(self):
        args = single_decode()
        for key, value in (("-n", "64"), ("-p", "0"), ("-r", "1"), ("-dev", "none")):
            self.assertEqual(args[args.index(key)+1], value)

    def test_accepts_only_one_complete_cpu_timing(self):
        row = dict(n_prompt=0, n_gen=64, n_gpu_layers=0, samples_ns=[16_000_000_000])
        self.assertEqual(single_rate([row]), 4)
        for bad in [[], [row, row], [dict(row, samples_ns=[])], [dict(row, n_gpu_layers=99)],
                    [dict(row, n_gen=16)], [dict(row, samples_ns=[0])]]:
            with self.assertRaises(ValueError):
                single_rate(bad)
