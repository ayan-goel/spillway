import unittest
import tempfile
from pathlib import Path

from bench.archive_pair import archive

from bench.pairs import score


class PairTests(unittest.TestCase):
    def test_matching_outputs(self):
        rows = [{"token": i, "ns": 250000000, "next": i+1} for i in range(64)]
        ref = [dict(row, ns=row["ns"]*2) for row in rows]
        self.assertEqual(score(rows, ref, list(range(64)), 10), (4, 2, 2))
        for bad in [rows[:-1], [dict(rows[0], token=3)] + rows[1:],
                    [dict(rows[0], ns=0)] + rows[1:], rows[:-1]+[dict(rows[-1], next=0)]]:
            with self.assertRaises(ValueError):
                score(bad, ref, list(range(64)), 10)

    def test_missing_process_does_not_publish_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "partial.json"
            with self.assertRaises(FileNotFoundError):
                archive(Path(temp), "synthetic", output)
            self.assertFalse(output.exists())

    def test_hybrid_pair_uses_eight_thread_reference_and_same_file(self):
        from bench.pairs import commands
        args = commands([7] * 64, 384, hybrid=True)
        self.assertEqual(args["native"][0], "build/pair-hybrid")
        self.assertEqual(args["reference"][0], "build/pair-reference8")
        self.assertEqual(args["reference"][1:], args["native"][1:])
        self.assertEqual(args["reference"][2], "384")

    def test_partial_offload_leaves_frozen_native_driver_unchanged(self):
        from bench.pairs import commands
        original = commands([3]*64, 384, True)
        for layers in (4, 12, 24, 41):
            pair = commands([3]*64, 384, True, layers=layers)
            self.assertEqual(pair["native"], original["native"])
            self.assertEqual(pair["reference"][0], f"build/context/pair-ref-{layers}")
            self.assertEqual(pair["reference"][1:], original["reference"][1:])
        for hybrid, layers in [(False, 4), (True, 42), (True, 99)]:
            with self.assertRaises(ValueError):
                commands([3]*64, 384, hybrid, layers=layers)

    def test_one_layer_control_uses_the_same_hybrid_binary(self):
        from bench.pairs import commands
        pair = commands([17]*64, 384, True, layers=1)
        self.assertEqual(pair["native"], commands([17]*64, 384, True)["native"])
        self.assertEqual(pair["reference"][0], "build/context/pair-ref-1")

    def test_monitored_cpu_replay(self):
        self.check_monitored("code-cpu-warning", 0)

    def test_monitored_output_head_replay(self):
        self.check_monitored("code-head-warning", 1)

    def test_deeper_metal_replays(self):
        self.check_monitored("code-metal-4", 4)
        self.check_monitored("code-metal-12", 12)

    def check_monitored(self, name, layers):
        import json
        from bench.archive_pair import verify_readings
        from bench.conditions import summary
        from bench.memory import verify
        data = json.loads(Path(f"docs/results/pairs/{name}.json").read_text())
        trace = json.loads(Path("docs/results/routes/code.json").read_text())
        self.assertEqual(data.get("metal_layers", 0), layers)
        if layers:
            self.assertEqual(data["metal_mib"], {1:397.86, 4:509.63, 12:812.11}[layers])
        baseline = data["host"][data["first"]][0]["swap"]
        for engine in ("native", "reference"):
            verify(data["memory"][engine])
            verify_readings(data["host"][engine], baseline)
        result = score(data["samples"]["native"], data["samples"]["reference"],
                       [row["token"] for row in trace], sum(row["prompt"] for row in trace))
        self.assertEqual(list(result), data["rates_and_ratio"])
        self.assertEqual(summary(data["memory"]), {"pressure": "warning", "swap_growth_mib": 0})

    def test_overlap_changes_only_native_schedule_for_any_placement(self):
        from bench.pairs import commands
        for layers in (0, 12, 24):
            control = commands([7]*64, 768, True, layers=layers)
            args = commands([7]*64, 768, True, layers=layers, overlap=True)
            self.assertEqual(args["native"][0], "build/tuned/pair-overlap")
            self.assertEqual(args["native"][1:], control["native"][1:])
            self.assertEqual(args["reference"], control["reference"])
        with self.assertRaises(ValueError):
            commands([7]*64, 768, overlap=True)
