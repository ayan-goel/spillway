import unittest
from bench.prefix import path_to_difference


class PrefixTests(unittest.TestCase):
    def test_capped_tail_and_marker_consumed_once(self):
        a = {"turns": [{"input": [7, 8], "output": [1, 2, 3]}, {"input": [9], "output": [4, 5, 6]}]}
        b = {"turns": [a["turns"][0], {"input": [9], "output": [4, 11, 12]}]}
        path, expected = path_to_difference(a, b, 3)
        self.assertEqual(path, ["i7", "s8", "s1", "s2", "i3", "i248046", "s9", "s4"])
        self.assertEqual(expected, {"native":[1,2,3,4,5], "reference":[1,2,3,4,11]})

    def test_early_end_has_no_unconsumed_tail(self):
        a = {"turns": [{"input": [5], "output": [6]}, {"input": [7, 8], "output": [9]}]}
        b = {"turns": [a["turns"][0], {"input": [7, 8], "output": [10]}]}
        self.assertEqual(path_to_difference(a,b,3)[0], ["s5","s6","i248046","i7","s8"])
        with self.assertRaises(ValueError):
            path_to_difference(a,a,3)
        b["turns"][1]["input"] = [3]
        with self.assertRaises(ValueError):
            path_to_difference(a,b,3)

    def test_archived_split_rejects_speed_ratio_and_ends_at_same_input(self):
        import json
        from pathlib import Path
        from bench.long import metrics
        from bench.memory import verify
        from bench.conditions import summary
        from bench.archive_pair import verify_readings
        data = json.loads(Path("docs/results/queue-cpu-split.json").read_text())
        a, b = [data["samples"][k] for k in ("native", "reference")]
        prompts = [t["input"] for t in a["turns"]]
        for name in ("native", "reference"):
            verify(data["memory"][name])
            verify_readings(data["host"][name], data["host"][data["first"]][0]["swap"])
        self.assertEqual(summary(data["memory"]), {"pressure": "warning", "swap_growth_mib": 0})
        with self.assertRaisesRegex(ValueError, "turn 2, token 104"):
            metrics(a, b, prompts, 128)
        path, expected = path_to_difference(a, b, 128)
        self.assertEqual((len(path), path[-1]), (316, "s2972"))
        self.assertEqual(expected["native"][:-1], expected["reference"][:-1])
        self.assertEqual(len(expected["native"]), 232)
        self.assertEqual((expected["native"][-1],expected["reference"][-1]), (1501,94197))

    def test_repaired_scores_and_independent_generation(self):
        import json
        from pathlib import Path
        from bench.long import metrics
        from bench.memory import verify
        from bench.archive_pair import verify_readings
        from bench.conditions import summary
        root = Path("docs/results")
        before = json.loads((root/"queue-prefix-before.json").read_text())
        after = json.loads((root/"queue-prefix-after.json").read_text())
        verify(after["memory"])
        self.assertEqual(len(after["scores"]), 232)
        self.assertEqual(after["scores"], before["scores"]["reference"])

        data = json.loads((root/"queue-cpu-matched.json").read_text())
        baseline = data["host"][data["first"]][0]["swap"]
        for name in ("native", "reference"):
            verify_readings(data["host"][name], baseline)
            verify(data["memory"][name])
        prompts = [list(map(int, arg.split(","))) for arg in data["host"]["reference"][0]["args"][4:]]
        result = metrics(data["samples"]["native"], data["samples"]["reference"], prompts, 128)
        self.assertEqual(result["steps"], 254)
        for k, v in {**result, **summary(data["memory"])}.items():
            self.assertEqual(data[k], v)
