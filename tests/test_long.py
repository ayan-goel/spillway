from unittest import TestCase
from bench.long import metrics, placement


class LongTests(TestCase):
    def sample(self, generated):
        return {"turns": [{"input": [1, 2], "output": generated, "position": 4, "ttft_ns": 100, "decode_ns": 200},
                          {"input": [5], "output": [8, 9], "position": 9, "ttft_ns": 200, "decode_ns": 100}]}

    def test_excludes_first_tokens_from_decode(self):
        record = self.sample([3, 4, 5])
        result = metrics(record, record, [[1, 2], [5]], 3)
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["rates"], [1e7, 1e7])

    def test_refuses_mismatched_or_short_answers(self):
        data = self.sample([3, 4, 5])
        for bad in (self.sample([3, 4, 7]), self.sample([3, 4]), {"turns": []}):
            with self.assertRaises(ValueError):
                metrics(data, bad, [[1, 2], [5]], 3)
        with self.assertRaises(ValueError):
            metrics(data, data, [[1, 2], [6]], 3)

    def test_metal_claim_needs_real_offload(self):
        selected = ("offloading output layer to GPU\noffloading 3 repeating layers to GPU\n"
                    "offloaded 4/41 layers to GPU\n")
        mapping = "MTL0_Mapped model buffer size = 182.23 MiB\nCPU_Mapped model buffer size = 20803.41 MiB"
        self.assertEqual(placement(selected + mapping, 4), 182.23)
        for log in ("offloaded 0/41 layers to GPU", selected, selected + mapping.replace("182.23", "0.00")):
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

    def test_standalone_rates_weight_steps_and_check_context(self):
        from bench.long import turn_rates
        sample = self.sample([3, 4, 5])
        # The capped answer leaves two pending IDs. An early stop in
        # turn two includes one final, non-visible model step.
        sample["turns"][1]["decode_ns"] = 50
        measured = turn_rates(sample, [[1, 2], [5]], 3)
        self.assertEqual(measured["steps"], 3)
        self.assertEqual(measured["tokens_per_sec"], 12e6)
        self.assertEqual(measured["per_turn"], [1e7, 2e7])
        for change in (dict(position=8), dict(decode_ns=0), dict(output=[7, 8, 9, 10]),
                       dict(input=[7]), dict(output=[248046, 8])):
            bad = dict(turns=[sample["turns"][0], dict(sample["turns"][1], **change)])
            with self.subTest(change=change), self.assertRaises(ValueError):
                turn_rates(bad, [[1, 2], [5]], 3)

    def test_published_native_trial_recomputes(self):
        from bench.long import turn_rates
        import json
        from pathlib import Path
        data = json.loads(Path("docs/results/queue-native-128.json").read_text())
        prompts = [list(map(int, ids.split(","))) for ids in data["host"][0]["args"][4:]]
        self.assertEqual(turn_rates(data["sample"], prompts, data["limit"]), data["metrics"])

    def test_one_layer_requires_output_head_without_repeating_layers(self):
        base = ("offloaded 1/41 layers to GPU\nMTL0_Mapped model buffer size = 397.86 MiB\n"
                "CPU_Mapped model buffer size = 20587.78 MiB\n")
        with self.assertRaises(ValueError):
            placement(base, 1)
        self.assertEqual(placement(base + "offloading output layer to GPU\noffloading 0 repeating layers to GPU", 1), 397.86)
        with self.assertRaises(ValueError):
            placement(base + "offloading output layer to GPU\noffloading 1 repeating layers to GPU", 1)

    def test_observed_placement_does_not_imply_completed_inference(self):
        import json
        from pathlib import Path
        cases = json.loads(Path("docs/results/metal-placement.json").read_text())
        self.assertEqual({r["layers"] for r in cases}, {1, 4})
        for row in cases:
            self.assertEqual(placement("\n".join(row["placement_log"]), row["layers"]), row["metal_mib"])
            self.assertEqual(row["pressure"][-1], 2)
            self.assertTrue(row["cleanup"]["reaped"])
            self.assertNotIn("rates", row)

    def test_held_out_conversations_reproduce_each_measured_pair(self):
        import json
        from pathlib import Path
        from bench.archive_pair import verify_readings
        from bench.conditions import summary
        from bench.memory import verify
        for label, first in [("orchard", "reference"), ("library", "native")]:
            trial = json.loads(Path(f"docs/results/{label}-cpu-matched.json").read_text())
            self.assertEqual(trial["first"], first)
            host = trial["host"]
            prompts = [list(map(int, arg.split(","))) for arg in host[first][0]["args"][4:]]
            for name in ("native", "reference"):
                verify_readings(host[name], host[first][0]["swap"])
                verify(trial["memory"][name])
                turns = trial["samples"][name]["turns"]
                self.assertEqual([len(t["output"]) for t in turns], [128, 128])
            measured = metrics(trial["samples"]["native"], trial["samples"]["reference"], prompts, 128)
            self.assertEqual(measured["steps"], 254)
            for key, value in {**measured, **summary(trial["memory"])}.items():
                self.assertEqual(trial[key], value)

    def test_all_dense_layers_still_require_cpu_expert_storage(self):
        log = ("offloaded 41/41 layers to GPU\noffloading output layer to GPU\n"
               "offloading 40 repeating layers to GPU\nMTL0_Mapped model buffer size = 1900 MiB\n"
               "CPU_Mapped model buffer size = 18560 MiB")
        self.assertEqual(placement(log, 41), 1900)
        for bad in (log.replace("40 repeating", "39 repeating"), log.replace("18560", "18000"),
                    log.replace("output layer", "unknown")):
            with self.assertRaises(ValueError):
                placement(bad, 41)

    def test_b13791_full_offload_summary_needs_all_individual_assignments(self):
        import json
        from pathlib import Path
        data = json.loads(Path("docs/results/metal-41-swap-stop.json").read_text())
        log = "\n".join(data["placement_log"])
        self.assertAlmostEqual(placement(log, 41), 1910.26)
        self.assertTrue(data["cleanup"]["reaped"])
        self.assertFalse(data["paired"])
        self.assertNotIn("rates", data)
        for bad in (log.replace("device MTL0", "device CPU", 1),
                    log.replace("layer   0 assigned", "layer   1 assigned"),
                    log.replace("39 repeating", "38 repeating"),
                    log.replace("41/41", "40/41")):
            with self.assertRaises(ValueError):
                placement(bad, 41)

    def test_overlap_uses_the_same_turns_and_reference(self):
        from bench.long import turn_commands
        prompts = [[11, 22], [33, 44]]
        args = turn_commands(prompts, 12, 128, 768, True)
        self.assertEqual(args["native"][0], "build/tuned/turn-overlap")
        self.assertEqual(args["reference"][0], "build/context/turn-ref-12")
        self.assertEqual(args["native"][1:], args["reference"][1:])
        self.assertEqual(args["native"][2:], ["768", "128", "11,22", "33,44"])
        original = turn_commands(prompts, 0, 128)
        self.assertEqual(original["native"][0], "build/context/turn-native")
        self.assertEqual(original["native"][2], "384")
