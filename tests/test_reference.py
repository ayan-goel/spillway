from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench.host import Host
from bench.reference import command, measure, summarize


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.pp = {"n_prompt": 128, "n_gen": 0, "samples_ns": [10**9] * 3}
        self.tg = {"n_prompt": 0, "n_gen": 64, "samples_ns": [10**9, 4*10**9, 2*10**9]}

    def test_synthetic_rates_stay_separate(self):
        scores = summarize([self.tg, self.pp])
        self.assertEqual(scores["pp128"]["median"], 128)
        self.assertEqual(scores["tg64"], {"min": 16, "median": 32, "max": 64})

    def test_incomplete_or_mixed_results_fail(self):
        for rows in ([self.pp], [self.tg, self.tg], [self.pp, dict(self.tg, n_prompt=1)],
                     [self.pp, dict(self.tg, samples_ns=[0, 1, 2])],
                     [self.pp, dict(self.tg, samples_ns=[1, 2])]):
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_decode_only_is_explicit_and_preserves_sequence_length(self):
        args = command("qwen", decode_only=True)
        for flag, value in (("-p", "0"), ("-b", "1"), ("-ub", "1"), ("-n", "64"), ("-r", "3")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn("--progress", args)
        self.assertEqual(summarize([self.tg], decode_only=True)["tg64"]["median"], 32)
        for rows in ([], [self.pp], [self.pp, self.tg], [self.tg, self.tg]):
            with self.assertRaises(ValueError):
                summarize(rows, decode_only=True)
        with self.assertRaises(ValueError):
            summarize([self.tg])

    def test_cpu_fallback_changes_placement_only(self):
        mixed = command("qwen", decode_only=True)
        cpu = command("qwen", decode_only=True, cpu_only=True)
        for flag, expected in (("-dev", "none"), ("-ngl", "0"), ("-nkvo", "1"), ("-nopo", "1")):
            self.assertEqual(cpu[cpu.index(flag) + 1], expected)
        for flag in ("-m", "-p", "-n", "-t", "-b", "-ub", "-r", "-lm", "--repack"):
            self.assertEqual(cpu[cpu.index(flag) + 1], mixed[mixed.index(flag) + 1])
        self.assertEqual(mixed[mixed.index("-ngl") + 1], "99")

    def test_cpu_expert_placement(self):
        for model, layers in (("small", "0"), ("gemma", "0"), ("qwen", "40")):
            args = command(model)
            self.assertEqual(args[args.index("-ncmoe") + 1], layers)

    def test_oversized_model_avoids_extra_cpu_weight_copies(self):
        for model, repack in (("small", "1"), ("gemma", "1"), ("qwen", "0")):
            args = command(model)
            self.assertEqual(args[args.index("--repack") + 1], repack)

    def test_successful_run_keeps_raw_samples(self):
        host = Host(True, 1, False, False, 50, 0)
        rows = [self.pp, self.tg]
        with tempfile.TemporaryDirectory() as temp, patch.object(Host, "read", return_value=host):
            args = [sys.executable, "-c", f"print({json.dumps(rows)!r})"]
            scores = measure(args, Path(temp), host)
            self.assertEqual(scores, summarize(rows))
            self.assertEqual(json.loads((Path(temp) / "samples.json").read_text()), rows)

    def test_plain_text_capture_keeps_output_out_of_timing_json(self):
        from bench.reference import capture
        host = Host(True, 1, False, False, 50, 0)
        with tempfile.TemporaryDirectory() as temp, patch.object(Host, "read", return_value=host):
            args = [sys.executable, "-c", "print('Paris')"]
            output = capture(args, Path(temp), host, plain_text=True)
            self.assertEqual(output, "Paris\n")
            self.assertFalse((Path(temp) / "samples.json").exists())

    def test_pressure_terminates_only_the_owned_child(self):
        host = Host(True, 1, False, False, 50, 0)
        with tempfile.TemporaryDirectory() as temp, patch.object(Host, "read", return_value=replace(host, pressure=4)):
            with patch("bench.reference.subprocess.Popen") as launch:
                child = launch.return_value
                child.pid = 123
                child.wait.side_effect = [subprocess.TimeoutExpired("dummy", 2), -15]
                child.poll.return_value = None
                with self.assertRaisesRegex(RuntimeError, "memory pressure"):
                    measure(["dummy"], Path(temp), host)
                child.terminate.assert_called_once_with()
                child.wait.assert_called_with(timeout=5)

    def test_interrupted_run_reaps_child(self):
        host = Host(True, 1, False, False, 50, 0)
        with tempfile.TemporaryDirectory() as temp, patch.object(Host, "read", return_value=host):
            args = [sys.executable, "-c", "import time; time.sleep(30)"]
            with self.assertRaisesRegex(RuntimeError, "time limit"):
                measure(args, Path(temp), host, timeout=0.1)
            self.assertTrue((Path(temp) / "host.jsonl").exists())

    def test_failed_process_is_not_scored(self):
        host = Host(True, 1, False, False, 50, 0)
        with tempfile.TemporaryDirectory() as temp, patch.object(Host, "read", return_value=host):
            with self.assertRaises(subprocess.CalledProcessError):
                measure([sys.executable, "-c", "raise SystemExit(1)"], Path(temp), host)

    def test_cpu_driver_skips_unused_metal_registration_only_in_its_child(self):
        import os
        from bench.reference import capture
        host = Host(True, 1, False, False, 60, 1)
        with tempfile.TemporaryDirectory() as folder, patch.object(Host, "read", return_value=host), \
             patch.dict(os.environ, {"GGML_METAL_DEVICES": "1"}):
            for name, expected in (("pair-reference8", "0"), ("turn-ref-0", "0"),
                                   ("prefix-reference", "0"), ("score-ref-0", "0"), ("score-ref-24", "1"),
                                   ("pair-ref-1", "1"), ("pair-hybrid", "1")):
                root = Path(folder)/name
                root.mkdir()
                program = root/name
                program.write_text('#!/bin/sh\nprintf "%s" "$GGML_METAL_DEVICES"\n')
                program.chmod(0o700)
                self.assertEqual(capture([str(program)], root, host, plain_text=True), expected)
                self.assertEqual(os.environ["GGML_METAL_DEVICES"], "1")
                first = json.loads((root/"host.jsonl").read_text().splitlines()[0])
                self.assertEqual(first.get("ggml_metal_devices"), 0 if expected == "0" else None)

    def test_capture_accepts_scripted_interactive_turns(self):
        from bench.reference import capture
        host = Host(True, 1, False, False, 60, 0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(Host, "read", return_value=host):
            p = Path(tmp)
            (p/"turns.txt").write_text("first\nsecond\n/quit\n")
            args = [sys.executable, "-c", "import sys; print(sys.stdin.read(),end='')"]
            with (p/"turns.txt").open() as stream:
                self.assertEqual(capture(args, p, host, stdin=stream, plain_text=True),
                                 "first\nsecond\n/quit\n")
