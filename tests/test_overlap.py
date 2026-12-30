from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from bench.host import Host
from bench.overlap import compare


class OverlapTests(TestCase):
    def test_reversed_order_and_mismatches(self):
        host = Host(True, 2, False, False, 60, 10)
        calls = []

        def run(label, mode, ready, *, root, baseline):
            calls.append(mode)
            self.assertEqual(ready(), host)
            self.assertEqual(baseline, 10)
            path = root/f"0-profile-{label}-{mode}-384"
            path.mkdir(parents=True)
            sample = dict(next=9, layers=[], issued=4, useful=3, misses=6)
            if label == "bad" and mode == "overlap":
                sample["useful"] = 2
            (path/"samples.json").write_text(json.dumps([sample]))
            conditions = dict(peak_pressure=2, swap_growth_mib=0)
            (path/"memory.json").write_text(json.dumps(dict(conditions=conditions)))
            return {"tokens_per_sec": 6 if mode == "hybrid" else 7}

        with TemporaryDirectory() as temp, patch("bench.overlap.ready_until", return_value=host), \
             patch("bench.overlap.profile", side_effect=run), patch("builtins.print"):
            root = Path(temp)
            result = compare(root/"good", "code", "overlap", 100)
            self.assertEqual(calls, ["overlap", "hybrid"])
            self.assertEqual(result["ratio"], 7/6)
            self.assertEqual(result["pressure"], "warning")
            with self.assertRaises(ValueError):
                compare(root/"bad", "bad", "hybrid", 100)
            self.assertFalse((root/"bad/comparison.json").exists())

    def test_all_four_replays_preserve_work_and_improve_routed_time(self):
        from bench.conditions import summary
        from bench.memory import verify
        from bench.profile import report, check_retention
        from bench.archive_pair import verify_readings
        root = Path("docs/results")
        results = json.loads((root/"overlap-384.json").read_text())
        self.assertEqual([(r["label"], r["first"]) for r in results],
                         [("code","hybrid"), ("prose","overlap"), ("prose","hybrid"), ("code","overlap")])
        for result in results:
            trace = json.loads((root/"routes"/(result["label"]+".json")).read_text())
            prefix = sum(r["prompt"] for r in trace)
            runs = result["runs"]
            for key, value in summary(result["memory"]).items():
                self.assertEqual(result[key], value)
            for mode, run in runs.items():
                verify(result["memory"][mode])
                verify_readings(run["host"], runs[result["first"]]["host"][0]["swap"])
                rows = run["steps"]
                check_retention(trace, rows, 384, mode)
                stages = report(rows, prefix)
                self.assertEqual(sum(stages[k]["mean_ms"] for k in ("reads","experts","overlap")),
                                 run["routed_ms"])
                self.assertEqual((64-prefix)*1e9/sum(r["ns"] for r in rows[prefix:]), run["tokens_per_sec"])
            # Routes were checked against the full trace during capture. Only
            # counters and predictions are duplicated in the compact archive.
            for a,b in zip(runs["hybrid"]["steps"], runs["overlap"]["steps"], strict=True):
                for field in ("next", "misses", "issued", "useful"):
                    self.assertEqual(a[field], b[field])
            self.assertLess(runs["overlap"]["routed_ms"], runs["hybrid"]["routed_ms"])
            self.assertEqual(result["ratio"], runs["overlap"]["tokens_per_sec"]/runs["hybrid"]["tokens_per_sec"])

    def test_overlap_option_reaches_standalone_driver(self):
        from bench.check_text import check
        with patch("bench.check_text.Host.read", return_value=Host(True, 1, False, False, 60, 0)), \
             patch("bench.check_text.Path.mkdir"), patch("builtins.print"), \
             patch("bench.check_text.capture", return_value="Paris") as call:
            check("chat", "--prefetch", "--metal-head", "--overlap")
            self.assertIn("--overlap", call.call_args.args[0])

    def test_interactive_reset_must_repeat_first_response(self):
        from bench.check_chat import check
        evidence = json.loads(Path("docs/results/queue-cpu-matched.json").read_text())
        outputs = [json.dumps(t["output"]) for t in evidence["samples"]["reference"]["turns"]]
        with TemporaryDirectory() as tmp, patch("bench.check_chat.capture") as run:
            run.return_value = "\n".join([*outputs, outputs[0]])
            self.assertEqual(check("queue", Path(tmp)/"ok", lambda: None), 384)
            run.return_value = "\n".join([*outputs, outputs[1]])
            with self.assertRaises(ValueError):
                check("queue", Path(tmp)/"bad", lambda: None)

    def test_standalone_cli_record_matches_reference_and_reset(self):
        from bench.memory import verify
        from bench.archive_pair import verify_readings
        root = Path("docs/results")
        actual = json.loads((root/"interactive-overlap.json").read_text())
        fixture = json.loads((root/"queue-cpu-matched.json").read_text())
        first, second = fixture["samples"]["reference"]["turns"]
        self.assertEqual(actual["replies"], [first["output"], second["output"], first["output"]])
        verify(actual["memory"])
        verify_readings(actual["host"], actual["host"][0]["swap"])
        for flag in ("--interactive", "--prefetch", "--metal-head", "--overlap"):
            self.assertIn(flag, actual["host"][0]["args"])

    def test_large_cache_cli_repeats_first_reply_after_reset(self):
        from bench.memory import verify
        from bench.archive_pair import verify_readings
        root = Path("docs/results")
        data = json.loads((root/"interactive-shared.json").read_text())
        prior = json.loads((root/"queue-cpu-matched.json").read_text())
        first, second = prior["samples"]["reference"]["turns"]
        self.assertEqual(data["replies"], [first["output"], second["output"], first["output"]])
        verify(data["memory"])
        verify_readings(data["host"], 0)
        self.assertEqual(data["memory"]["conditions"]["label"], "normal")
        self.assertEqual(data["memory"]["conditions"]["swap_growth_mib"], 0)
        self.assertEqual(data["host"][0]["args"][2:],
                         ["--slots","3156","--overlap","--prefetch","--metal-head",
                          "--tokens","128","--ids","--interactive"])
