import unittest
from bench.profile import report


class ProfileTests(unittest.TestCase):
    def test_excludes_prefill_and_retains_unattributed_time(self):
        data = [{"ns": 1000, "stage_ns": {"reads": 999}},
                {"ns": 100, "stage_ns": {"reads": 50}},
                {"ns": 200, "stage_ns": {"reads": 100}}]
        summary = report(data, 1)
        self.assertEqual(summary["reads"]["pct"], 50)
        self.assertEqual(summary["residual_overhead"]["mean_ms"], 0.000075)

    def test_rejects_overlap(self):
        with self.assertRaises(ValueError):
            report([{"ns": 100, "stage_ns": {"reads": 99, "output": 5}}], 0)

    def test_small_cache_profile_checks_actual_misses_and_choices(self):
        from bench.profile import check_retention
        trace = [{"layers": [list(range(8))]} for _ in range(2)]
        actual = [{"misses": 8}, {"misses": 0}]
        check_retention(trace, actual, 8, "frequency")
        check_retention(trace, actual, 8, "cpu")
        actual[1]["misses"] = 1
        for mode in ("frequency", "cpu"):
            with self.assertRaises(ValueError):
                check_retention(trace, actual, 8, mode)

    def test_guarded_frequency_run_uses_requested_budget(self):
        from bench.profile import profile
        from bench.host import Host
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        from bench.frequency import simulate
        trace = json.loads(Path("docs/results/routes/code.json").read_text())
        from bench.check_moe import expected_tokens
        expected = expected_tokens(trace)
        rows = [dict(next=expected.get(i, 1), ns=100, issued=0, useful=0,
                     layers=t["layers"], stage_ns={"reads": 50}, misses=m)
                for i, (t, m) in enumerate(zip(trace, simulate(trace, 96)))]
        with TemporaryDirectory() as root, patch("bench.profile.capture", return_value=rows) as capture:
            host = Host(True, 1, False, False, 60, 10)
            with patch("builtins.print"):
                profile("code", "frequency", lambda: host, slots=96, root=Path(root))
            self.assertEqual(capture.call_args.args[0][2:4], ["96", "--profile-frequency"])
            with self.assertRaises(SystemExit):
                profile("code", "frequency", lambda: Host(True, 4, False, False, 60, 10),
                        slots=96, root=Path(root))
            capture.assert_called_once()

    def test_overlap_reserves_four_slots_and_verifies_predictor_work(self):
        from bench.profile import check_retention, check_pair
        trace = [{"layers": [list(range(8)), list(range(8))]} for _ in range(2)]
        rows = [dict(next=1, issued=4, useful=3, misses=16, layers=t["layers"]) for t in trace]
        # With 16 total slots and four staged, only 12 demand slots remain.
        check_retention(trace, rows, 16, "overlap")
        check_pair(rows, rows)
        for field in ("next", "issued", "useful", "misses", "layers"):
            altered = [dict(rows[0], **{field: None}), rows[1]]
            with self.assertRaises(ValueError):
                check_pair(rows, altered)

    def test_expert_interval_includes_shared_work_on_either_schedule(self):
        from bench.profile import expert_block_ms
        phases = {"reads": 0, "experts": 0, "overlap": 45, "shared": 0.1, "route": 2}
        stages = {name: {"mean_ms": value} for name, value in phases.items()}
        self.assertAlmostEqual(expert_block_ms(stages), 45.1)
        phases.update(reads=40, experts=10, shared=3, overlap=0)
        self.assertEqual(expert_block_ms({k: {"mean_ms": v} for k,v in phases.items()}), 53)
