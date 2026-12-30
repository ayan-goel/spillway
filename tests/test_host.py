import unittest
from dataclasses import replace

from bench.host import Host, call_active, workload


class HostTests(unittest.TestCase):
    ready = Host(ac=True, pressure=1, call=False, busy=False, free_gib=60, swap=128)

    def test_preflight_accepts_existing_stable_swap(self):
        self.assertIsNone(self.ready.blocker())

    def test_preflight_rejects_resource_conflicts(self):
        for key, value in (("ac", False), ("pressure", 0), ("pressure", 3), ("pressure", 4),
                           ("call", True), ("busy", True), ("free_gib", 39)):
            with self.subTest(key=key):
                self.assertTrue(replace(self.ready, **{key: value}).blocker())

    def test_pressure_is_reported_even_if_background_load_also_spikes(self):
        self.assertEqual(replace(self.ready, pressure=4, busy=True).blocker(), "memory pressure")

    def test_swap_growth(self):
        self.assertTrue(replace(self.ready, swap=400).blocker(self.ready.swap))

    def test_call_indicators(self):
        self.assertTrue(call_active("pid 7(coreaudiod): AppleHDAEngineInput"))
        self.assertTrue(call_active("pid 8(avconferenced): video"))
        self.assertFalse(call_active("pid 6(powerd): UserIsActive"))

    def test_protected_workloads_block_at_low_aggregate_cpu(self):
        for name in ("cargo", "browser-engine-tests", "rustc", "clang++", "swift-frontend"):
            self.assertTrue(workload(f" 0.0 {name}")[0])
        self.assertTrue(workload(" 35.0 kalshi-collector")[0])
        self.assertFalse(workload(" 1.0 kalshi-collector\n 23.5 WindowServer")[0])

    def test_background_cpu_logged_even_when_busy(self):
        self.assertEqual(workload(" 78.0 foo\n 96.2 bar"), (False, 174.2))
        self.assertEqual(workload(" 170.0 foo\n 130.0 bar"), (False, 300.0))
        self.assertEqual(workload(" 0.0 cargo\n 32.0 bar"), (True, 32.0))

    def test_only_a_single_in_run_background_spike_is_tolerated(self):
        spike = replace(self.ready, background_cpu_pct=303.1)
        self.assertTrue(spike.blocker())
        self.assertIsNone(spike.blocker(self.ready.swap, previous_high=False))
        self.assertTrue(spike.blocker(self.ready.swap, previous_high=True))
        for change in (dict(busy=True), dict(call=True), dict(pressure=4), dict(ac=False),
                       dict(background_cpu_pct=600), dict(swap=500)):
            self.assertTrue(replace(spike, **change).blocker(self.ready.swap, previous_high=False))

    def test_warning_permits_launch_and_decode_but_keeps_other_stops(self):
        warning = replace(self.ready, pressure=2)
        self.assertIsNone(warning.blocker())
        self.assertIsNone(warning.blocker(warning.swap))
        for change in (dict(ac=False), dict(call=True), dict(busy=True),
                       dict(swap=384), dict(pressure=4), dict(pressure=8)):
            self.assertTrue(replace(warning, **change).blocker(warning.swap))

    def test_preflight_uses_same_precision_as_live_sampling(self):
        from unittest.mock import patch
        from bench.conditions import Conditions

        def output(*args):
            return {"ps": "101 30.0 worker", "pmset": "'AC Power'"}[args[0]]

        with patch("bench.host.output", side_effect=output), \
             patch("bench.darwin.conditions", return_value=(True, 1, 3569.0625)):
            host = Host.read()
        self.assertEqual(host.swap, 3569.0625)
        c = Conditions()
        c.observe(host.ac, host.pressure, host.swap)
        c.observe(True, 1, 3569.0625)
        self.assertEqual(c.swap_growth_mib, 0)
        with self.assertRaisesRegex(RuntimeError, "swap grew"):
            c.observe(True, 1, 3825.0625)
