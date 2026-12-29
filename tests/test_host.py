import unittest
from dataclasses import replace

from bench.host import Host, busy_process, call_active, swap_mib


class HostTests(unittest.TestCase):
    ready = Host(ac=True, pressure=1, call=False, busy=False, free_gib=60, swap=128)

    def test_preflight_accepts_existing_stable_swap(self):
        self.assertIsNone(self.ready.blocker())

    def test_preflight_rejects_resource_conflicts(self):
        for key, value in (("ac", False), ("pressure", 2), ("pressure", 4),
                           ("call", True), ("busy", True), ("free_gib", 39)):
            with self.subTest(key=key):
                self.assertTrue(replace(self.ready, **{key: value}).blocker())

    def test_swap_growth(self):
        self.assertTrue(replace(self.ready, swap=400).blocker(self.ready.swap))

    def test_swap_units(self):
        self.assertEqual(swap_mib("total = 4G  used = 1.25G  free = 2.75G"), 1280)
        self.assertEqual(swap_mib("used = 192.00M"), 192)
        with self.assertRaises(ValueError):
            swap_mib("unavailable")

    def test_call_indicators(self):
        self.assertTrue(call_active("pid 7(coreaudiod): AppleHDAEngineInput"))
        self.assertTrue(call_active("pid 8(avconferenced): video"))
        self.assertFalse(call_active("pid 6(powerd): UserIsActive"))

    def test_workload_detection(self):
        self.assertTrue(busy_process(" 0.0 cargo\n 1.0 bash"))
        self.assertTrue(busy_process(" 4.0 browser-engine-tests"))
        self.assertTrue(busy_process(" 78.0 foo\n 96.2 bar"))
        self.assertTrue(busy_process(" 35.0 kalshi-collector"))
        self.assertFalse(busy_process(" 1.0 kalshi-collector\n 23.5 WindowServer"))
