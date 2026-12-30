from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench.host import Host
from bench.memory import BUDGET, STOP, Memory, verify
from bench.reference import capture


class MemoryTests(unittest.TestCase):
    def test_count_overlapping_metrics_separately(self):
        m = Memory()
        m.record(9_000_000_000, 8_000_000_000, 12_000_000_000)
        self.assertEqual(m.limit_bytes, 16_000_000_000)
        for field in range(3):
            sizes = [1, 1, 1]
            sizes[field] = STOP
            with self.assertRaisesRegex(RuntimeError, "memory budget"):
                Memory().record(*sizes)

    def test_require_real_peak_and_matching_budget(self):
        m = Memory()
        m.record(500, 450, 1000)
        m.conditions.observe(True, 1, 10)
        m.finish(550)
        data = asdict(m)
        verify(data)
        for invalid in (dict(limit_bytes=BUDGET+1), dict(samples=0), dict(peak_rss_bytes=0),
                        dict(peak_footprint_bytes=STOP), dict(peak_host_bytes=STOP),
                        dict(rss_confirmed=False)):
            with self.assertRaises(ValueError):
                verify(dict(data, **invalid))
        with self.assertRaisesRegex(RuntimeError, "memory budget"):
            m.finish(BUDGET)

    @unittest.skipUnless(sys.platform == "darwin", "Darwin process accounting")
    def test_reaps_real_child_and_records_memory_without_a_model(self):
        host = Host(True, 1, False, False, 60, 10)
        with tempfile.TemporaryDirectory() as tmp, patch.object(Host, "read", return_value=host), \
             patch("bench.memory.host_bytes", return_value=1_000_000), patch("bench.memory.conditions", return_value=(True, 2, 12)):
            p = Path(tmp)
            result = capture([sys.executable, "-c", "a=bytearray(8000000); print('[1]')", "fake.gguf"], p, host)
            self.assertEqual(result, [1])
            data = json.loads((p/"memory.json").read_text())
            verify(data)
            self.assertGreaterEqual(data["peak_rss_bytes"], 8_000_000)
            self.assertEqual(data["peak_host_bytes"], 1_000_000)
            self.assertEqual(data["conditions"]["label"], "warning")
            self.assertEqual(data["conditions"]["swap_growth_mib"], 2)

    def test_refuses_busy_host_before_launch(self):
        host = Host(True, 1, False, False, 60, 10)
        with tempfile.TemporaryDirectory() as tmp, patch("bench.reference.subprocess.Popen") as launch, \
             patch("bench.memory.host_bytes", return_value=BUDGET):
            with self.assertRaisesRegex(RuntimeError, "memory budget"):
                capture(["dummy", "fake.gguf"], Path(tmp), host)
            launch.assert_not_called()

    @unittest.skipUnless(sys.platform == "darwin", "Darwin process accounting")
    def test_live_memory_stop_reaps_child_and_never_scores_it(self):
        host = Host(True, 1, False, False, 60, 10)
        with tempfile.TemporaryDirectory() as tmp, patch("bench.memory.host_bytes", return_value=1), \
             patch("bench.memory.process_bytes", return_value=(STOP, 100)), patch("bench.memory.conditions", return_value=(True, 2, 10)):
            p = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "memory budget"):
                capture([sys.executable, "-c", "import time; time.sleep(30)", "fake.gguf"], p, host)
            self.assertTrue(json.loads((p/"cleanup.json").read_text())["reaped"])
            with self.assertRaises(ValueError):
                verify(json.loads((p/"memory.json").read_text()))

    @unittest.skipUnless(sys.platform == "darwin", "Darwin process accounting")
    def test_interrupted_exit_keeps_kernel_rss_without_scoring(self):
        from bench.cleanup import stop_owned
        import subprocess
        code = "import signal; x=bytearray(8000000); print('ready',flush=True); signal.pause()"
        for ignore in (False, True):
            program = ("import signal;signal.signal(signal.SIGTERM,signal.SIG_IGN);" if ignore else "") + code
            m = Memory()
            with subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE, text=True) as child:
                try:
                    self.assertEqual(child.stdout.readline(), "ready\n")
                    status = stop_owned(child, grace=0.1, memory=m)
                    self.assertTrue(status["reaped"])
                    self.assertEqual(status["forced"], ignore)
                    self.assertTrue(m.rss_confirmed)
                    self.assertGreaterEqual(m.peak_rss_bytes, 8_000_000)
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=3)

    @unittest.skipUnless(sys.platform == "darwin", "Darwin process accounting")
    def test_critical_pressure_stops_between_host_checks(self):
        host = Host(True, 2, False, False, 60, 10)
        with tempfile.TemporaryDirectory() as tmp, patch("bench.memory.host_bytes", return_value=1), \
             patch("bench.memory.conditions", return_value=(True, 4, 10)), patch.object(Host, "read") as slow:
            p = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "memory pressure"):
                capture([sys.executable, "-c", "import time; time.sleep(30)", "fake.gguf"], p, host)
            slow.assert_not_called()
            self.assertTrue(json.loads((p/"cleanup.json").read_text())["reaped"])
            data = json.loads((p/"memory.json").read_text())
            self.assertEqual(data["conditions"]["label"], "critical")
            with self.assertRaises(ValueError):
                verify(data)
