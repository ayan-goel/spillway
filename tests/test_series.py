from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from bench.series import resume
from bench.host import Host

class SeriesTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.host = Host(True, 1, False, False, 80, 1)

    def capture(self, args, folder, h, **kwargs):
        reading = vars(h)
        log = [dict(reading, args=args, memory_budget_bytes=16_000_000_000), dict(reading, seconds=1)]
        (folder/"host.jsonl").write_text("".join(json.dumps(x)+"\n" for x in log))
        memory = dict(limit_bytes=16_000_000_000, stop_bytes=15_500_000_000, samples=2,
                      peak_rss_bytes=101, peak_footprint_bytes=99, peak_host_bytes=120,
                      rss_confirmed=True, conditions=dict(peak_pressure=1, label="normal",
                              swap_start_mib=1, pair_swap_mib=1, swap_last_mib=1,
                              swap_peak_mib=1, swap_growth_mib=0))
        (folder/"memory.json").write_text(json.dumps(memory))
        rows = [dict(token=int(x), next=3, ns=100000) for x in args[3:]]
        (folder/"samples.json").write_text(json.dumps(rows))
        return rows

    def run_series(self, count):
        with patch("bench.series.fingerprint", return_value={"native":"test"}), \
             patch("bench.series.ready_until", return_value=self.host):
            return resume(self.root, 100, count)

    def test_resume_skips_success_and_repeats_both_halves_after_guard(self):
        calls = []
        def stop_fourth(args, folder, h, **kwargs):
            calls.append(args[0])
            if len(calls) == 4:
                (folder/"cleanup.json").write_text('{"reaped":true,"reason":"memory pressure"}')
                raise RuntimeError("memory pressure")
            return self.capture(args, folder, h, **kwargs)
        with patch("bench.repeat.capture", side_effect=stop_fourth), patch("builtins.print"):
            with self.assertRaises(RuntimeError):
                self.run_series(2)
            self.run_series(1)
            self.assertEqual(calls, ["build/pair-hybrid","build/pair-reference8",
                                     "build/pair-reference8","build/pair-hybrid"] +
                                    ["build/pair-reference8","build/pair-hybrid"])
            self.assertEqual(len(list(self.root.glob("*.pair.json"))), 2)

    def test_inconclusive_cleanup_and_binary_change_block_resume(self):
        def unresolved(args, folder, h, **kwargs):
            (folder/"cleanup.json").write_text('{"reaped":false}')
            raise RuntimeError("lost child")
        with patch("bench.repeat.capture", side_effect=unresolved) as launch, patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "lost child"):
                self.run_series(1)
            with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
                self.run_series(1)
            with patch("bench.series.fingerprint", return_value={"native":"new"}):
                with self.assertRaisesRegex(ValueError, "changed"):
                    resume(self.root, 100, 1)
            launch.assert_called_once()

    def test_partial_series_cannot_be_resumed_as_cpu(self):
        def capture(args, folder, h, **kwargs):
            if folder.name == "reference":
                self.assertEqual(args[0], "build/context/pair-ref-4")
                (folder/"stderr.log").write_text("offloading output layer to GPU\noffloading 3 repeating layers to GPU\noffloaded 4/41 layers to GPU\n"
                    "Metal_Mapped model buffer size = 179 MiB\nCPU_Mapped model buffer size = 20807 MiB")
            return self.capture(args, folder, h, **kwargs)
        with patch("bench.series.fingerprint", return_value={"native":"test"}), \
             patch("bench.series.ready_until", return_value=self.host), \
             patch("bench.repeat.capture", side_effect=capture) as launch, patch("builtins.print"):
            out = resume(self.root, 100, 1, layers=4)
            self.assertEqual(out["synthetic"]["pairs"], 1)
            with self.assertRaisesRegex(ValueError, "layer count"):
                resume(self.root, 100, 1, layers=0)
            self.assertEqual(launch.call_count, 2)
