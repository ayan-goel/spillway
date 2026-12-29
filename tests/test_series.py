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
        log = [dict(reading, args=args), dict(reading, seconds=1)]
        (folder/"host.jsonl").write_text("".join(json.dumps(x)+"\n" for x in log))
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
