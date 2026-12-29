import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from bench.host import Host
from bench.reference import capture
from bench.cleanup import stop_owned, ExitUnverified


class CleanupTests(unittest.TestCase):
    def test_child_ignoring_term_is_killed_and_reaped(self):
        # The readiness pipe avoids a race between handler installation and TERM.
        code = """import signal
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print('ready', flush=True)
signal.pause()
"""
        with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) as child:
            try:
                self.assertEqual(child.stdout.readline(), "ready\n")
                result = stop_owned(child, grace=0.05)
                self.assertEqual(result["returncode"], -signal.SIGKILL)
                self.assertTrue(result["forced"])
                self.assertTrue(result["reaped"])
                with self.assertRaises(ChildProcessError):
                    os.waitpid(child.pid, os.WNOHANG)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=3)

    def test_normal_exit_needs_no_escalation(self):
        child = Mock(pid=123)
        child.poll.return_value = None
        child.wait.return_value = -signal.SIGTERM
        result = stop_owned(child)
        self.assertFalse(result["forced"])
        child.kill.assert_not_called()

    def test_exit_race_after_grace_needs_no_kill(self):
        child = Mock(pid=123)
        child.poll.side_effect = [None, -signal.SIGTERM]
        child.wait.side_effect = subprocess.TimeoutExpired("test", 5)
        result = stop_owned(child)
        self.assertTrue(result["reaped"])
        child.kill.assert_not_called()

    def test_slow_kernel_exit_is_reaped_after_escalation(self):
        child = Mock(pid=123)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("test", 5), -signal.SIGKILL]
        result = stop_owned(child)
        self.assertEqual([c.kwargs["timeout"] for c in child.wait.call_args_list], [5, 30])
        self.assertTrue(result["forced"] and result["reaped"])

    def test_unconfirmed_exit_fails_closed(self):
        child = Mock(pid=123)
        child.poll.return_value = None
        child.wait.side_effect = subprocess.TimeoutExpired("test", 5)
        with self.assertRaisesRegex(ExitUnverified, "123"):
            stop_owned(child)
        child.kill.assert_called_once_with()

    def test_unverified_exit_preserves_the_stop_reason_and_blocks_scoring(self):
        host = Host(True, 1, False, False, 50, 0)
        with tempfile.TemporaryDirectory() as temp, patch("bench.reference.subprocess.Popen") as launch:
            child = launch.return_value
            child.pid = 456
            child.poll.return_value = None
            child.wait.side_effect = subprocess.TimeoutExpired("test", 5)
            with patch.object(Host, "read", return_value=Host(False, 1, False, False, 50, 0)):
                with self.assertRaises(ExitUnverified):
                    capture(["dummy"], Path(temp), host)
            result = json.loads((Path(temp) / "cleanup.json").read_text())
            self.assertFalse(result["reaped"])
            self.assertEqual(result["reason"], "battery power")
            self.assertFalse((Path(temp) / "rates.json").exists())

    def test_guard_reason_survives_slow_shutdown(self):
        host = Host(True, 1, False, False, 50, 0)
        with tempfile.TemporaryDirectory() as temp, patch("bench.reference.subprocess.Popen") as launch:
            child = launch.return_value
            child.pid = 123
            child.poll.return_value = None
            child.wait.side_effect = [subprocess.TimeoutExpired("test", 2),
                                      subprocess.TimeoutExpired("test", 5), -signal.SIGKILL]
            with patch.object(Host, "read", return_value=Host(True, 2, False, False, 50, 0)):
                with self.assertRaisesRegex(RuntimeError, "memory pressure"):
                    capture(["dummy"], Path(temp), host)
            result = json.loads((Path(temp) / "cleanup.json").read_text())
            self.assertTrue(result["forced"] and result["reaped"])
            self.assertEqual(result["reason"], "memory pressure")
            child.kill.assert_called_once_with()
