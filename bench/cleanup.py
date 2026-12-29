"""Bound termination of one directly owned benchmark child."""

import subprocess
import time


class ExitUnverified(Exception):
    """No more trials may run while a previous child's exit is unconfirmed."""


def stop_owned(child, *, grace=5):
    start = time.monotonic()
    forced = False
    # INVARIANT: signal only the Popen child. Do not target a process group,
    # command name or saved PID on a Mac shared with unrelated workloads.
    code = child.poll()
    if code is None:
        child.terminate()
        try:
            code = child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            # Recheck after the deadline. A child that completed teardown
            # between wait and poll no longer needs a signal.
            code = child.poll()
            if code is None:
                forced = True
                child.kill()
                try:
                    # Darwin can defer exit inside a whole-file WILLNEED call.
                    # KILL has already been sent. Only reaping gets extra time.
                    code = child.wait(timeout=30)
                except subprocess.TimeoutExpired as timeout:
                    code = child.poll()
                    if code is None:
                        raise ExitUnverified(f"Child {child.pid} still unconfirmed after SIGKILL") from timeout

    # wait/poll reaps a direct child. A successful signal alone does not
    # establish that its memory or process slot has been released.
    return {"pid": child.pid, "forced": forced, "returncode": code,
            "reaped": code is not None, "seconds": time.monotonic() - start}
