"""Bound termination of one directly owned benchmark child."""

import subprocess
import time


class ExitUnverified(Exception):
    """No more trials may run while a previous child's exit is unconfirmed."""


def _exit_status(child, memory, timeout=0):
    if memory is None:
        return child.wait(timeout=timeout) if timeout else child.poll()
    # wait4 must collect the peak before Popen.wait consumes the status.
    # The run is already excluded. Preserve the original reason for stopping.
    deadline = time.monotonic() + timeout
    while child.returncode is None:
        if memory.reap(child, enforce=False):
            break
        if not timeout:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(child.args, timeout)
        time.sleep(min(0.01, remaining))
    return child.returncode


def stop_owned(child, *, grace=5, memory=None):
    start = time.monotonic()
    forced = False
    # INVARIANT: signal only the Popen child. Do not target a process group,
    # command name or saved PID on a Mac shared with unrelated workloads.
    code = _exit_status(child, memory)
    if code is None:
        child.terminate()
        try:
            code = _exit_status(child, memory, grace)
        except subprocess.TimeoutExpired:
            # Recheck after the deadline. A child that completed teardown
            # between wait and poll no longer needs a signal.
            code = _exit_status(child, memory)
            if code is None:
                forced = True
                child.kill()
                try:
                    # Darwin can defer exit inside a whole-file WILLNEED call.
                    # KILL has already been sent. Only reaping gets extra time.
                    code = _exit_status(child, memory, 30)
                except subprocess.TimeoutExpired as timeout:
                    code = _exit_status(child, memory)
                    if code is None:
                        raise ExitUnverified(f"Child {child.pid} still unconfirmed after SIGKILL") from timeout

    # wait/poll reaps a direct child. A successful signal alone does not
    # establish that its memory or process slot has been released.
    return {"pid": child.pid, "forced": forced, "returncode": code,
            "reaped": code is not None, "seconds": time.monotonic() - start}
