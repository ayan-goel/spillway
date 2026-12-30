"""Apply the same decimal memory budget to each measured engine."""

from dataclasses import dataclass, field
import os
import time

from .darwin import host_bytes, process_bytes, conditions
from .conditions import Conditions, validate

BUDGET = 16_000_000_000
# Leave room for allocations between observations. macOS treats RLIMIT_RSS
# as a paging preference, so the measured peaks also gate publication.
STOP = BUDGET - 500_000_000
INTERVAL = 0.025


@dataclass
class Memory:
    limit_bytes: int = BUDGET
    stop_bytes: int = STOP
    peak_rss_bytes: int = 0
    peak_footprint_bytes: int = 0
    peak_host_bytes: int = 0
    samples: int = 0
    rss_confirmed: bool = False
    conditions: Conditions = field(default_factory=Conditions)

    def check(self):
        # Footprint, host use and RSS overlap on unified memory. Summing
        # them would count some of the same pages two or three times.
        for key in ("peak_rss_bytes", "peak_footprint_bytes", "peak_host_bytes"):
            if getattr(self, key) >= STOP:
                raise RuntimeError(f"memory budget stop: {key}")

    def preflight(self):
        self.peak_host_bytes = host_bytes()
        if self.peak_host_bytes <= 0:
            raise RuntimeError("Invalid system memory reading")
        self.check()

    def record(self, rss, footprint, host):
        self.samples += 1
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        self.peak_footprint_bytes = max(self.peak_footprint_bytes, footprint)
        self.peak_host_bytes = max(self.peak_host_bytes, host)
        self.check()

    def finish(self, rss, *, enforce=True):
        # wait4 returns bytes on Darwin and captures transient RSS spikes
        # even when the last allocation was freed before the final sample.
        self.rss_confirmed = rss > 0
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        if enforce:
            self.check()

    def wait(self, child, duration):
        until = time.monotonic() + duration
        while True:
            self.conditions.observe(*conditions())
            try:
                self.record(*process_bytes(child.pid), host_bytes())
            except ProcessLookupError:
                # A child can exit before the sample. Only accept that race
                # when wait4 also confirms that this specific child exited.
                if not self.reap(child):
                    raise
                return
            if self.reap(child):
                return
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(INTERVAL, remaining))

    def reap(self, child, *, enforce=True):
        pid, status, usage = os.wait4(child.pid, os.WNOHANG)
        if not pid:
            return False
        child.returncode = os.waitstatus_to_exitcode(status)
        self.finish(usage.ru_maxrss, enforce=enforce)
        return True


def verify(data):
    validate(data.get("conditions", {}))
    if data.get("limit_bytes") != BUDGET or data.get("stop_bytes") != STOP:
        raise ValueError("Inconsistent memory budget")
    if data.get("rss_confirmed") is not True or data.get("samples", 0) < 1:
        raise ValueError("Missing peak memory measurement")
    for key in ("peak_rss_bytes", "peak_footprint_bytes", "peak_host_bytes"):
        value = data.get(key)
        if type(value) is not int or not 0 < value < STOP:
            raise ValueError(f"Missing or excessive {key}")
