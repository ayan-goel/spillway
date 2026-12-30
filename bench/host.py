"""Read-only macOS preflight checks for a shared benchmark machine."""

from dataclasses import dataclass
import re
import shutil
import subprocess

from .conditions import ALLOWED, SWAP_STOP_MIB


def output(*args):
    return subprocess.check_output(args, text=True)


def swap_mib(report):
    match = re.search(r"used\s*=\s*([\d.]+)([KMGT])\b", report)
    if not match:
        raise ValueError("Unrecognized vm.swapusage report")
    return float(match[1]) * 1024 ** ("KMGT".index(match[2]) - 1)


def call_active(assertions):
    # Browser calls can hold an audio assertion without a meeting app process.
    return bool(re.search(r"coreaudiod|avconferenced|videoconference|microphone|"
                          r"zoom\.us|FaceTime|camera capture", assertions, re.I))


def workload(processes):
    protected = False
    total = 0.0
    for row in processes.splitlines():
        cpu, name = row.split(maxsplit=1)
        if re.search(r"^(cargo|rustc|clang\+*|swift-frontend|browser[-_]engine.*)$", name):
            protected = True
        if re.search("kalshi|collector|prediction.market", name, re.I) and float(cpu) >= 10:
            protected = True
        total += float(cpu)
    return protected, round(total, 1)


@dataclass(frozen=True)
class Host:
    ac: bool
    pressure: int
    call: bool
    busy: bool
    free_gib: float
    swap: float
    background_cpu_pct: float = 0.0

    @classmethod
    def read(cls, exclude_pid=None):
        # Exclude only our own benchmark so its CPU work cannot invalidate itself.
        rows = output("ps", "-Aco", "pid=,%cpu=,comm=").splitlines()
        other = [r.split(maxsplit=1)[1] for r in rows if int(r.split()[0]) != exclude_pid]
        busy, cpu = workload("\n".join(other))
        return cls(
            ac="'AC Power'" in output("pmset", "-g", "batt"),
            pressure=int(output("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
            call=call_active(output("pmset", "-g", "assertions")),
            busy=busy,
            background_cpu_pct=cpu,
            free_gib=round(shutil.disk_usage(".").free / 2**30, 3),
            swap=swap_mib(output("sysctl", "-n", "vm.swapusage")),
        )

    @property
    def high_load(self):
        return self.background_cpu_pct >= 300

    def blocker(self, starting_swap=None, *, previous_high=False):
        if not self.ac:
            return "battery power"
        if self.call:
            return "possible call or audio activity"
        # Warnings are recorded. Critical and unknown levels still stop the run.
        if self.pressure not in ALLOWED:
            return "memory pressure"
        if self.free_gib < 40:
            return "less than 40 GiB disk headroom"
        # Existing swap can persist for days. New paging affects other applications.
        if starting_swap is not None and self.swap - starting_swap >= SWAP_STOP_MIB:
            return "swap grew by at least 256 MiB"
        if self.busy:
            return "other workload"
        # ps counts 100% per core. Reject busy starts and sustained contention,
        # but let a single OS burst pass unless it occupies half the machine.
        if self.high_load and (starting_swap is None or previous_high or self.background_cpu_pct >= 600):
            return "background CPU load"
        return None


if __name__ == "__main__":
    host = Host.read()
    print(host)
    print(host.blocker() or "ready")
