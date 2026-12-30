"""Record transient pressure and paging independently of the final sample."""

from dataclasses import dataclass
import math

SWAP_STOP_MIB = 256
ALLOWED = (1, 2)


@dataclass
class Conditions:
    pair_swap_mib: float | None = None
    swap_start_mib: float | None = None
    swap_last_mib: float = 0
    swap_peak_mib: float = 0
    swap_growth_mib: float = 0
    peak_pressure: int = 0
    label: str = "normal"

    def observe(self, ac, pressure, swap):
        if not math.isfinite(swap) or swap < 0:
            raise RuntimeError("Missing swap usage")
        if self.swap_start_mib is None:
            self.swap_start_mib = swap
        if self.pair_swap_mib is None:
            self.pair_swap_mib = swap
        self.swap_last_mib = swap
        self.swap_peak_mib = max(self.swap_peak_mib, swap)
        # Check both baselines so a fall between runs cannot mask new paging.
        self.swap_growth_mib = self.swap_peak_mib - min(self.swap_start_mib, self.pair_swap_mib)
        self.peak_pressure = max(self.peak_pressure, pressure)
        if pressure not in ALLOWED:
            self.label = "critical" if pressure == 4 else "unknown"
            raise RuntimeError("memory pressure")
        if pressure == 2:
            self.label = "warning"
        if not ac:
            raise RuntimeError("battery power")
        if self.swap_growth_mib >= SWAP_STOP_MIB:
            raise RuntimeError("swap grew by at least 256 MiB")


def validate(row):
    level = row.get("peak_pressure")
    if level not in ALLOWED or row.get("label") != ("warning" if level == 2 else "normal"):
        raise ValueError("Missing or inconsistent pressure label")
    keys = ["swap_start_mib", "pair_swap_mib", "swap_peak_mib", "swap_last_mib", "swap_growth_mib"]
    if any(not isinstance(row.get(k), (int, float)) or not math.isfinite(row[k]) or row[k] < 0 for k in keys):
        raise ValueError("Missing swap readings")
    start, pair, peak, last, growth = (row[k] for k in keys)
    if peak < max(start, last) or growth != peak - min(start, pair) or growth >= SWAP_STOP_MIB:
        raise ValueError("Inconsistent or excessive swap growth")


def summary(memory):
    # A single warning disqualifies the pair from normal-pressure reporting.
    records = [m["conditions"] for m in memory.values()]
    return {"pressure": "warning" if any(r["peak_pressure"] == 2 for r in records) else "normal",
            "swap_growth_mib": max(r["swap_growth_mib"] for r in records)}
