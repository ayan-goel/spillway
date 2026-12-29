"""Compare dense CPU and GPU paths against separately launched llama-bench."""

from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from .host import Host
from .reference import capture, command


def main():
    directory = Path(".local/runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-dense")
    ref = command("small", decode_only=True)
    ref[ref.index("-r") + 1] = "1"
    commands = {"cpu": ["build/spillway-decode", ref[2], "--tg64"],
                "metal": ["build/spillway-metal-decode", ref[2], "--tg64"],
                "llama": ref}
    rates = {key: [] for key in commands}
    initial = Host.read()
    print(directory, flush=True)
    for i in range(3):
        # Rotate each backend through every position to spread cold-cache and
        # thermal effects across the three independent process launches.
        names = list(commands)
        for name in names[i:] + names[:i]:
            host = Host.read()
            if reason := host.blocker() or host.blocker(initial.swap):
                raise SystemExit(f"Deferred: {reason}")
            run = directory / f"{i+1}-{name}"
            run.mkdir(parents=True)
            raw = capture(commands[name], run, host, timeout=120, swap_baseline=initial.swap)
            if name == "llama":
                row, = raw
                if row["n_gen"] != 64 or row["n_prompt"] != 0 or row["n_gpu_layers"] != 99:
                    raise ValueError("Unexpected reference configuration")
                raw, = row["samples_ns"]
            if type(raw) is not int or raw <= 0:
                raise ValueError("Expected positive elapsed nanoseconds")
            rates[name].append(64e9 / raw)
            print(name, rates[name][-1], flush=True)
    (directory / "rates.json").write_text(json.dumps(rates, indent=2))
    print({name: median(values) for name, values in rates.items()})


if __name__ == "__main__":
    main()
