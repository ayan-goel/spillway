"""Run a single tg64 CPU sample per process to preserve completed evidence."""

from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from .host import Host
from .reference import MODELS, capture, command


def single_decode():
    args = command("qwen", decode_only=True, cpu_only=True)
    args[args.index("-r") + 1] = "1"
    return args


def single_rate(rows):
    # A partial JSON stream must never be treated as a completed repetition.
    if len(rows) != 1:
        raise ValueError("Expected exactly one decode row")
    row = rows[0]
    times = row["samples_ns"]
    if (row["n_gen"], row["n_prompt"], row["n_gpu_layers"]) != (64, 0, 0):
        raise ValueError("Expected CPU-only tg64")
    if len(times) != 1 or type(times[0]) is not int or times[0] <= 0:
        raise ValueError("Missing or invalid timing")
    return 64e9 / times[0]


def main():
    args = single_decode()
    if Path(args[2]).stat().st_size != MODELS["qwen"][1]:
        raise SystemExit("Incomplete Qwen file")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(".local/runs") / f"{stamp}-cpu"
    print(directory, flush=True)
    rates = []
    initial = Host.read()
    for i in range(3):
        host = Host.read()
        # Keep the original swap baseline across child lifetimes.
        if reason := host.blocker() or host.blocker(initial.swap):
            raise SystemExit(f"Deferred: {reason}")
        run = directory / str(i + 1)
        run.mkdir(parents=True)
        rows = capture(args, run, host, swap_baseline=initial.swap)
        rates.append(single_rate(rows))
        print(f"tg64 sample {i+1}: {rates[-1]:.3f}", flush=True)
    # Never pool with the same-process protocol. Process restarts reset the
    # synthetic sequence and release the previous mapping but leave OS caches intact.
    summary = {"samples": rates, "median": median(rates)}
    (directory / "rates.json").write_text(json.dumps(summary) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
