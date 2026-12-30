"""Capture separate prompt and decode timings from the pinned llama-bench."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

from .host import Host
from .memory import Memory, verify
from .cleanup import ExitUnverified, stop_owned


# Count the output head plus repeating layers. Routed experts stay
# CPU-mapped even at the largest dense offload setting.
GPU_LAYERS = (0, 1, 4, 12, 24, 41)

MODELS = {
    "small": ("Qwen3-1.7B-Q8_0.gguf", 1_834_426_016, 0),
    "gemma": ("gemma-4-12b-it-Q4_K_M.gguf", 7_121_861_440, 0),
    "qwen": ("Qwen3.5-35B-A3B-Q4_K_M.gguf", 22_016_023_168, 40),
}


def command(model, *, decode_only=False, cpu_only=False):
    name, _, cpu_layers = MODELS[model]
    # Repacking CPU experts can turn file-backed weights into private allocations.
    # Keep the upstream default for the smaller control that fits in memory.
    repack = "0" if model == "qwen" else "1"
    # Skip the broad prefill working set without shortening the decode test.
    batch, prompt = ("1", "0") if decode_only else ("128", "128")
    # Layer placement alone can leave individual operations and KV on Metal.
    placement = (["-ngl", "0", "-dev", "none", "-nkvo", "1", "-nopo", "1"]
                 if cpu_only else ["-ngl", "99", "-ncmoe", str(cpu_layers)])
    return [".local/llama/llama-bench", "-m", f".local/models/{name}",
            "-t", "6", *placement, "-lm", "mmap", "--repack", repack,
            "-fa", "auto", "-b", batch, "-ub", batch, "-p", prompt, "-n", "64",
            "-r", "3", "-o", "json", "--progress"]


def summarize(rows, *, decode_only=False):
    # INVARIANT: never infer a rate from partial output or mix prompt and decode.
    labels = {(0, 64): "tg64"}
    if not decode_only:
        labels[(128, 0)] = "pp128"
    scores = {}
    for row in rows:
        shape = (row["n_prompt"], row["n_gen"])
        samples = row["samples_ns"]
        if shape not in labels or labels[shape] in scores:
            raise ValueError("Unexpected benchmark shape")
        if len(samples) != 3 or any(type(ns) is not int or ns <= 0 for ns in samples):
            raise ValueError("Missing or invalid timing samples")
        # One noisy repetition can skew a mean. Preserve the extremes alongside the median.
        rates = [sum(shape) * 1e9 / ns for ns in samples]
        scores[labels[shape]] = {"min": min(rates), "median": median(rates), "max": max(rates)}
    if len(scores) != len(labels):
        raise ValueError("Incomplete benchmark")
    return scores


def capture(args, directory, initial, timeout=900, *, swap_baseline=None, plain_text=False, stdin=None):
    if swap_baseline is None:
        swap_baseline = initial.swap
    # All GGUF engines, including stock binaries, share one physical budget.
    memory = Memory() if any(str(arg).lower().endswith(".gguf") for arg in args) else None
    if memory:
        if reason := initial.blocker() or initial.blocker(swap_baseline):
            raise RuntimeError(reason)
        memory.conditions.pair_swap_mib = swap_baseline
        memory.conditions.observe(initial.ac, initial.pressure, initial.swap)
        memory.preflight()
    raw = directory / ("output.txt" if plain_text else "samples.json")
    start = time.monotonic()
    with (raw.open("x") as out, (directory / "stderr.log").open("x") as err,
          (directory / "host.jsonl").open("x") as log):
        config = {"args": args, **asdict(initial)}
        if memory:
            config["memory_budget_bytes"] = memory.limit_bytes
        env = None
        if Path(args[0]).name in {"pair-reference", "pair-reference8", "turn-ref-0", "prefix-reference", "score-ref-0"}:
            # b13791 registers Metal before reading CPU placement flags.
            # Avoid compiling unused shaders only for CPU-only reference drivers.
            env = dict(os.environ, GGML_METAL_DEVICES="0")
            config["ggml_metal_devices"] = 0
        print(json.dumps(config), file=log, flush=True)
        # Direct execution keeps the child PID unambiguous for CPU accounting and cleanup.
        child = subprocess.Popen(args, stdin=stdin, stdout=out, stderr=err, env=env)
        previous_high = False
        try:
            while True:
                try:
                    if memory:
                        memory.wait(child, min(2, timeout))
                    else:
                        child.wait(timeout=min(2, timeout))
                except subprocess.TimeoutExpired:
                    pass
                current = Host.read(child.pid)
                elapsed = time.monotonic() - start
                print(json.dumps({"seconds": elapsed, **asdict(current)}), file=log, flush=True)
                if memory:
                    memory.conditions.observe(current.ac, current.pressure, current.swap)
                reason = current.blocker(swap_baseline, previous_high=previous_high)
                previous_high = current.high_load
                if reason or elapsed >= timeout:
                    raise RuntimeError(reason or "time limit")
                if child.returncode is not None:
                    break
        except BaseException as cause:
            # Record shutdown separately so an interrupted run cannot acquire
            # a score. Re-raise the guard failure once the child is reaped.
            evidence = directory / "cleanup.json"
            try:
                shutdown = stop_owned(child, memory=memory)
            except ExitUnverified:
                evidence.write_text(json.dumps({"pid": child.pid, "reason": str(cause),
                                                "forced": True, "reaped": False}))
                raise
            evidence.write_text(json.dumps({"reason": str(cause), **shutdown}))
            raise
        finally:
            if memory:
                (directory/"memory.json").write_text(json.dumps(asdict(memory))+"\n")
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, args)
    if memory:
        verify(asdict(memory))
    return raw.read_text() if plain_text else json.loads(raw.read_text())


def measure(args, directory, initial, timeout=900, *, decode_only=False):
    return summarize(capture(args, directory, initial, timeout), decode_only=decode_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--decode-only", action="store_true", help="Run only tg64 with batch one")
    parser.add_argument("--cpu-only", action="store_true", help="Disable GPU placement and offload")
    options = parser.parse_args()
    model = options.model
    host = Host.read()
    if reason := host.blocker():
        raise SystemExit(f"Deferred: {reason}")
    args = command(model, decode_only=options.decode_only, cpu_only=options.cpu_only)
    # Downloads stay under a temporary name until verified. Reject truncated copies.
    path = Path(args[2])
    if not path.is_file() or path.stat().st_size != MODELS[model][1]:
        raise SystemExit(f"Missing or incomplete model: {path}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(".local/runs") / f"{stamp}-{model}"
    directory.mkdir(parents=True)
    print(directory, flush=True)
    scores = measure(args, directory, host, decode_only=options.decode_only)
    report = json.dumps(scores, indent=2)
    (directory / "rates.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
