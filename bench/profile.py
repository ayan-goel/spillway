"""Split exposed 35B model-step latency into nonoverlapping stage intervals."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .frequency import simulate
from .host import Host
from .prefetch import validate
from .reference import MODELS, capture
from .replay import misses


def report(rows, prefix):
    suffix = rows[prefix:]
    if not suffix:
        raise ValueError("Empty decode suffix")
    totals = dict.fromkeys(suffix[0]["stage_ns"], 0)
    elapsed = 0
    for row in suffix:
        stages = row["stage_ns"]
        if (stages.keys() != totals.keys() or any(v < 0 for v in stages.values())
                or sum(stages.values()) > row["ns"] or row["ns"] <= 0):
            raise ValueError("Incomplete or overlapping stage intervals")
        elapsed += row["ns"]
        for name, duration in stages.items():
            totals[name] += duration
    # Ratios use total elapsed time so a rare slow read gets its real weight.
    # Any timer overhead outside measured intervals remains visible.
    totals["residual_overhead"] = elapsed - sum(totals.values())
    return {k: {"mean_ms": v / (len(suffix)*1e6), "pct": v*100/elapsed} for k, v in totals.items()}


def expert_block_ms(stages):
    # The shared projection runs inside the overlap interval in newer
    # builds. Include its final addition once in either schedule.
    return sum(stages[k]["mean_ms"] for k in ("reads", "experts", "overlap", "shared") if k in stages)


def check_retention(trace, rows, slots, backend):
    # Early reads use four staging buffers. Only demand reservations can
    # change residency, so the same LRU oracle applies to the remaining slots.
    if backend == "frequency":
        expected = simulate(trace, slots)
    else:
        keys = [layer*256+i for row in trace for layer, ids in enumerate(row["layers"]) for i in ids]
        flags = iter(misses(keys, slots - (4 if backend in {"hybrid", "overlap", "mapped", "pages"} else 0), "lru"))
        expected = [sum(next(flags) for group in row["layers"] for _ in group) for row in trace]
    if [row["misses"] for row in rows] != expected:
        raise ValueError("Observed misses differ from retention simulation")


def check_pair(control, candidate):
    # Both paths must issue the same logical work at every position,
    # including the prompt. Compare even choices absent from the route trace.
    keys = ("next", "layers", "misses", "issued", "useful")
    for i, (a, b) in enumerate(zip(control, candidate, strict=True)):
        if any(a[k] != b[k] for k in keys):
            raise ValueError(f"Different work at position {i}")


def profile(label, backend="hybrid", ready=Host.read, *, slots=384,
            root=Path(".local/runs"), baseline=None, binary="build/context/spillway-moe"):
    if backend not in {"hybrid", "overlap", "mapped", "pages", "cpu", "frequency"}:
        raise ValueError("Unknown profile backend")
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    args = [binary, ".local/models/"+MODELS["qwen"][0], str(slots),
            "--profile-"+backend, *[str(row["token"]) for row in trace]]
    h = ready()
    if reason := h.blocker() or h.blocker(baseline):
        raise SystemExit(reason)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = root / f"{stamp}-profile-{label}-{backend}-{slots}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    rows = capture(args, folder, h, timeout=180, swap_baseline=baseline)
    validate(trace, rows)
    check_retention(trace, rows, slots, backend)
    prefix = sum(row["prompt"] for row in trace)
    summary = report(rows, prefix)
    (folder/"profile.json").write_text(json.dumps(summary, indent=2)+"\n")
    suffix = rows[prefix:]
    result = {"tokens_per_sec": len(suffix)*1e9/sum(row["ns"] for row in suffix),
              "misses": sum(row["misses"] for row in suffix), "reads_ms": summary["reads"]["mean_ms"]}
    # Keep the earlier routed counter for tools that read legacy profiles.
    result["expert_block_ms"] = expert_block_ms(summary)
    result["routed_ms"] = sum(summary[k]["mean_ms"] for k in ("reads", "experts", "overlap") if k in summary)
    if backend in {"overlap", "mapped", "pages"}:
        del result["reads_ms"]
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=["code", "prose", "math", "synthetic"])
    parser.add_argument("backend", choices=["hybrid", "overlap", "mapped", "pages", "cpu", "frequency"], nargs="?", default="hybrid")
    parser.add_argument("--slots", type=int, default=384)
    args = parser.parse_args()
    profile(args.label, args.backend, slots=args.slots)
