"""Compact a verified capacity or kernel run without publishing local paths."""

import json
from pathlib import Path

from .archive_pair import verify_readings
from .capacity import verify_path, inventory
from .memory import verify
from .profile import check_retention, report
from .reference import MODELS


def collect(folder, label, slots, mode):
    if (folder/"cleanup.json").exists():
        raise ValueError("Interrupted capture")
    memory = json.loads((folder/"memory.json").read_text())
    host = [json.loads(line) for line in (folder/"host.jsonl").read_text().splitlines()]
    verify(memory)
    verify_readings(host, memory["conditions"]["pair_swap_mib"])
    trace = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    args = host[0]["args"]
    if (Path(args[0]).name != "spillway-moe" or args[1:] != [
        ".local/models/"+MODELS["qwen"][0], str(slots), "--profile-"+mode,
        *[str(r["token"]) for r in trace]]):
        raise ValueError("Profile configuration mismatch")
    rows = json.loads((folder/"samples.json").read_text())
    verify_path(label, rows)
    check_retention(trace, rows, slots, mode)
    prefix = sum(r["prompt"] for r in trace)
    stages = report(rows, prefix)
    if stages != json.loads((folder/"profile.json").read_text()):
        raise ValueError("Profile stage mismatch")
    suffix = rows[prefix:]
    # Include every stall. Logical misses count only confirmed demands and
    # omit any additional payload brought in by an incorrect prediction.
    metrics = inventory(trace, slots, pages=mode == "pages")
    metrics["steps_per_sec"] = len(suffix)*1e9/sum(row["ns"] for row in suffix)
    metrics["routed_ms"] = sum(stages[k]["mean_ms"] for k in ("reads", "experts", "overlap"))
    return dict(label=label, slots=slots, mode=mode, metrics=metrics, prefix=prefix, stages=stages,
                memory=memory, host=host, steps=[{k:v for k,v in r.items() if k!="layers"} for r in rows])
