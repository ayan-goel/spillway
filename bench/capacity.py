"""Size a private pool and estimate reuse on the same ordered demands."""

import json
from pathlib import Path

from .memory import STOP
from .replay import EXPERT_KIB, misses
from .routes import validate

SLOT_BYTES = EXPERT_KIB * 1024
CANDIDATES = (3157, 2560, 2048, 1536, 1280, 1024, 896, 768, 384)


def slot_stride(pages):
    # Three independent projection offsets can each need a partial page.
    # Round storage only. Hit rates count useful GGUF bytes.
    return SLOT_BYTES + (3*16384 if pages else 0)


def private_slots(host_bytes, *, pages=False):
    # The original 384-slot footprint exceeded the payload by about 180 MB.
    # Reserve 400 MB for state and scratch. Live monitoring remains necessary.
    available = STOP - host_bytes - 400_000_000
    return next((n for n in CANDIDATES if n*slot_stride(pages) <= available), None)


def inventory(trace, slots, *, pages=False):
    validate(trace)
    stride = slot_stride(pages)
    if not 12 <= slots <= 6*2**30//stride:
        raise ValueError("Invalid predictive cache capacity")
    prefix = sum(row["prompt"] for row in trace)
    if prefix == len(trace) or not all(row["prompt"] for row in trace[:prefix]):
        raise ValueError("Invalid prompt prefix")
    # Four buffers stage predictions. Only confirmed demands update LRU.
    keys = [layer*256+i for row in trace for layer, ids in enumerate(row["layers"]) for i in ids]
    suffix = misses(keys, slots-4, "lru")[prefix*320:]
    result = {"payload_bytes": slots*SLOT_BYTES, "requests": len(suffix), "misses": sum(suffix),
              "miss_mib_per_step": sum(suffix)*SLOT_BYTES/2**20/(len(trace)-prefix)}
    if pages:
        result["pool_bytes"] = slots*stride
    return result


def verify_path(label, rows):
    root = Path("docs/results")
    trace = json.loads((root/f"routes/{label}.json").read_text())
    pair, = (root/"repeats").glob(f"0-{label}-*.pair.json")
    reference = json.loads(pair.read_text())["samples"]["reference"]
    # Stored routes omit some prompt predictions. The independent CPU
    # replay supplies every argmax, including the final suffix position.
    for i, (a, t, r) in enumerate(zip(rows, trace, reference, strict=True)):
        if t["token"] != r["token"] or a["layers"] != t["layers"] or a["next"] != r["next"]:
            raise ValueError(f"Different route, input or choice at position {i}")


if __name__ == "__main__":
    results = {}
    for label in ("code", "prose", "math", "synthetic"):
        rows = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
        results[label] = {n: inventory(rows, n) for n in reversed(CANDIDATES)}
    print(json.dumps(results, indent=2))
