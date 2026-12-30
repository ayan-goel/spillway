"""Measure two free-running turns with identical prompts and stop rules."""

from datetime import datetime, timezone
from itertools import zip_longest
import json
from pathlib import Path
import re
import subprocess

from .conditions import summary
from .host import Host
from .reference import GPU_LAYERS, MODELS, capture

QUESTIONS = {
    "queue": [
        "Design a bounded work queue for a small image service. Explain backpressure, cancellation and shutdown in detail. Use a concrete example with three workers.",
        "Use your same example. Walk through what happens when two workers hang and ten new requests arrive. Include precise timeout behavior and how you would test it.",
    ],
    "orchard": [
        "An orchard has 18 rows with 12 trees each. Each tree yields 45 apples, but every third row loses one fifth of its harvest. Explain the calculation step by step and give a second way to verify it.",
        "Now sell that harvest in boxes of 32 apples. Explain how many full boxes and leftover apples there are, and how the answer changes if the loss doubles.",
    ],
    "library": [
        "Write a scene in a quiet library where a student finds a letter dated a year in the future. Use close third person and avoid explaining the mystery. Write at least three paragraphs.",
        "Continue the same scene from the librarian's perspective. Refer to a detail from the first scene and let a small physical action change what the letter means.",
    ],
}


def placement(log, layers):
    if f"offloaded {layers}/41 layers to GPU" not in log:
        raise ValueError("Reference layer placement unconfirmed")
    if not layers:
        return 0
    repeats = re.findall(r"offloading (\d+) repeating layers to GPU", log)
    assigned = [int(i) for i in re.findall(r"layer\s+(\d+) assigned to device (?:MTL|Metal)\d+", log)]
    if assigned and assigned != list(range(41-layers, 41)):
        raise ValueError("Unexpected Metal layer assignments")
    # b13791 clamps the count to 40 before subtracting the output head in
    # its summary. Accept that off-by-one only with all 41 assignment lines.
    full = layers == 41 and repeats == ["39"] and assigned == list(range(41))
    if "offloading output layer to GPU" not in log or (repeats != [str(layers-1)] and not full):
        raise ValueError("Inconsistent output or repeating layer placement")
    sizes = re.findall(r"(?:MTL\d+|Metal\d*)(?:_Mapped)?\s+model buffer size\s*=\s*([0-9.]+) MiB", log)
    total = sum(map(float, sizes))
    if total <= 0:
        raise ValueError("No confirmed Metal weight buffer")
    # The pinned 120 routed matrices occupy 18,560 MiB. A smaller host
    # mapping cannot represent the intended CPU expert configuration.
    cpu = re.findall(r"CPU_Mapped\s+model buffer size\s*=\s*([0-9.]+) MiB", log)
    if sum(map(float, cpu)) < 18560:
        raise ValueError("Incomplete CPU expert mapping")
    return total


def difference(native, reference):
    # Missing tokens are meaningful: an earlier EOS cannot be silently
    # trimmed to the shorter sequence to manufacture a matched comparison.
    for turn, (a, b) in enumerate(zip(native["turns"], reference["turns"], strict=True), 1):
        for position, (x, y) in enumerate(zip_longest(a["output"], b["output"]), 1):
            if x != y:
                return turn, position, x, y
    return None


def turn_rates(sample, prompts, limit):
    steps = elapsed = position = pending = 0
    per_turn = []
    for row, prompt in zip(sample["turns"], prompts, strict=True):
        output = row["output"]
        if not prompt or row["input"] != prompt or not 2 <= len(output) <= limit:
            raise ValueError("Invalid prompt or reply length")
        if any(type(t) is not int or not 0 <= t < 248320 or t in (248046, 248044) for t in output):
            raise ValueError("Invalid visible token")
        # A capped reply leaves its final ID and the delimiter unconsumed.
        # With early EOS only the delimiter remains for the following turn.
        capped = len(output) == limit
        position += pending + len(prompt) + len(output) - int(capped)
        pending = 2 if capped else 1
        if position > 2048 or row["position"] != position:
            raise ValueError("Conversation state does not match the token sequence")
        if any(type(row[k]) is not int or row[k] <= 0 for k in ("ttft_ns", "decode_ns")):
            raise ValueError("Invalid timing")
        steps += len(output)-1
        elapsed += row["decode_ns"]
        per_turn.append((len(output)-1)*1e9 / row["decode_ns"])
    if not steps:
        raise ValueError("Empty trial")
    # Sum durations so short replies never receive disproportionate weight.
    return {"steps": steps, "tokens_per_sec": steps*1e9/elapsed, "per_turn": per_turn}


def metrics(native, reference, prompts, limit):
    mismatch = difference(native, reference)
    if mismatch:
        raise ValueError("Generation differs at turn %d, token %d: %s vs %s" % mismatch)
    a, b = [turn_rates(sample, prompts, limit) for sample in (native, reference)]
    rates = [a["tokens_per_sec"], b["tokens_per_sec"]]
    return {"steps": a["steps"], "rates": rates, "ratio": rates[0]/rates[1]}


def inputs(label):
    args = ["build/context/turn-ids", ".local/models/"+MODELS["qwen"][0], *QUESTIONS[label]]
    lines = subprocess.check_output(args, text=True).splitlines()
    return [list(map(int, row.split())) for row in lines]


def turn_commands(prompts, layers, limit, slots=384, overlap=False):
    native = "build/tuned/turn-overlap" if overlap else "build/context/turn-native"
    common = [".local/models/"+MODELS["qwen"][0], str(slots), str(limit),
              *[",".join(map(str, turn)) for turn in prompts]]
    return {"native": [native, *common], "reference": [f"build/context/turn-ref-{layers}", *common]}


def compare(label, layers, limit, first, ready=Host.read, *, slots=384, overlap=False):
    if layers not in GPU_LAYERS or not 2 <= limit <= 256 or first not in ("native", "reference"):
        raise ValueError("Invalid trial settings")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(".local/runs") / f"{stamp}-long-{label}-{layers}"
    prompts = inputs(label)
    programs = turn_commands(prompts, layers, limit, slots, overlap)
    captures = {}
    baseline = None
    print(folder, flush=True)
    for name in sorted(programs, key=lambda key: key != first):
        h = ready()
        if baseline is None:
            baseline = h.swap
        if reason := h.blocker() or h.blocker(baseline):
            raise SystemExit(reason)
        stage = folder / name
        stage.mkdir(parents=True)
        captures[name] = capture(programs[name], stage, h, timeout=600, swap_baseline=baseline)
        if name == "reference":
            size = placement((stage/"stderr.log").read_text(), layers)
            print("Metal weight buffer MiB", size, flush=True)
    result = metrics(captures["native"], captures["reference"], prompts, limit)
    result.update(slots=slots, schedule="overlap" if overlap else "barrier", first=first, metal_layers=layers)
    result["memory"] = {name: json.loads((folder/name/"memory.json").read_text()) for name in programs}
    result.update(summary(result["memory"]))
    (folder/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=QUESTIONS)
    parser.add_argument("layers", type=int, choices=GPU_LAYERS)
    parser.add_argument("limit", type=int)
    parser.add_argument("first", choices=("native", "reference"))
    parser.add_argument("--slots", type=int, default=384)
    parser.add_argument("--overlap", action="store_true")
    compare(**vars(parser.parse_args()))
