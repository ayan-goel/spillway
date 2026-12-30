"""Check free-running Qwen3.5 text generation against a known greedy path."""

import json
from datetime import datetime, timezone
from pathlib import Path
import sys

from .host import Host
from .reference import capture, MODELS
from .routes import PROMPTS


def check(label, *flags):
    if not set(flags) <= {"--metal-head", "--prefetch", "--overlap"}:
        raise ValueError("Unknown decoder option")
    host = Host.read()
    if reason := host.blocker():
        raise SystemExit(reason)
    root = Path(".local/runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-text-"+label)
    root.mkdir(parents=True)
    print(root, flush=True)
    if label == "chat":
        args = ["build/spillway-run", ".local/models/"+MODELS["qwen"][0], *flags, "--tokens", "12",
                "What is the capital of France?"]
        text = capture(args, root, host, plain_text=True)
        if "Paris" not in text:
            raise ValueError(f"Unexpected chat response: {text!r}")
        print(text)
        return
    rows = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    expected = [r["token"] for r in rows if not r["prompt"]][:12]
    args = ["build/spillway-run", ".local/models/"+MODELS["qwen"][0], *flags, "--raw", "--ids",
            "--tokens", str(len(expected)), PROMPTS[label]]
    actual = capture(args, root, host)
    if expected != actual:
        raise ValueError(f"Generated IDs {actual}, expected {expected}")
    print(f"{label}: matched {len(expected)} free-running tokens")


if __name__ == "__main__":
    check(*sys.argv[1:])
