"""Check real interactive responses and reset against a saved CPU reference."""

import json
from pathlib import Path
import time

from .long import QUESTIONS
from .reference import MODELS, capture
from .repeat import ready_until


def check(label, directory, ready):
    evidence = json.loads(Path(f"docs/results/{label}-cpu-matched.json").read_text())
    expected = [turn["output"] for turn in evidence["samples"]["reference"]["turns"]]
    # Repeat the first question after reset. Stale sequence state must not
    # influence the reply even when the expert cache has been populated.
    lines = [*QUESTIONS[label], "/reset", QUESTIONS[label][0], "/quit"]
    directory.mkdir(parents=True)
    script = directory/"input.txt"
    script.write_text("\n".join(lines)+"\n")
    args = ["build/spillway-run", ".local/models/"+MODELS["qwen"][0], "--overlap",
            "--prefetch", "--metal-head", "--tokens", str(evidence["limit"]), "--ids", "--interactive"]
    host = ready()
    with script.open() as stream:
        text = capture(args, directory, host, timeout=600, plain_text=True, stdin=stream)
    actual = [json.loads(line) for line in text.splitlines()]
    if actual != [*expected, expected[0]]:
        raise ValueError("Interactive generation or reset diverged")
    return sum(map(len, actual))


if __name__ == "__main__":
    deadline = time.time()+7200
    folder = Path(".local/runs")/f"chat-overlap-{time.time_ns()}"
    print(folder, flush=True)
    print(check("queue", folder, lambda: ready_until(deadline)), "matched tokens")
    print((folder/"memory.json").read_text())
