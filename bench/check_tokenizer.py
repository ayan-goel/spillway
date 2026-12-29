"""Compare native raw prompt tokenization to the original b13791 oracle inputs."""

import json
from pathlib import Path
import subprocess

from .routes import PROMPTS
from .reference import MODELS

labels = ("code", "prose", "math")
command = ["build/check-tokenizer", ".local/models/"+MODELS["qwen"][0]]
lines = subprocess.check_output(command + [PROMPTS[label] for label in labels], text=True).splitlines()
for label, line in zip(labels, lines, strict=True):
    rows = json.loads(Path(f"docs/results/routes/{label}.json").read_text())
    expected = [r["token"] for r in rows if r["prompt"]]
    actual = list(map(int, line.split()))
    if actual != expected:
        raise ValueError(f"{label}: {actual} vs {expected}")
    print(label, len(expected), "tokens matched")
