"""Replay a fixed token path and verify every vocabulary logit."""

import array
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from .reference import MODELS


def row(stream):
    values = array.array("f")
    values.fromfile(stream, 151936)
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite logits")
    return values


def compare(prompt, binary="build/spillway-decode"):
    model = Path(".local/models") / MODELS["small"][0]
    with tempfile.TemporaryDirectory() as tmp:
        ref, out = Path(tmp) / "reference.f32", Path(tmp) / "actual.f32"
        text = subprocess.check_output(["build/oracle", model, prompt, ref], text=True)
        steps = [line.split() for line in text.splitlines()]
        ids = [step[0] for step in steps]
        with out.open("xb") as stream:
            subprocess.run([binary, model, "--logits", *ids], check=True, stdout=stream)
        with ref.open("rb") as a, out.open("rb") as b:
            matches, scores = 0, []
            for i, (_, expected, _) in enumerate(steps):
                x, y = row(a), row(b)
                # Cosine over the entire vocabulary detects drift hidden by argmax.
                # Also require identical greedy choices on this fixed regression path.
                dot = sum(u*v for u, v in zip(x, y))
                score = dot / math.sqrt(sum(u*u for u in x) * sum(v*v for v in y))
                scores.append(score)
                actual = y.index(max(y))
                matches += actual == int(expected)
                print(f"{i:2} ref={expected} got={actual} cosine={score:.7f}")
            if a.read(1) or b.read(1):
                raise ValueError("Trailing logits")
        if not steps or matches != len(steps) or min(scores) < 0.999:
            raise ValueError("Greedy or logit mismatch")
        # Feeding back the model's own predictions catches KV updates that a
        # fixed-token replay might otherwise hide.
        expected_ids = [value for _, value, generated in steps if generated == "1"]
        prompt_ids = ids[:len(ids) - len(expected_ids) + 1]
        actual_ids = subprocess.check_output(
            [binary, model, "--generate", str(len(expected_ids)), *prompt_ids], text=True).split()
        if actual_ids != expected_ids:
            raise ValueError("Free-running generation mismatch")
        identical = ref.read_bytes() == out.read_bytes()
        print(f"{matches}/{len(steps)} top tokens matched, min cosine {min(scores):.7f}, "
              f"bitwise equal={identical}, greedy IDs={actual_ids}")


if __name__ == "__main__":
    compare(*sys.argv[1:])
