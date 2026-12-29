from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from bench.archive_pair import archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "result.json"
        self.ids = [str(r["token"]) for r in json.loads(Path("docs/results/routes/code.json").read_text())]

    def fixture(self, hybrid):
        programs = ("hybrid", "reference8") if hybrid else ("native", "reference")
        for name, program in zip(("native", "reference"), programs):
            folder = self.root / name
            folder.mkdir(exist_ok=True)
            args = ["build/pair-"+program, ".local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf", "384", *self.ids]
            host = dict(pressure=1, ac=True, busy=False, call=False)
            (folder/"host.jsonl").write_text(json.dumps(dict(host, args=args))+"\n"+json.dumps(host)+"\n")
            rows = [dict(token=int(i), next=0, ns=100000000) for i in self.ids]
            (folder/"samples.json").write_text(json.dumps(rows))

    def test_exact_programs_in_both_modes(self):
        for hybrid in (True, False):
            self.fixture(hybrid)
            with self.assertRaises(ValueError):
                archive(self.root, "code", self.out, not hybrid)
            self.assertFalse(self.out.exists())
            with redirect_stdout(io.StringIO()):
                archive(self.root, "code", self.root/f"{hybrid}.json", hybrid)

    def test_reject_changed_inputs_model_and_slots(self):
        for index in (1, 2, 3):
            self.fixture(True)
            p = self.root/"reference/host.jsonl"
            rows = [json.loads(line) for line in p.read_text().splitlines()]
            rows[0]["args"][index] = "42"
            p.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                archive(self.root, "code", self.out, True)
            self.assertFalse(self.out.exists())
