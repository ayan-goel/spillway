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
            host = dict(pressure=1, ac=True, busy=False, call=False, free_gib=55,
                        swap=10, background_cpu_pct=100)
            (folder/"host.jsonl").write_text(json.dumps(dict(host, args=args, memory_budget_bytes=16_000_000_000))+"\n"+json.dumps(dict(host, seconds=2))+"\n")
            memory = dict(limit_bytes=16_000_000_000, stop_bytes=15_500_000_000, samples=2,
                          peak_rss_bytes=101, peak_footprint_bytes=99, peak_host_bytes=120,
                          rss_confirmed=True, conditions=dict(peak_pressure=1, label="normal",
                              swap_start_mib=10, pair_swap_mib=10, swap_last_mib=10,
                              swap_peak_mib=10, swap_growth_mib=0))
            (folder/"memory.json").write_text(json.dumps(memory))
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

    def test_guard_exit_invalidates_even_complete_output(self):
        self.fixture(True)
        (self.root/"native/cleanup.json").write_text('{"reaped":true}')
        with self.assertRaises(ValueError):
            archive(self.root, "code", self.out, True)
        self.assertFalse(self.out.exists())

    def test_replay_host_checks_with_first_process_swap_baseline(self):
        for patch in (dict(free_gib=39), dict(swap=266), dict(background_cpu_pct=600),
                      dict(seconds=180), dict(seconds=0)):
            self.fixture(True)
            path = self.root/"reference/host.jsonl"
            first, last = map(json.loads, path.read_text().splitlines())
            if "swap" in patch:
                first.update(patch)
            last.update(patch)
            path.write_text(json.dumps(first)+"\n"+json.dumps(last)+"\n")
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                archive(self.root, "code", self.out, True)
            self.assertFalse(self.out.exists())

    def test_partial_offload_requires_matching_driver_and_buffer_evidence(self):
        self.fixture(True)
        ref = self.root/"reference"
        log = ref/"stderr.log"
        log.write_text("offloading output layer to GPU\noffloading 3 repeating layers to GPU\noffloaded 4/41 layers to GPU\nMTL0_Mapped model buffer size = 185 MiB")
        with self.assertRaises(ValueError):
            archive(self.root, "code", self.out, True, layers=4)
        path = ref/"host.jsonl"
        path.write_text(path.read_text().replace("build/pair-reference8", "build/context/pair-ref-4"))
        with self.assertRaises(ValueError):
            archive(self.root, "code", self.out, True, layers=4)
        log.write_text(log.read_text()+"\nCPU_Mapped model buffer size = 20800 MiB")
        with redirect_stdout(io.StringIO()):
            archive(self.root, "code", self.out, True, layers=4)
        result = json.loads(self.out.read_text())
        self.assertEqual(result["metal_layers"], 4)
        self.assertEqual(result["metal_mib"], 185)

    def test_no_new_pair_can_omit_or_exceed_the_budget(self):
        self.fixture(True)
        path = self.root/"reference/memory.json"
        path.write_text("{}")
        with self.assertRaises(ValueError):
            archive(self.root, "code", self.out, True)
        self.assertFalse(self.out.exists())

    def test_warned_pair_is_labelled_even_if_final_reading_recovers(self):
        self.fixture(True)
        ref = self.root/"reference"
        path = ref/"host.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[0]["pressure"] = 2
        path.write_text("\n".join(map(json.dumps, rows))+"\n")
        with self.assertRaises(ValueError):
            archive(self.root, "code", self.out, True)
        path = ref/"memory.json"
        memory = json.loads(path.read_text())
        memory["conditions"].update(label="warning", peak_pressure=2, swap_peak_mib=15, swap_growth_mib=5)
        path.write_text(json.dumps(memory))
        with redirect_stdout(io.StringIO()):
            archive(self.root, "code", self.out, True)
        data = json.loads(self.out.read_text())
        self.assertEqual(data["pressure"], "warning")
        self.assertEqual(data["swap_growth_mib"], 5)

    def test_overlap_driver_cannot_be_relabelled_as_barrier(self):
        self.fixture(True)
        log = self.root/"native/host.jsonl"
        log.write_text(log.read_text().replace("build/pair-hybrid", "build/tuned/pair-overlap"))
        with self.assertRaises(ValueError):
            archive(self.root, "code", self.out, True)
        with redirect_stdout(io.StringIO()):
            archive(self.root, "code", self.out, True, overlap=True)
        self.assertEqual(json.loads(self.out.read_text())["schedule"], "overlap")
