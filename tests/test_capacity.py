import json
from pathlib import Path
import unittest

from bench.capacity import inventory, private_slots


class CapacityTests(unittest.TestCase):
    def test_largest_fitting_capacity_accounts_for_other_applications(self):
        self.assertEqual(private_slots(8_000_000_000), 3157)
        self.assertEqual(private_slots(13_000_000_000), 1024)
        self.assertIsNone(private_slots(15_000_000_000))

    def test_only_the_demand_slots_contribute_to_reuse(self):
        trace = json.loads(Path("docs/results/routes/code.json").read_text())
        self.assertEqual(inventory(trace, 384)["misses"], 9330)
        large = inventory(trace, 3157)
        self.assertEqual(large["misses"], 2699)
        self.assertEqual(large["payload_bytes"], 6_000_017_408)
        self.assertEqual(large["requests"], 15680)
        with self.assertRaises(ValueError):
            inventory(trace, 11)

    def test_mapped_cache_profile_uses_four_predictive_slots(self):
        from bench.profile import check_retention
        trace = [{"layers":[list(range(8)), list(range(8))]}]*2
        check_retention(trace, [{"misses":16},{"misses":16}],16,"mapped")
        with self.assertRaises(ValueError):
            check_retention(trace, [{"misses":16},{"misses":0}],16,"mapped")

    def test_different_cache_budgets_may_change_reads_but_never_tokens(self):
        from bench.capacity import verify_path
        trace = json.loads(Path('docs/results/routes/code.json').read_text())
        cpu = json.loads(Path('docs/results/pairs/code-cpu-warning.json').read_text())['samples']['reference']
        rows = [dict(next=r["next"],layers=t["layers"]) for r,t in zip(cpu,trace)]
        verify_path("code",rows)
        rows[0]["next"] += 1
        with self.assertRaises(ValueError):
            verify_path("code",rows)

    def test_published_private_capacity_replays(self):
        from bench.profile import report, check_retention
        from bench.memory import verify
        from bench.archive_pair import verify_readings
        root = Path("docs/results")
        data = json.loads((root/"private-expansion.json").read_text())
        self.assertEqual([row["slots"] for row in data], [1280,384])
        self.assertEqual(private_slots(data[0]["host_start_bytes"]), 1280)
        cpu = json.loads((root/"pairs/code-cpu-warning.json").read_text())["samples"]["reference"]
        trace = json.loads((root/"routes/code.json").read_text())
        for row in data:
            steps = row["steps"]
            verify(row["memory"])
            verify_readings(row["host"],row["memory"]["conditions"]["pair_swap_mib"])
            self.assertEqual([r["next"] for r in steps], [r["next"] for r in cpu])
            check_retention(trace,steps,row["slots"],row["mode"])
            self.assertEqual(report(steps,15),row["stages"])
            self.assertEqual(sum(r["misses"] for r in steps[15:]),row["metrics"]["misses"])
            self.assertAlmostEqual(49e9/sum(r["ns"] for r in steps[15:]),row["metrics"]["steps_per_sec"])

    def test_profile_export_rejects_interrupted_attempt(self):
        from tempfile import TemporaryDirectory
        from bench.archive_profile import collect
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"cleanup.json").write_text("{}")
            with self.assertRaises(ValueError):
                collect(root, "code", 384, "overlap")

    def test_row_split_replays_keep_identical_expert_work(self):
        self.check_profiles("rows-1280.json", 1280, "expansion", "rows")

    def test_parallel_read_replays_keep_identical_expert_work(self):
        self.check_profiles("split-768.json", 768, "rows", "split")

    def check_profiles(self, filename, slots, control, candidate):
        from bench.profile import report, check_retention
        from bench.archive_pair import verify_readings
        from bench.memory import verify
        from bench.conditions import summary
        root = Path("docs/results")
        data = json.loads((root/filename).read_text())
        self.assertEqual([(p["label"],p["first"]) for p in data], [("code",candidate),("prose",control)])
        for pair in data:
            label = pair["label"]
            trace = json.loads((root/f"routes/{label}.json").read_text())
            path, = (root/"repeats").glob(f"0-{label}-*.pair.json")
            cpu = json.loads(path.read_text())["samples"]["reference"]
            runs = pair["runs"]
            records = {key:run["memory"] for key,run in runs.items()}
            for key, value in summary(records).items():
                self.assertEqual(pair[key], value)
            for name, run in runs.items():
                verify(run["memory"])
                verify_readings(run["host"],run["memory"]["conditions"]["pair_swap_mib"])
                self.assertEqual(run["slots"],slots)
                steps = run["steps"]
                mode = "pages" if name == "pages" else "overlap"
                self.assertEqual(run["mode"], mode)
                self.assertEqual(run["host"][0]["args"][2:4], [str(slots), "--profile-"+mode])
                check_retention(trace, steps, slots, mode)
                for key, value in inventory(trace, slots, pages=mode == "pages").items():
                    self.assertEqual(run["metrics"][key], value)
                self.assertEqual([r["next"] for r in steps],[r["next"] for r in cpu])
                self.assertEqual(report(steps,run["prefix"]),run["stages"])
                suffix = steps[run["prefix"]:]
                self.assertEqual(len(suffix)*1e9/sum(r["ns"] for r in suffix),run["metrics"]["steps_per_sec"])
            for key in ("misses","issued","useful"):
                self.assertEqual([r[key] for r in runs[candidate]["steps"]],
                                 [r[key] for r in runs[control]["steps"]])
            self.assertEqual(pair["ratio"],runs[candidate]["metrics"]["steps_per_sec"] /
                             runs[control]["metrics"]["steps_per_sec"])

    def test_page_buffers_charge_padding_to_the_pool(self):
        trace = json.loads(Path("docs/results/routes/code.json").read_text())
        direct = inventory(trace, 768)
        pages = inventory(trace, 768, pages=True)
        self.assertEqual(pages["pool_bytes"], 768 * 1904 * 1024)
        self.assertEqual(pages["payload_bytes"], direct["payload_bytes"])
        self.assertEqual(pages["misses"], direct["misses"])
        with self.assertRaises(ValueError):
            inventory(trace, 3305, pages=True)

    def test_preflight_accounts_for_page_padding(self):
        self.assertEqual(private_slots(13_100_000_000), 1024)
        self.assertEqual(private_slots(13_100_000_000, pages=True), 1024)
        self.assertEqual(private_slots(13_140_000_000), 1024)
        self.assertEqual(private_slots(13_140_000_000, pages=True), 896)

    def test_whole_page_pairs_keep_the_same_work(self):
        self.check_profiles("pages-768.json", 768, "overlap", "pages")

    def test_larger_private_cache_under_normal_pressure(self):
        from bench.profile import check_retention, report
        from bench.memory import verify, STOP
        from bench.archive_pair import verify_readings
        root = Path("docs/results")
        data = json.loads((root/"private-normal.json").read_text())
        self.assertEqual([row["slots"] for row in data], [1280, 3121])
        trace = json.loads((root/"routes/code.json").read_text())
        reference = json.loads((root/"repeats/0-code-reference.pair.json").read_text())["samples"]["reference"]
        for row in data:
            steps, slots = row["steps"], row["slots"]
            verify(row["memory"])
            verify_readings(row["host"], 0)
            self.assertEqual(row["memory"]["conditions"]["label"], "normal")
            self.assertEqual(row["memory"]["conditions"]["swap_growth_mib"], 0)
            self.assertEqual(row["host"][0]["args"][2:4], [str(slots), "--profile-overlap"])
            self.assertEqual([r["next"] for r in steps], [r["next"] for r in reference])
            check_retention(trace, steps, slots, "overlap")
            self.assertEqual(report(steps, 15), row["stages"])
            for key, value in inventory(trace, slots).items():
                self.assertEqual(row["metrics"][key], value)
            self.assertEqual(row["metrics"]["steps_per_sec"], 49e9 / sum(r["ns"] for r in steps[15:]))
            self.assertLessEqual(row["metrics"]["payload_bytes"],
                                 min(6_000_000_000, STOP-row["preflight_max_bytes"]-400_000_000))

    def test_1280_slot_retry_keeps_identical_expert_work(self):
        self.check_profiles("split-1280.json", 1280, "rows", "split")
