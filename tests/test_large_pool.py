import json
from pathlib import Path
import unittest

from bench.archive_pair import verify_readings
from bench.capacity import inventory, slot_stride
from bench.long import placement
from bench.memory import verify
from bench.pairs import commands, score
from bench.profile import check_retention, report

ROOT = Path("docs/results")


def load(name):
    return json.loads((ROOT / name).read_text())


class LargePoolTests(unittest.TestCase):
    def check_conditions(self, memory, host):
        verify(memory)
        verify_readings(host, 0)
        self.assertEqual(memory["conditions"]["label"], "normal")
        self.assertEqual(memory["conditions"]["swap_growth_mib"], 0)

    def test_equal_byte_budget_preserves_predictions(self):
        data = load("pages-6gb.json")
        self.assertEqual([(r["label"],r["first"]) for r in data], [("code","overlap"), ("prose","pages")])
        for pair in data:
            label = pair["label"]
            trace = load(f"routes/{label}.json")
            oracle, = (ROOT/"repeats").glob(f"0-{label}-*.pair.json")
            reference = json.loads(oracle.read_text())["samples"]["reference"]
            rates = {}
            for mode, row in pair["runs"].items():
                pages = mode == "pages"
                slots = 6_000_000_000 // slot_stride(pages)
                self.assertEqual(row["slots"], slots)
                self.assertEqual(row["mode"], mode)
                self.check_conditions(row["memory"], row["host"])
                for key, value in inventory(trace, slots, pages=pages).items():
                    self.assertEqual(value, row["metrics"][key])
                steps = row["steps"]
                check_retention(trace, steps, slots, mode)
                self.assertEqual([s["next"] for s in steps], [s["next"] for s in reference])
                prefix = sum(t["prompt"] for t in trace)
                self.assertEqual(report(steps, prefix), row["stages"])
                rates[mode] = (64-prefix)*1e9/sum(s["ns"] for s in steps[prefix:])
                self.assertEqual(rates[mode], row["metrics"]["steps_per_sec"])
            self.assertEqual(pair["ratio"], rates["pages"]/rates["overlap"])

    def test_fastest_matching_placement_used_for_fresh_code_pair(self):
        trials = load("placement-normal.json")
        trace = load("routes/code.json")
        ids = [t["token"] for t in trace]
        prefix = sum(t["prompt"] for t in trace)
        cpu = load("repeats/0-code-reference.pair.json")["samples"]["reference"]
        self.assertEqual([r["layers"] for r in trials], [41,24,12,0])
        exact = {}
        for run in trials:
            layers = run["layers"]
            self.check_conditions(run["memory"], run["host"])
            self.assertEqual(run["host"][0]["args"], commands(ids,3156,True,layers=layers)["reference"])
            self.assertEqual(placement("\n".join(run["placement_log"]), layers), run["metal_mib"])
            rows = run["samples"]
            self.assertEqual([s["token"] for s in rows], ids)
            self.assertTrue(all(s["ns"]>0 for s in rows))
            changed = [i for i,(a,b) in enumerate(zip(rows,cpu,strict=True),1) if a["next"]!=b["next"]]
            self.assertEqual(changed, run["different_choices"])
            rate = (64-prefix)*1e9/sum(r["ns"] for r in rows[prefix:])
            self.assertEqual(rate, run["tokens_per_sec"])
            if not changed:
                exact[layers] = rate

        best = max(exact, key=exact.get)
        pair = load("pairs/code-3156-native.json")
        self.assertEqual(pair.get("metal_layers",0), best)
        programs = commands(ids,3156,True,layers=best,overlap=True)
        for engine in programs:
            self.check_conditions(pair["memory"][engine], pair["host"][engine])
            self.assertEqual(pair["host"][engine][0]["args"], programs[engine])
        rows = pair["samples"]
        self.assertNotEqual(rows["reference"], next(r["samples"] for r in trials if r["layers"]==best))
        self.assertEqual(list(score(rows["native"], rows["reference"], ids, prefix)), pair["rates_and_ratio"])
        self.assertEqual([s["next"] for s in rows["native"]], [s["next"] for s in cpu])
