import json
from pathlib import Path
import unittest

from bench.archive_pair import verify_readings
from bench.capacity import inventory, slot_stride
from bench.long import metrics, placement, turn_commands
from bench.conditions import summary
from bench.memory import verify
from bench.pairs import commands, score
from bench.profile import check_retention, expert_block_ms, report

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
        programs = commands(ids, 3156, True, layers=best, overlap=True)
        for first in ("native", "reference"):
            pair = load(f"pairs/code-3156-{first}.json")
            self.assertEqual(pair["first"], first)
            self.assertEqual(pair.get("metal_layers", 0), best)
            for engine in programs:
                self.check_conditions(pair["memory"][engine], pair["host"][engine])
                self.assertEqual(pair["host"][engine][0]["args"], programs[engine])
            rows = pair["samples"]
            self.assertNotEqual(rows["reference"], next(r["samples"] for r in trials if r["layers"]==best))
            self.assertEqual(list(score(rows["native"], rows["reference"], ids, prefix)), pair["rates_and_ratio"])
            self.assertEqual([s["next"] for s in rows["native"]], [s["next"] for s in cpu])

    def test_large_pool_reproduces_all_four_replies(self):
        self.check_conversations(3156, (("orchard", "reference"), ("library", "native")))

    def test_rebuilt_kernels_reproduce_all_replies_in_reverse_order(self):
        self.check_conversations(2560, (("orchard", "native"), ("library", "reference")))

    def check_conversations(self, slots, cases):
        for label, first in cases:
            data = load(f"{label}-{slots}.json")
            self.assertEqual(data["first"], first)
            self.assertEqual(data["slots"], slots)
            self.assertEqual(data["schedule"], "overlap")
            self.assertEqual(data["metal_layers"], 0)
            self.assertEqual(data["limit"], 128)
            prior = load(f"{label}-cpu-matched.json")["samples"]["reference"]["turns"]
            prompts = [t["input"] for t in prior]
            programs = turn_commands(prompts, 0, 128, slots, True)
            for engine, args in programs.items():
                verify(data["memory"][engine])
                verify_readings(data["host"][engine], 0)
                self.assertEqual(data["host"][engine][0]["args"], args)
                turns = data["samples"][engine]["turns"]
                self.assertEqual([t["output"] for t in turns], [t["output"] for t in prior])
            rates = metrics(data["samples"]["native"], data["samples"]["reference"], prompts, 128)
            self.assertEqual(rates["steps"], 254)
            for key, value in {**rates, **summary(data["memory"])}.items():
                self.assertEqual(data[key], value)
            self.assertEqual(data["swap_growth_mib"], 0)

    def test_concurrent_shared_expert_preserves_work_in_both_orders(self):
        for runs in self.validate_ordered_pairs("shared", 3156):
            # Only the final addition remains in the shared interval.
            # Compare the entire block across the two schedules.
            self.assertLess(expert_block_ms(runs["shared"]["stages"]),
                            expert_block_ms(runs["control"]["stages"]))

    def test_vector_reduction_reproduces_all_reference_choices(self):
        self.assertEqual(len(self.validate_ordered_pairs("lanes", 2048)), 4)

    def validate_ordered_pairs(self, candidate, slots):
        data = load(f"{candidate}-{slots}.json")
        self.assertEqual([(p["label"], p["first"]) for p in data],
                         [("code","control"), ("prose",candidate), ("code",candidate), ("prose","control")])
        return [self.check_profile_pair(pair, candidate, slots) for pair in data]

    def check_profile_pair(self, pair, candidate, slots, *, normal=True, same_reads=True):
        label = pair["label"]
        trace = load(f"routes/{label}.json")
        prefix = sum(t["prompt"] for t in trace)
        path, = (ROOT/"repeats").glob(f"0-{label}-*.pair.json")
        cpu = json.loads(path.read_text())["samples"]["reference"]
        runs = pair["runs"]
        for run in runs.values():
            memory = run["memory"]
            verify(memory)
            verify_readings(run["host"], memory["conditions"]["pair_swap_mib"])
            if normal:
                self.assertEqual(memory["conditions"]["label"], "normal")
                self.assertEqual(memory["conditions"]["swap_growth_mib"], 0)
            self.assertEqual(run["slots"], slots)
            rows = run["steps"]
            self.assertEqual([r["next"] for r in rows], [r["next"] for r in cpu])
            check_retention(trace, rows, slots, "overlap")
            self.assertEqual(report(rows, prefix), run["stages"])
            self.assertEqual(run["metrics"]["steps_per_sec"],
                             (64-prefix)*1e9 / sum(r["ns"] for r in rows[prefix:]))
        if same_reads:
            for field in ("issued", "useful", "misses"):
                self.assertEqual([s[field] for s in runs[candidate]["steps"]],
                                 [s[field] for s in runs["control"]["steps"]])
        self.assertEqual(pair["ratio"], runs[candidate]["metrics"]["steps_per_sec"] /
                         runs["control"]["metrics"]["steps_per_sec"])
        return runs

    def test_interleaved_integer_reductions_have_both_orders_and_exact_rows(self):
        from statistics import median
        data = load("integer-reduction.json")
        for run in data.values():
            self.check_conditions(run["memory"], run["host"])
        exact = data["reference"]["rows"]
        self.assertEqual(len(exact), 12)
        self.assertTrue(all(line.endswith("mismatches 0 max error 0") for line in exact))
        samples = data["interleaved"]["rows"]
        self.assertEqual([(t,i) for t,i,a,b in samples], [(t,i) for t in (12,13) for i in range(32)])
        self.assertTrue(all(a>0 and b>0 for t,i,a,b in samples))
        for kind in (12,13):
            for order in (0,1):
                # Pair on the same activation before taking the median to
                # avoid weighting unusually slow passes more heavily.
                ratios = [a/b for t,i,a,b in samples if t==kind and i%2==order]
                self.assertEqual(median(ratios), data["interleaved"]["ratios"][str(kind)][order])

    def test_idle_forecasts_alter_reads_but_preserve_routes_and_choices(self):
        pairs = load("idle-2048.json")
        self.assertEqual([(p["label"], p["first"]) for p in pairs], [("code","control"), ("prose","idle")])
        for pair in pairs:
            runs = self.check_profile_pair(pair, "idle", 2048, same_reads=False)
            for a,b in zip(runs["idle"]["steps"], runs["control"]["steps"], strict=True):
                self.assertGreaterEqual(a["issued"]-b["issued"], a["useful"]-b["useful"])
                self.assertGreaterEqual(a["useful"], b["useful"])

    def test_q8_pairs_keep_attention_inputs_and_predictions(self):
        data = load("q8-pairs.json")
        probe = data["isolated"]
        self.check_conditions(probe["memory"], probe["host"])
        tensors = ["blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.3.attn_q.weight"]
        self.assertEqual([(t,i) for t,i,a,b in probe["samples"]], [(t,i) for t in tensors for i in range(32)])
        self.assertTrue(all(a>0 and b>0 for _,_,a,b in probe["samples"]))
        self.assertEqual({p["label"] for p in data["pairs"]}, {"code", "prose"})
        for pair in data["pairs"]:
            self.check_profile_pair(pair, "candidate", 1280, normal=False)
            for key, value in summary({k:r["memory"] for k,r in pair["runs"].items()}).items():
                self.assertEqual(pair[key], value)
