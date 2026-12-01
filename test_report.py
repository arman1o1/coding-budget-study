import csv
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from report import build_report, interval, load_groups, paired_interval


def row(task, solved, model="base", **changes):
    values = dict(dataset="fixture", task_id=task, model=model, prompt_style="code", policy="single",
                  budget=256, solved=solved, generated_tokens=15, hit_cap=False, latency_s=.2)
    return {**values, **changes}


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "rows.jsonl"

    def save(self, *rows):
        self.input.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def read(self, name):
        with (self.root / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_exact_boundaries(self):
        self.assertAlmostEqual(interval(0, 5)[1], 1-.025**(.2))
        self.assertAlmostEqual(interval(5, 5)[0], .025**(.2))
        self.assertEqual(interval(0, 5)[0], 0)
        low, high = paired_interval(0, 0, 20)
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertAlmostEqual(-low, high)

    def test_paired_by_id_and_task_set(self):
        self.save(row("a", False), row("b", True), row("b", True, "tuned"),
                  row("a", True, "tuned", generated_tokens=256, hit_cap=True),
                  row("different-task", False, "alt"))
        build_report(self.input, self.root)
        contrasts = self.read("contrasts.csv")
        matched, = [r for r in contrasts if r["status"] == "paired"]
        self.assertEqual((matched["b_wins"], matched["b_losses"], matched["ties"]), ("1", "0", "1"))
        self.assertAlmostEqual(float(matched["solve_rate_b_minus_a"]), .5)
        self.assertEqual([r["ci_low"] for r in contrasts if r["status"] != "paired"], ["", ""])
        details = self.read("paired_tasks.csv")
        self.assertEqual([(r["task_id"], r["b_minus_a"]) for r in details], [("a", "1"), ("b", "0")])
        summary = self.read("summary.csv")
        tuned, = [r for r in summary if r["model"] == "tuned"]
        self.assertEqual(float(tuned["cap_hit_rate"]), .5)
        self.assertEqual(float(tuned["mean_generated_tokens"]), 135.5)
        ElementTree.parse(self.root / "solve_rate.svg")

    def test_allow_only_single_factor_within_dataset(self):
        self.save(row("x", False), row("x", True, prompt_style="original"),
                  row("x", True, policy="repair"), row("x", True, budget=1024),
                  row("x", True, dataset="other"))
        build_report(self.input, self.root)
        self.assertEqual(sorted(r["factor"] for r in self.read("contrasts.csv")),
                         ["budget", "policy", "prompt_style"])

    def test_reject_duplicate_or_invalid_rows(self):
        for rows in [(row("a", False), row("a", True)), (row("a", "False"),),
                     (row("a", False, generated_tokens=257),), (row("a", False, latency_s=float("nan")),)]:
            with self.subTest(rows=rows):
                self.save(*rows)
                with self.assertRaisesRegex(ValueError, "rows.jsonl:"):
                    load_groups(self.input)

    def test_empty_second_model_file_cannot_complete_a_comparison(self):
        self.save(row("a", True))
        empty = self.root / "other.jsonl"
        empty.touch()
        with self.assertRaisesRegex(ValueError, "other.jsonl"):
            build_report(self.input, self.root, [empty])


if __name__ == "__main__":
    unittest.main()
