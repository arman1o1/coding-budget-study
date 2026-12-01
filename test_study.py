import unittest
import json
import tempfile
from pathlib import Path

from study import evaluate, messages_for
from experiment import eligible_inputs


TASK = dict(dataset="fixture", task_id="1", prompt="Return one.", entry_point="one",
            example="assert one() == 1", tests="SECRET")


class BudgetTests(unittest.TestCase):
    def test_repair_uses_remaining_budget_and_only_public_feedback(self):
        calls = []
        def generate(messages, cap):
            self.assertNotIn("SECRET", str(messages))
            calls.append(cap)
            return dict(text=str(cap), tokens=80, latency_s=0.1, cap_hit=False)
        row = evaluate(TASK, "code-only", "repair", 1024, generate,
                       public=lambda t, c: (False, "visible assertion failed"),
                       grade=lambda t, c: (c == "944", ""))
        self.assertEqual(calls, [256, 944])
        self.assertTrue(row["solved"])
        self.assertEqual(row["generated_tokens"], 160)

    def test_public_pass_stops_even_when_hidden_fails(self):
        row = evaluate(TASK, "original", "repair", 1024,
                       lambda m, cap: dict(text="pass", tokens=cap, latency_s=1, cap_hit=True),
                       public=lambda t, c: (True, ""), grade=lambda t, c: (False, "failed"))
        self.assertEqual(len(row["attempts"]), 1)
        self.assertFalse(row["solved"])

    def test_budget_violation_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "token count"):
            evaluate(TASK, "original", "single", 256, lambda m, cap: dict(tokens=cap+1))

    def test_original_prompt_preserves_example(self):
        messages = messages_for(TASK, "original")
        self.assertIn("step-by-step", messages[0]["content"])
        self.assertIn("`assert one() == 1`", messages[1]["content"])
        self.assertNotIn("SECRET", str(messages))

    def test_reference_qualification_excludes_only_failed_tasks(self):
        root = Path(__file__).resolve().parent
        audit = json.loads((root/"results/reference_audit.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            files, count = eligible_inputs(root/"data", Path(temp), audit)
            ids = {json.loads(line)["task_id"] for file in files for line in file.read_text().splitlines()}
            self.assertEqual(count, 299)
            self.assertEqual(count, len(ids))
            self.assertIn("MBPP/168", ids)
            self.assertNotIn("MBPP/123", ids)
