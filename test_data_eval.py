import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_eval import extract_code, load_tasks, read_source, verifier_script, verify_public


DATA = Path(__file__).resolve().parent / "data"


class DataEvalTests(unittest.TestCase):
    def test_frozen_cohorts_match_manifest(self):
        manifest = json.loads((DATA / "manifest.json").read_text())
        for name in ("mbpp", "humaneval"):
            file = DATA / f"{name}.jsonl"
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), manifest["files"][name]["sha256"])
            rows = load_tasks(file)
            self.assertEqual(len(rows), manifest["files"][name]["tasks"])
            self.assertTrue(all(t["dataset"] == name and t["example"].startswith("assert ") for t in rows))
            self.assertTrue(all("canonical_solution" not in t for t in rows))

    def test_corrupt_cache_fails_before_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "mbpp.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_source(folder, "mbpp.json")

    def test_public_script_uses_only_visible_assertion(self):
        task = dict(example="assert f(1) == 2", setup="", tests="assert f(823) == 19")
        self.assertNotIn("823", verifier_script(task, "def f(x): return x + 1", public=True))
        self.assertIn("823", verifier_script(task, "def f(x): return x + 1", public=False))

    def test_capped_fence_preserves_valid_code(self):
        self.assertEqual(extract_code("Thoughts\n```python\ndef f(x): return x"), "def f(x): return x")

    def test_verifier_setup_error_propagates(self):
        task = dict(example="assert f(1)", setup="", tests="")
        with patch.dict("os.environ", {"CODING_BUDGET_WASM": ""}):
            with patch("data_eval.docker_run", side_effect=RuntimeError("Docker unavailable")):
                with self.assertRaisesRegex(RuntimeError, "Docker unavailable"):
                    verify_public(task, "def f(x): return True")


if __name__ == "__main__":
    unittest.main()
