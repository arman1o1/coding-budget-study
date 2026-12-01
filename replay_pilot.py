"""Re-grade the two shipped pilot traces without loading a language model."""
import hashlib
import json
from pathlib import Path

from data_eval import load_tasks
from pilot import MODELS
from study import CONDITIONS, evaluate


def main():
    root = Path(__file__).resolve().parent
    tasks = {}
    for name in ("mbpp", "humaneval"):
        cohort = load_tasks(root / "data" / f"{name}.jsonl")
        selected = sorted(cohort, key=lambda task: hashlib.sha256(task["task_id"].encode()).digest())[:2]
        tasks.update({task["task_id"]: task for task in selected})
    expected = {(task, *condition) for task in tasks for condition in CONDITIONS}
    total_requests = 0
    for size, revision in MODELS.items():
        trace = root / "results/pilot" / f"qwen{size.replace('.', '')}.jsonl"
        seen = set()
        for line in trace.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["task_id"], row["prompt_style"], row["policy"], row["budget"])
            if key in seen or key not in expected or row["revision"] != revision:
                raise ValueError(f"{trace.name}: unexpected observation {key}")
            seen.add(key)
            remaining = iter(row["attempts"])

            def generate(messages, cap):
                attempt = next(remaining)
                if attempt["max_new_tokens"] != cap:
                    raise ValueError(f"{key}: generation cap changed")
                return attempt

            scored = evaluate(tasks[key[0]], *key[1:], generate)
            for field in ("solved", "grade", "public_feedback", "dataset", "generated_tokens", "hit_cap"):
                if row[field] != scored[field]:
                    raise ValueError(f"{key}: different {field}")
            if next(remaining, None) is not None:
                raise ValueError(f"{key}: unused completion")
            total_requests += len(row["attempts"])
        if seen != expected:
            raise ValueError(f"{trace.name}: missing conditions {expected - seen}")
        print(f"{trace.name}: verified all {len(seen)} scores", flush=True)
    print(f"Verified {total_requests} recorded generation requests.")


if __name__ == "__main__":
    main()
