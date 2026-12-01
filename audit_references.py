"""Check reference answers with the study's public and final verifiers."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from data_eval import load_tasks, read_source, verify, verify_public


def audit(cache, data, limit=None):
    sources = {}
    for row in json.loads(read_source(cache, "mbpp.json")):
        sources[f"MBPP/{row['task_id']}"] = row["code"]
    for raw in gzip.decompress(read_source(cache, "humaneval.jsonl.gz")).splitlines():
        row = json.loads(raw)
        sources[row["task_id"]] = row["prompt"] + row["canonical_solution"]
    results = {}
    for name in ("mbpp", "humaneval"):
        tasks = load_tasks(data / f"{name}.jsonl")
        tasks.sort(key=lambda t: hashlib.sha256(t["task_id"].encode()).digest())
        errors = []
        selected = tasks[:limit]
        for task in selected:
            task_id = task["task_id"]
            public, message = verify_public(task, sources[task_id])
            final, _ = verify(task, sources[task_id])
            if not public or not final:
                errors.append({"task_id": task_id, "public": public, "public_feedback": message, "final": final})
        results[name] = {"tasks": len(selected), "failures": errors}
        print(json.dumps({name: results[name]}), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".runtime"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.cache, args.data, args.limit)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
