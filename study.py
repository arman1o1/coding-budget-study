"""Run and resume a paired coding-budget experiment. One model per database."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from data_eval import load_tasks, verify, verify_public


ORIGINAL = ("You are Nano-Flint, an elite coding agent. First reason carefully step-by-step "
            "inside <think>...</think> tags, then output the final Python implementation inside "
            "a ```python ... ``` code block.")
CODE_ONLY = "Write the complete Python implementation inside a ```python``` code block. Output code only."
CONDITIONS = [(style, policy, budget) for style in ("original", "code-only")
              for policy, budget in (("single", 256), ("single", 1024), ("repair", 1024))]
ROOT = Path(__file__).resolve().parent


def messages_for(task, style):
    body = f"Task: {task['prompt']}\n"
    if task["example"]:
        body += f"Write a Python function '{task['entry_point']}' that satisfies assertions like:\n`{task['example']}`\n"
    else:
        body += f"Implement the complete function '{task['entry_point']}'.\n"
    if style == "original":
        body += "Provide your reasoning in <think></think> followed by the ```python``` code block."
    else:
        body += "Return the implementation only in a ```python``` code block."
    return [{"role": "system", "content": ORIGINAL if style == "original" else CODE_ONLY},
            {"role": "user", "content": body}]


def evaluate(task, style, policy, budget, generate, public=verify_public, grade=verify):
    messages = messages_for(task, style)
    attempts = []

    def attempt(cap):
        response = generate(messages, cap)
        if type(response["tokens"]) is not int or not 0 <= response["tokens"] <= cap:
            raise ValueError("Backend returned an invalid generated-token count")
        attempts.append(dict(response, max_new_tokens=cap))
        return response

    start = time.perf_counter()
    first = attempt(256 if policy == "repair" else budget)
    feedback = None
    if policy == "repair":
        passed, feedback = public(task, first["text"])
        if not passed:
            messages.extend([{"role": "assistant", "content": first["text"]},
                             {"role": "user", "content": f"The public example or syntax check failed: {feedback}. "
                              "Return a complete corrected implementation. Follow the original response format."}])
            attempt(budget - first["tokens"])
    solved, reason = grade(task, attempts[-1]["text"])
    return dict(task_id=task["task_id"], dataset=task["dataset"], prompt_style=style,
                policy=policy, budget=budget, solved=solved, grade=reason, public_feedback=feedback,
                attempts=attempts, generated_tokens=sum(a["tokens"] for a in attempts),
                hit_cap=any(a["cap_hit"] for a in attempts), latency_s=sum(a["latency_s"] for a in attempts),
                elapsed_s=time.perf_counter()-start)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(db, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        for (row,) in db.execute("SELECT result FROM observations ORDER BY rowid"):
            f.write(row + "\n")
    os.replace(f.name, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--limit", type=int, help="Fixed hash sample per dataset; omit for full cohort")
    p.add_argument("--model", required=True, help="HF model ID or local GGUF server alias")
    p.add_argument("--revision", required=True, help="HF commit or GGUF weight SHA-256")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--gguf", type=Path)
    p.add_argument("--server", type=Path, help="llama-server executable for --gguf")
    p.add_argument("--device", choices=["cpu","cuda","auto"], default="auto")
    p.add_argument("--dtype", choices=["float32","bfloat16","float16"], default="bfloat16")
    args = p.parse_args()
    if bool(args.server) != bool(args.gguf) or (args.gguf and args.adapter):
        p.error("use --gguf with --server, or use the Hugging Face backend with an optional --adapter")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.gguf and digest(args.gguf) != args.revision:
        p.error("GGUF checksum differs from --revision")
    tasks = []
    for file in args.data:
        cohort = sorted(load_tasks(file), key=lambda t: hashlib.sha256(t["task_id"].encode()).digest())
        tasks.extend(cohort[:args.limit])
    if len({(t["dataset"],t["task_id"]) for t in tasks}) != len(tasks):
        p.error("duplicate task in experiment cohort")
    label = args.model + ("+Nano-Flint" if args.adapter else "")
    config = dict(model=label, revision=args.revision, adapter=digest(args.adapter) if args.adapter else None,
                  inputs=[digest(p) for p in args.data], limit=args.limit, device=args.device, dtype=args.dtype,
                  server=digest(args.server) if args.server else None,
                  verifier="wasi" if os.environ.get("CODING_BUDGET_WASM") else "docker",
                  code={n:digest(ROOT/n) for n in ("study.py","data_eval.py","wasm_executor.py",
                                                    "model_backend.py","local_server.py")})
    args.db.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(args.db)) as db:
        db.executescript("CREATE TABLE IF NOT EXISTS metadata(id INTEGER PRIMARY KEY, config TEXT);"
                         "CREATE TABLE IF NOT EXISTS observations(key TEXT PRIMARY KEY, result TEXT);")
        encoded = json.dumps(config, sort_keys=True)
        with db:
            db.execute("INSERT OR IGNORE INTO metadata VALUES(1,?)", (encoded,))
        if db.execute("SELECT config FROM metadata WHERE id=1").fetchone()[0] != encoded:
            p.error("Database belongs to a different experiment configuration")
        from contextlib import ExitStack
        with ExitStack() as stack:
            backend = None
            for task in tasks:
                for style, policy, budget in CONDITIONS:
                    key = json.dumps([task["dataset"], task["task_id"], style, policy, budget])
                    if db.execute("SELECT 1 FROM observations WHERE key=?", (key,)).fetchone():
                        continue
                    if backend is None:
                        if args.server:
                            from local_server import serve
                            backend = stack.enter_context(serve(args.server, args.gguf, args.model))
                        else:
                            from model_backend import HFBackend
                            backend = HFBackend(args.model, revision=args.revision, adapter=args.adapter,
                                                device=args.device, dtype=args.dtype)
                    row = evaluate(task, style, policy, budget, backend.generate)
                    row.update(model=label, revision=args.revision)
                    with db:
                        db.execute("INSERT INTO observations VALUES(?,?)", (key, json.dumps(row)))
                    print(f"{task['task_id']} {style} {policy}/{budget} solved={row['solved']} tokens={row['generated_tokens']}", flush=True)
        export(db, args.db.with_suffix(".jsonl"))
        args.db.with_suffix(".manifest.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
