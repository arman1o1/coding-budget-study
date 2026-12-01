"""Pinned coding tasks and isolated Python verification for the budget study."""
import argparse
import ast
import builtins
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request
import uuid


MBPP_REV = "64170b92c64837f51cec8bae8ac48bf6da8e6b54"
HE_REV = "b9453e8f1865df0a0057a1383767caa400acfbcf"
SOURCES = {
    "mbpp.json": (
        f"https://raw.githubusercontent.com/google-research/google-research/{MBPP_REV}/mbpp/sanitized-mbpp.json",
        "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9",
    ),
    "humaneval.jsonl.gz": (
        f"https://raw.githubusercontent.com/openai/human-eval/{HE_REV}/data/HumanEval.jsonl.gz",
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    ),
}
ORIGINAL_ID_HASH = "7652718d45c6bbf8a09184cf4d9f317ac3cb377341b4cd09180c747142bd4b53"


def read_source(cache, name):
    url, expected = SOURCES[name]
    path = cache / name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError(f"{name}: expected SHA-256 {expected}, got {digest}")
    if not path.exists():
        path.write_bytes(raw)
    return raw


def source_key(code):
    """Function body without docstrings, formatting, or the function signature."""
    try:
        decls = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    except SyntaxError:
        return ""
    if not decls:
        return ""
    body = decls[-1].body
    if ast.get_docstring(decls[-1]) is not None:
        body = body[1:]
    return ast.dump(ast.Module(body=body, type_ignores=[])) if body else ""


def public_check(row):
    entry = row["entry_point"]
    # These suites build all cases in loops. Use small, explicit public examples.
    manual = {
        "find_zero": "assert abs(poly([1, 2], find_zero([1, 2]))) < 1e-4",
        "decode_cyclic": "assert decode_cyclic('bca') == 'abc'",
        "decode_shift": "assert decode_shift('fgh') == 'abc'",
    }
    if entry in manual:
        return manual[entry]
    check = next(f for f in ast.parse(row["test"]).body if isinstance(f, ast.FunctionDef) and f.name == "check")
    for stmt in check.body:
        if not isinstance(stmt, ast.Assert):
            continue
        names = {n.id for n in ast.walk(stmt.test) if isinstance(n, ast.Name)}
        if "candidate" in names and names <= set(vars(builtins)) | {"candidate"}:
            return re.sub(r"\bcandidate\b", entry, ast.unparse(stmt))
    raise ValueError(f"No standalone public assertion for {entry}")


def prepare(cache, out):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    mbpp = json.loads(read_source(cache, "mbpp.json"))
    he = [json.loads(x) for x in gzip.decompress(read_source(cache, "humaneval.jsonl.gz")).splitlines()]
    original = sorted((r for r in mbpp if 11 <= r["task_id"] <= 284), key=lambda r: r["task_id"])
    ids = ",".join(str(r["task_id"]) for r in original)
    if len(original) != 150 or hashlib.sha256(ids.encode()).hexdigest() != ORIGINAL_ID_HASH:
        raise ValueError("Task IDs disagree with the published Nano-Flint evaluation history")
    mbpp_tasks = []
    for row in original:
        example = row["test_list"][0]
        match = re.search(r"assert\s+(?:\(?\s*)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", example)
        mbpp_tasks.append(dict(task_id=f"MBPP/{row['task_id']}", dataset="mbpp", prompt=row["prompt"],
                               entry_point=match.group(1) if match else "solution", example=example,
                               setup="\n".join(row["test_imports"]), tests="\n".join(row["test_list"])))
    # Compare against the entire sanitized source, including its training/validation tasks.
    body_keys = {source_key(r["code"]) for r in mbpp} - {""}
    names = {n.casefold() for r in mbpp for n in re.findall(r"(?m)^def (\w+)\(", r["code"])}
    normalized = lambda text: " ".join(re.findall(r"\w+", text.casefold()))
    prompts = {normalized(r["prompt"]) for r in mbpp}
    fresh, excluded = [], []
    for row in he:
        entry, prompt = row["entry_point"], row["prompt"]
        sig = next(f for f in ast.parse(prompt).body if isinstance(f, ast.FunctionDef) and f.name == entry)
        doc = (ast.get_docstring(sig) or "").split(">>>")[0]
        key = source_key(prompt + row["canonical_solution"])
        if (key and key in body_keys) or entry.casefold() in names or normalized(doc) in prompts:
            excluded.append(row["task_id"])
            continue
        body_keys.add(key)
        names.add(entry.casefold())
        prompts.add(normalized(doc))
        setup = "\n".join(prompt.splitlines()[:sig.lineno-1])
        fresh.append(dict(task_id=row["task_id"], dataset="humaneval", prompt=prompt, entry_point=entry,
                          example=public_check(row), setup=setup, tests=f"{row['test']}\ncheck({entry})"))
    metadata = {"sources": SOURCES, "historical_id_sha256": ORIGINAL_ID_HASH,
                "fresh_exclusions": excluded, "files": {}}
    for name, records in [("mbpp", mbpp_tasks), ("humaneval", fresh)]:
        blob = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in records).encode()
        (out / f"{name}.jsonl").write_bytes(blob)
        metadata["files"][name] = {"tasks": len(records), "sha256": hashlib.sha256(blob).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_tasks(path):
    tasks = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Task file must have nonempty, unique task IDs")
    for t in tasks:
        if not all(isinstance(t[k], str) for k in ("task_id","dataset","prompt","entry_point","example","setup","tests")):
            raise ValueError(f"Invalid task {t.get('task_id')}")
    return tasks


def extract_code(completion):
    # A capped answer can contain complete Python despite a missing final fence.
    block = re.search(r"^`{3}(?:python|py)?[ \t]*\r?\n(.*?)(?:^`{3}[ \t]*$|\Z)",
                      completion, re.IGNORECASE | re.DOTALL | re.MULTILINE)
    return block.group(1).strip() if block else completion.rsplit("</think>", 1)[-1].strip()


def verifier_script(task, code, public):
    tests = task["example"] if public else task["tests"]
    return (
        "import random, sys\n"
        "random.seed(0)\n"
        "env = {'__name__': '__candidate__'}\n"
        "try:\n"
        f"    exec({task['setup']!r}, env)\n"
        f"    exec(compile({code!r}, '<completion>', 'exec'), env)\n"
        f"    exec(compile({tests!r}, '<checks>', 'exec'), env)\n"
        "except AssertionError: sys.exit(21)\n"
        "except SyntaxError: sys.exit(22)\n"
        "except BaseException: sys.exit(23)\n"
        "sys.exit(42)\n"
    )


def docker_run(script):
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Verification needs Docker or the CODING_BUDGET_WASM runtime")
    name = f"coding-budget-{uuid.uuid4().hex}"
    cmd = [docker, "run", "--pull=never", "--name", name, "--rm", "-i", "--network=none",
           "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=32",
           "--memory=192m", "--memory-swap=192m", "--cpus=1", "--user=65534:65534",
           "--ulimit", "cpu=5:6", "--log-driver=none", "python:3.11-slim", "python", "-IB", "-"]
    try:
        result = subprocess.run(cmd, input=script.encode(), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=30)
    except subprocess.TimeoutExpired:
        # A client timeout can also be a daemon/startup error. Require a running container.
        state = subprocess.run([docker, "inspect", "--format", "{{.State.Running}}", name],
                               capture_output=True, text=True, timeout=10)
        try:
            if state.returncode or state.stdout.strip() != "true":
                raise RuntimeError("Docker timed out before verifier startup")
            return 25
        finally:
            subprocess.run([docker, "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
    if result.returncode in (125, 126, 127):
        raise RuntimeError(f"Docker failed to start verifier (status {result.returncode}); pull python:3.11-slim")
    return result.returncode


def _verify(task, completion, public):
    code = extract_code(completion)
    if not code:
        return False, "No Python implementation found."
    script = verifier_script(task, code, public)
    if os.environ.get("CODING_BUDGET_WASM"):
        from wasm_executor import run_script
        status = run_script(script)
    else:
        status = docker_run(script)
    if status == 42:
        return True, ""
    if not public:
        return False, "Test suite failed."
    return False, {21: "The visible assertion failed.", 22: "The implementation has invalid syntax.",
                   23: "The implementation raised an exception.", 25: "Execution exceeded its resource limit."}.get(
                       status, "The implementation did not complete the visible assertion.")


def verify_public(task, completion):
    return _verify(task, completion, True)


def verify(task, completion):
    return _verify(task, completion, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".runtime"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.cache, args.out), indent=2))
