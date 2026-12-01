"""Run the complete two-model study from pinned inputs and a trained adapter."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from audit_references import audit
from data_eval import load_tasks, prepare
from model_backend import BASE_MODEL, BASE_REVISION, _read_adapter
from report import build_report


def eligible_inputs(data, target, audit_result):
    """Use the same reference-qualified cohort for both models."""
    files = []
    total = 0
    if set(audit_result) != {"mbpp", "humaneval"}:
        raise ValueError("Expected reference audits for both study datasets")
    for name, result in audit_result.items():
        tasks = load_tasks(data / f"{name}.jsonl")
        if result["tasks"] != len(tasks):
            raise ValueError(f"Incomplete reference audit for {name}")
        failed = {r["task_id"] for r in result["failures"]}
        eligible = [t for t in tasks if t["task_id"] not in failed]
        if not eligible or len(tasks) - len(eligible) != len(failed):
            raise ValueError(f"Invalid eligible cohort for {name}")
        file = target / f"{name}.eligible.jsonl"
        file.write_bytes("".join(json.dumps(t)+"\n" for t in eligible).encode())
        files.append(file)
        total += len(eligible)
    return files, total


def record_environment(target, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA selected, but this PyTorch installation has no available CUDA GPU")
    if os.environ.get("CODING_BUDGET_WASM"):
        verifier = {"wasmtime": version("wasmtime")}
    else:
        image_id = subprocess.check_output(["docker","image","inspect","python:3.11-slim",
                                            "--format","{{.Id}}"], text=True).strip()
        verifier = {"docker_image": image_id}
    config = {"python": platform.python_version(), "platform": platform.platform(),
              "torch": torch.__version__, "transformers": version("transformers"),
              "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
              "cuda_runtime": torch.version.cuda, "verifier": verifier}
    path = target / "environment.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError("The software or device changed. Use a new output directory.")
    path.write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--revision", default=BASE_REVISION)
    args = p.parse_args()
    if not args.adapter.is_file():
        p.error(f"Missing full Nano-Flint adapter: {args.adapter}")
    _read_adapter(args.adapter)
    root = Path(__file__).resolve().parent
    target = args.out.resolve()
    target.mkdir(parents=True, exist_ok=True)
    record_environment(target, args.device)
    # Regenerate and checksum inputs before either arm is evaluated.
    data = target / "data"
    prepare(root / ".runtime", data)
    audit_result = audit(root / ".runtime", data)
    (target / "reference_audit.json").write_text(json.dumps(audit_result, indent=2)+"\n", encoding="utf-8")
    files, total = eligible_inputs(data, target, audit_result)
    arms = []
    for arm in ("base", "tuned"):
        db = target / f"{arm}.db"
        cmd = [sys.executable, str(root / "study.py"), "--db", str(db), "--model", BASE_MODEL,
               "--revision", args.revision, "--device", args.device, "--data", *map(str, files)]
        if arm == "tuned":
            cmd.extend(["--adapter", str(args.adapter.resolve())])
        subprocess.run(cmd, check=True)
        arms.append(db.with_suffix(".jsonl"))
    from study import CONDITIONS
    expected = total * len(CONDITIONS)
    combined = target / "results.jsonl"
    with combined.with_suffix(".tmp").open("w", encoding="utf-8") as out:
        for path in arms:
            rows = path.read_text(encoding="utf-8").splitlines()
            if len(rows) != expected:
                raise ValueError(f"Incomplete {path.name}: {len(rows)}/{expected} conditions")
            for row in rows:
                out.write(row+"\n")
    combined.with_suffix(".tmp").replace(combined)
    build_report(combined, target)


if __name__ == "__main__":
    main()
