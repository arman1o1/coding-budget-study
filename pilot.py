"""Run the two small CPU model arms on four deterministic tasks, then pair the results."""
import argparse
from pathlib import Path
import subprocess
import sys

from report import build_report


MODELS = {
    "0.5": "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32",
    "1.5": "cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Directory with qwen-0.5.gguf and qwen-1.5.gguf")
    parser.add_argument("--server", type=Path, required=True, help="llama-server executable")
    parser.add_argument("--out", type=Path, default=Path("results/pilot"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    arms = []
    for size, checksum in MODELS.items():
        db = args.out / f"qwen{size.replace('.', '')}.db"
        subprocess.run([sys.executable, str(root/"study.py"), "--data", str(root/"data/mbpp.jsonl"),
                        str(root/"data/humaneval.jsonl"), "--limit", "2", "--db", str(db),
                        "--model", f"Qwen2.5-Coder-{size}B-Instruct-Q4_K_M", "--device", "cpu",
                        "--gguf", str(args.weights/f"qwen-{size}.gguf"), "--server", str(args.server),
                        "--revision", checksum], check=True)
        arms.append(db.with_suffix(".jsonl"))
    build_report(arms[0], args.out, arms[1:])


if __name__ == "__main__":
    main()
