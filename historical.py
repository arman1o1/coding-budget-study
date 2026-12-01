"""Pair the archived Nano-Flint outcome histories without regenerating completions."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from report import paired_interval, write_csv


REVISION = "010d94c64b7479397c062f49053993e714713914"
REPO = "https://github.com/arman1o1/nano-flint-moe-grpo"
RAW = f"https://raw.githubusercontent.com/arman1o1/nano-flint-moe-grpo/{REVISION}/colab_out_7b"
HISTORY_SHA256 = {
    "base": "81916f5f54190464c11f414fa555b75524ec820ae86b6382923af99d54282ec2",
    "flint": "a81cc96199bac5cf2caa1c11b9ba31ce8c31e7bc773bef4cc6bf01086ec17573",
}


def outcomes(group, source):
    filename = f"{group}_eval_history.json"
    if source is None:
        with urlopen(f"{RAW}/{filename}", timeout=45) as stream:
            raw = stream.read()
    else:
        raw = (source / filename).read_bytes()
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if digest != HISTORY_SHA256[group]:
        raise ValueError(f"{filename} differs from the pinned Nano-Flint history")
    records = json.loads(raw)
    indexed = {}
    for row in records:
        task = row["task_id"]
        if task in indexed:
            raise ValueError(f"Duplicate task {task} in {filename}")
        first, final = row["turn1_pass"], row["final_pass"]
        if first not in (0, 1) or final not in (0, 1) or first > final:
            raise ValueError(f"Inconsistent pass outcomes for task {task}")
        if row["t2_attempted"] != (first == 0) or row["turn2_repaired"] != final-first:
            raise ValueError(f"Inconsistent repair outcomes for task {task}")
        indexed[task] = (int(first), int(final))
    return indexed, digest


def contrast(base, flint):
    pairs = list(zip(base, flint, strict=True))
    wins = pairs.count((0, 1))
    losses = pairs.count((1, 0))
    return dict(n=len(pairs), base=sum(base), flint=sum(flint), flint_only=wins, base_only=losses,
                both=pairs.count((1, 1)), neither=pairs.count((0, 0)), delta=(wins-losses)/len(pairs),
                ci95=paired_interval(wins, losses, len(pairs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local colab_out_7b directory; defaults to pinned upstream")
    parser.add_argument("--out", type=Path, default=Path("results/historical"))
    args = parser.parse_args()
    base, base_sha = outcomes("base", args.source)
    flint, flint_sha = outcomes("flint", args.source)
    if len(base) != 150 or set(base) != set(flint):
        raise ValueError("The histories must cover the same 150 tasks.")
    ids = sorted(base)
    rows = [(i, *base[i], *flint[i]) for i in ids]
    result = {
        "revision": REVISION, "source": f"{REPO}/tree/{REVISION}/colab_out_7b",
        "lf_normalized_sha256": {"base_eval_history.json": base_sha, "flint_eval_history.json": flint_sha},
        "first": contrast([base[i][0] for i in ids], [flint[i][0] for i in ids]),
        "final": contrast([base[i][1] for i in ids], [flint[i][1] for i in ids]),
        "change_in_gap": contrast([base[i][1]-base[i][0] for i in ids], [flint[i][1]-flint[i][0] for i in ids]),
    }
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out/"tasks.csv", ["task_id", "base_first", "base_final", "flint_first", "flint_final"], rows)
    (args.out/"paired.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    table = []
    for label, key in [("First attempt", "first"), ("After repair", "final"), ("Additional solves from repair", "change_in_gap")]:
        s = result[key]
        lo, hi = s["ci95"]
        table.append(f"| {label} | {s['base']} | {s['flint']} | {s['base_only']} | {s['flint_only']} | "
                     f"{s['delta']*100:+.1f} | [{lo*100:+.1f}, {hi*100:+.1f}] |")
    (args.out/"README.md").write_text(
        "# Archived 7B comparison\n\n"
        "Each row compares the same 150 sanitized MBPP tasks. The final row counts tasks each model "
        "solved during repair after missing on its first attempt. Its delta measures the change in "
        "the tuned model's lead. All deltas are Nano-Flint minus base, in percentage points.\n\n"
        "| Outcome | Base | Nano-Flint | Base only | Nano-Flint only | Delta (pp) | Paired 95% CI (pp) |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(table) + "\n\n"
        "Intervals treat tasks as independent draws and use the two discordant outcome probabilities "
        "with simultaneous Bonferroni-adjusted Clopper–Pearson bounds. The observed counts are exact for this cohort.\n\n"
        "The original evaluator used 256 tokens for the first attempt and up to 384 more after failure. "
        "It could pass the text of a failed scoring assertion into the repair prompt. It also required "
        "a complete Python fence. The logs omit generated-token counts, finish reasons and completion text, "
        "so the contribution of truncation cannot be estimated from them. "
        f"[Original evaluator]({REPO}/blob/{REVISION}/colab_train_7b.py) · "
        f"[Archived histories]({result['source']})\n", encoding="utf-8")


if __name__ == "__main__":
    main()
