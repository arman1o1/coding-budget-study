"""Compare completed coding-budget runs. All intervals are over tasks."""
import argparse
from collections import defaultdict
import csv
from dataclasses import astuple, dataclass, replace
from functools import lru_cache
from html import escape
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median


@dataclass(frozen=True, order=True)
class Arm:
    dataset: str
    model: str
    prompt_style: str
    policy: str
    budget: int


ARM_FIELDS = list(Arm.__dataclass_fields__)


def load_groups(path, groups=None):
    if groups is None:
        groups = defaultdict(dict)
    rows_read = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                for key in ["dataset", "task_id", "model", "prompt_style", "policy"]:
                    if not isinstance(row[key], str) or not row[key].strip():
                        raise ValueError(f"{key} must be a nonempty string")
                for key in ["budget", "generated_tokens"]:
                    if type(row[key]) is not int:
                        raise ValueError(f"{key} must be an integer")
                if row["budget"] < 1 or not 0 <= row["generated_tokens"] <= row["budget"]:
                    raise ValueError("invalid budget or generated token count")
                seconds = row["latency_s"]
                if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("latency_s must be finite and nonnegative")
                for key in ["solved", "hit_cap"]:
                    if type(row[key]) is not bool:
                        raise ValueError(f"{key} must be a boolean")
                arm = Arm(**{field: row[field] for field in ARM_FIELDS})
                if row["task_id"] in groups[arm]:
                    raise ValueError(f"duplicate {arm}, task {row['task_id']}")
                groups[arm][row["task_id"]] = row
                rows_read += 1
            except (KeyError, ValueError, TypeError) as err:
                raise ValueError(f"{path}:{line_number}: {err}") from err
    if not rows_read:
        raise ValueError(f"{path}: input contains no completed tasks")
    return groups


@lru_cache(maxsize=128)
def log_binomials(n):
    return tuple(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                 for i in range(n + 1))


@lru_cache(maxsize=4096)
def upper_bound(k, n, tail):
    """One-sided Clopper-Pearson upper limit, by inversion of the binomial CDF."""
    if k == n:
        return 1.0
    lo, hi = 0., 1.
    coefficients = log_binomials(n)[:k + 1]
    for _ in range(48):
        p = (lo + hi) / 2
        a, b = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(c + i * a + (n-i) * b) for i, c in enumerate(coefficients))
        if cdf > tail:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2


def interval(k, n, tail=.025):
    return 1 - upper_bound(n-k, n, tail), upper_bound(k, n, tail)


def paired_interval(wins, losses, n):
    # For each paired task B-A is +1, -1, or 0. A Bonferroni construction
    # covers both discordant probabilities simultaneously with >=95% coverage.
    win_lo, win_hi = interval(wins, n, .0125)
    loss_lo, loss_hi = interval(losses, n, .0125)
    return win_lo - loss_hi, win_hi - loss_lo


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot(groups, points, path):
    width, height = 1050, 0
    panels = []
    colors = ("#205a99", "#b2472c", "#067364", "#813d91", "#865900", "#6f527d")
    for dataset in sorted({arm.dataset for arm in groups}):
        series = defaultdict(list)
        for arm in sorted(groups):
            if arm.dataset == dataset:
                series[replace(arm, budget=0)].append(arm)
        y0, graph_height = height + 78, 220
        right, left = 960, 76
        xmax = max(1, max(points[a][0] for arms in series.values() for a in arms))
        panels.append(f'<text x="24" y="{height+28}" font-size="19">{escape(dataset)}</text>')
        panels.append(f'<text x="24" y="{height+54}">Fraction solved (95% exact intervals)</text>')
        for i in range(5):
            x, y = left + (right-left)*i/4, y0 + graph_height*(1-i/4)
            panels.append(f'<path d="M{left} {y}H{right}" stroke="#d6dde4"/>')
            panels.append(f'<text x="{left-10}" y="{y+5}" text-anchor="end">{i*25}%</text>')
            panels.append(f'<text x="{x}" y="{y0+graph_height+23}" text-anchor="middle">{xmax*i/4:.0f}</text>')
        legend_y = y0 + graph_height + 67
        panels.append(f'<text x="{(left+right)/2}" y="{legend_y-18}" text-anchor="middle">Mean generated tokens per task (all attempts)</text>')
        for i, (series_arm, arms) in enumerate(sorted(series.items())):
            color = colors[i % len(colors)]
            dashed = "5 3" if i >= len(colors) else "none"
            label = " / ".join([series_arm.model, series_arm.prompt_style, series_arm.policy])
            y = legend_y + i*22 + 8
            panels.append(f'<path d="M{left} {y-5}h30" stroke="{color}" stroke-width="3" stroke-dasharray="{dashed}"/>')
            panels.append(f'<text x="{left+40}" y="{y}">{escape(label)}</text>')
            coords = []
            for arm in arms:
                tokens, rate, low, high = points[arm]
                x = left + (right-left)*tokens/xmax
                y = y0 + graph_height*(1-rate)
                coords.append(f"{x:.2f},{y:.2f}")
                panels.append(f'<g><title>{escape(label)}, cap {arm.budget}, n={len(groups[arm])}, solved {rate:.1%}</title>'
                              f'<path d="M{x} {y0+graph_height*(1-low)}V{y0+graph_height*(1-high)}" stroke="{color}" opacity=".6"/>'
                              f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}"/></g>')
            if all(groups[arm].keys() == groups[arms[0]].keys() for arm in arms):
                panels.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="1.5" stroke-dasharray="{dashed}"/>')
        height = legend_y + len(series)*22 + 22
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
                    f'font-family="sans-serif" font-size="14" fill="#13273c"><title>Solve rate versus generated tokens</title>'
                    '<rect width="100%" height="100%" fill="white"/>' + "".join(panels) + '</svg>', encoding="utf-8")


def build_report(input_path, out, additional_paths=()):
    groups = load_groups(input_path)
    for path in additional_paths:
        load_groups(path, groups)
    out.mkdir(parents=True, exist_ok=True)
    summary, points = [], {}
    for arm, tasks in sorted(groups.items()):
        rows = list(tasks.values())
        n = len(rows)
        solved = sum(r["solved"] for r in rows)
        tokens = mean(r["generated_tokens"] for r in rows)
        low, high = interval(solved, n)
        points[arm] = (tokens, solved/n, low, high)
        summary.append((*astuple(arm), n, solved, solved/n, low, high, tokens,
                        mean(r["hit_cap"] for r in rows), mean(r["latency_s"] for r in rows),
                        median(r["latency_s"] for r in rows)))
    write_csv(out / "summary.csv", ARM_FIELDS + ["n", "solved", "solve_rate", "ci_low", "ci_high",
              "mean_generated_tokens", "cap_hit_rate", "mean_latency_s", "median_latency_s"], summary)

    contrasts, tasks_out = [], []
    for a, b in combinations(sorted(groups), 2):
        changed = [f for f in ARM_FIELDS if getattr(a, f) != getattr(b, f)]
        if len(changed) != 1 or changed[0] == "dataset":
            continue
        first, second = groups[a], groups[b]
        pair_id = len(contrasts) + 1
        prefix = (pair_id, changed[0], *astuple(a), *astuple(b)[1:], len(first), len(second),
                  len(first.keys() & second.keys()))
        if first.keys() != second.keys():
            contrasts.append((*prefix, "unmatched_task_sets", *([None] * 6)))
            continue
        wins, losses = 0, 0
        for task in sorted(first):
            x, y = first[task], second[task]
            d = int(y["solved"]) - int(x["solved"])
            wins += int(d == 1)
            losses += int(d == -1)
            tasks_out.append((pair_id, a.dataset, task, int(x["solved"]), int(y["solved"]), d,
                              x["generated_tokens"], y["generated_tokens"], x["hit_cap"], y["hit_cap"],
                              x["latency_s"], y["latency_s"]))
        n = len(first)
        contrasts.append((*prefix, "paired", wins, losses, n-wins-losses, (wins-losses)/n, *paired_interval(wins, losses, n)))
    names = ["pair_id", "factor", "dataset"] + ["a_"+f for f in ARM_FIELDS[1:]] + ["b_"+f for f in ARM_FIELDS[1:]]
    write_csv(out / "contrasts.csv", names + ["n_a", "n_b", "n_shared", "status", "b_wins", "b_losses",
              "ties", "solve_rate_b_minus_a", "ci_low", "ci_high"], contrasts)
    write_csv(out / "paired_tasks.csv", ["pair_id", "dataset", "task_id", "solved_a", "solved_b", "b_minus_a",
              "tokens_a", "tokens_b", "hit_cap_a", "hit_cap_b", "latency_s_a", "latency_s_b"], tasks_out)
    rescues = []
    for short, first in sorted(groups.items()):
        if short.policy != "single" or short.budget != 256:
            continue
        long = groups.get(replace(short, budget=1024))
        if long is None or first.keys() != long.keys():
            continue
        failed = [k for k, row in first.items() if not row["solved"]]
        capped = [k for k in failed if first[k]["hit_cap"]]
        rescues.append((short.dataset, short.model, short.prompt_style, len(first), len(failed),
                        len(capped), sum(long[k]["solved"] for k in capped),
                        sum(long[k]["solved"] for k in failed if not first[k]["hit_cap"]),
                        sum(row["solved"] and not long[k]["solved"] for k, row in first.items())))
    write_csv(out / "budget_rescues.csv", ["dataset","model","prompt_style","tasks","failed_at_256",
              "failed_and_capped_at_256","rescued_after_cap","rescued_without_cap",
              "solved_at_256_lost_at_1024"], rescues)
    plot(groups, points, out / "solve_rate.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="Completed per-task JSONL files from the same protocol")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        build_report(args.input[0], args.out, args.input[1:])
    except (OSError, ValueError) as err:
        parser.exit(2, f"{err}\n")
