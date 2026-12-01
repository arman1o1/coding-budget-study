# Archived 7B comparison

Each row compares the same 150 sanitized MBPP tasks. The final row counts tasks each model solved during repair after missing on its first attempt. Its delta measures the change in the tuned model's lead. All deltas are Nano-Flint minus base, in percentage points.

| Outcome | Base | Nano-Flint | Base only | Nano-Flint only | Delta (pp) | Paired 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|
| First attempt | 48 | 118 | 2 | 72 | +46.7 | [+33.4, +57.3] |
| After repair | 119 | 124 | 12 | 17 | +3.3 | [-8.2, +14.6] |
| Additional solves from repair | 71 | 6 | 67 | 2 | -43.3 | [-54.0, -30.2] |

Intervals treat tasks as independent draws and use the two discordant outcome probabilities with simultaneous Bonferroni-adjusted Clopper–Pearson bounds. The observed counts are exact for this cohort.

The original evaluator used 256 tokens for the first attempt and up to 384 more after failure. It could pass the text of a failed scoring assertion into the repair prompt. It also required a complete Python fence. The logs omit generated-token counts, finish reasons and completion text, so the contribution of truncation cannot be estimated from them. [Original evaluator](https://github.com/arman1o1/nano-flint-moe-grpo/blob/010d94c64b7479397c062f49053993e714713914/colab_train_7b.py) · [Archived histories](https://github.com/arman1o1/nano-flint-moe-grpo/tree/010d94c64b7479397c062f49053993e714713914/colab_out_7b)
