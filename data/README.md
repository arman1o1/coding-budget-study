# Evaluation cohorts

The manifest pins the upstream files, their SHA-256 checksums, and the derived JSONL checksums. Running `python data_eval.py` from the project root rebuilds both cohorts. The prepared rows contain the task text, test setup, a visible example, and the final scoring suite. The runner sends only the task and visible example to the model. The final suite includes the visible case plus additional checks.

## MBPP

The 150 sanitized Mostly Basic Python Problems match the IDs in Nano-Flint’s published evaluation histories. The first assertion is the visible example. To reproduce the original prompt, the entry-point parser inspects its first function call. For 14 tasks the resulting name differs from every top-level function in the upstream solution. For example, an assertion wrapping the target function in `set(...)` can cause the prompt to request a function called `set`. These task IDs are 82, 85, 98, 111, 124, 137, 139, 140, 163, 232, 233, 246, 248 and 276. Consider this prompt artifact when examining failures.

The descriptions and tests are adapted from *Mostly Basic Python Problems*, Google Research, Austin et al. (2021), under CC BY 4.0. This project selects a subset, restructures records, extracts entry points, and omits reference solutions from the distributed evaluation file. [Pinned source](https://github.com/google-research/google-research/tree/64170b92c64837f51cec8bae8ac48bf6da8e6b54/mbpp) · [Dataset card](https://huggingface.co/datasets/google-research-datasets/mbpp) · [License](https://creativecommons.org/licenses/by/4.0/)

## HumanEval

The transfer cohort retains 153 of 164 OpenAI HumanEval tasks. The preparation script excludes matches against sanitized MBPP and earlier retained HumanEval rows using case-folded function names, normalized problem text and Python AST dumps of reference function bodies. The manifest lists the eleven exclusions. Semantic equivalents can survive these checks, and model pretraining may include either public dataset.

Each retained task exposes one assertion or an explicit example adapted for public use. This is a prompted full-function generation protocol. Its scores are specific to this study. The data originate from *Evaluating Large Language Models Trained on Code*, Chen et al. (2021), with OpenAI’s MIT license included alongside this file. [Pinned source](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf) · [License](LICENSE-HumanEval)

## Reference validation

With the verifier configured, run `python audit_references.py --out results/reference_audit.json` from the project root. This fetches or verifies the original, checksum-pinned data, then runs each upstream reference against the prepared public and final checks in the configured sandbox. `--limit 2` checks the same hash-selected tasks as the four-task model pilot.
