# Coding accuracy under a fixed generation budget

Does Nano-Flint solve more problems at the same budget, or does the base model catch up when given more room? This study pairs models on identical programming problems, varies the prompt and generation cap, and keeps a retry within the same total budget as a single long attempt.

## Results available here

- **Original 7B experiment, reanalyzed.** On the same 150 MBPP problems, Nano-Flint solved 72 first attempts the base missed and missed two the base solved. After one repair opportunity, those counts were 17 and 12. The paired difference fell from +46.7 to +3.3 percentage points. The final 95% interval spans −8.2 to +14.6 points. The historical evaluator sometimes supplied a failed scoring assertion during repair and required a closed code fence. Its logs omit completion text, token usage and stop reasons. [Paired results and intervals](results/historical/README.md)
- **Local CPU pilot.** Two hash-selected MBPP tasks and two HumanEval tasks exercise the new protocol with small quantized Qwen models. On MBPP/168, the 0.5B model's original prompt produced a failing 227-token answer at a 256-token cap. Code-only passed in 39 tokens. Both stopped voluntarily. That example distinguishes a prompt effect from a hard cutoff. Four tasks are sufficient to exercise the pipeline and too few to rank models. [Pilot results and chart](results/pilot/README.md) · [0.5B raw generations](results/pilot/qwen05.jsonl)
- **New 7B study.** The comparison needs the trained expert weights, router weights and learned full-precision router biases. The original repository contains code and historical scores. Its Colab export omitted the biases. The runner validates the adapter before starting either 7B arm. [Checkpoint format and setup](README-HF.md)

## Experimental design

| Factor | Conditions |
| --- | --- |
| Model | Same pinned Qwen2.5-Coder-7B-Instruct backbone, with and without the trained Nano-Flint adapter |
| Initial prompt | Original reasoning request vs. code-only request, with identical task text and visible example |
| Single attempt | 256 or 1,024 generated tokens, greedy decoding |
| Repair | Up to 256 tokens initially. After a public-check failure, allocate all remaining tokens from the 1,024-token budget to one correction. A public pass stops generation. Score the last submitted answer. |
| Cohort | Original 150 MBPP problems and 153 deduplicated HumanEval transfer tasks before reference qualification. Each model sees the same eligible tasks. |

A cap is a ceiling. Early EOS saves tokens. The repair decision never sees a hidden test result. The final suite includes the visible example and additional checks. Both prompts use the first Python-compatible fenced block if present, including valid code inside an unclosed fence. An explanation containing several blocks can therefore affect grading. Public benchmark overlap with model pretraining is unknown. Fourteen MBPP prompts inherit a function-name parsing error from the original experiment. [Task sources, exclusions and licenses](data/README.md)

## Reproduce

To regenerate the pilot chart and paired statistics from the 48 checked-in observations, clone this repository and run the following command with Python 3.12. This uses only the standard library.

```console
python report.py results/pilot/qwen05.jsonl results/pilot/qwen15.jsonl --out results/pilot
```

Python 3.12 suffices for historical analysis, dataset preparation and reporting.

```console
python historical.py
python data_eval.py
python -m unittest discover -v
```

For live scoring, pre-pull the Docker image with `docker pull python:3.11-slim`, or install `wasmtime==38.0.0`, run `python setup_wasm.py`, and set `CODING_BUDGET_WASM` to the printed absolute path. Each WASI guest runs with a 128 MiB memory ceiling and an instruction budget. A supervising process terminates a case that exceeds 30 seconds of wall time and starts a new worker for the next case. The guest receives no host-directory or network access. With the verifier configured, run `python replay_pilot.py` to re-grade both saved traces without downloading model weights. The shipped WASI reference audit passed 299 of 303 upstream solutions. The full experiment repeats this audit using the selected verifier and writes both the failed IDs and the eligible cohorts before inference. [Reference audit](results/reference_audit.json)

With the HF dependencies and full adapter installed, run the whole experiment:

```console
python experiment.py --adapter nano_flint_full.pt --out results/full --device cuda
```

Re-running resumes committed task/condition rows from SQLite. Data hashes, adapter hash, model revision, backend choice, and implementation hashes are recorded per arm. A changed run configuration requires a separate database. The full run writes `results.jsonl`, `summary.csv`, `contrasts.csv`, `paired_tasks.csv`, `budget_rescues.csv` and `solve_rate.svg`. The rescue table counts cases where the short answer hit its limit, failed, and the longer answer passed. A length stop alone gives no guarantee that more tokens would help.

To reproduce the paired CPU pilot, use llama.cpp b12847 and the Q4_K_M weights from the Qwen2.5-Coder Instruct GGUF repositories. Place the models in one directory as `qwen-0.5.gguf` and `qwen-1.5.gguf`. The pilot validates both model checksums. Its manifests' dtype argument is a Hugging Face setting; both pilot arms run with quantized GGUF weights. [Pinned model and runtime downloads](https://github.com/arman1o1/retry-policy-lab/blob/main/setup_windows.ps1)

```console
python pilot.py --weights /path/to/models --server /path/to/llama-server --out results/pilot
python report.py results/pilot/qwen05.jsonl results/pilot/qwen15.jsonl --out results/pilot
```

The chart plots solve fraction against mean generated tokens per task; each dataset has its own panel. Missing or unequal task sets are flagged in paired contrasts. Reported latency is the sum of model-request times, with end-to-end grading time recorded separately in the raw trace. Latency depends on local hardware and machine load.

## License

The project code uses the [MIT License](LICENSE). MBPP and HumanEval retain their upstream terms and attribution. [Dataset licenses](data/README.md)
