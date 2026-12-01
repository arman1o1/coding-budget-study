# Four-task CPU pilot

Both quantized Qwen2.5-Coder-Instruct models completed all six conditions on the same four tasks. The run contains 48 scored conditions, 55 generation requests and 40 within-dataset paired contrasts. The tasks were selected by the hash of their IDs before generation. All four reference implementations passed both verifier stages.

| Model | Prompt | Solved at 256 tokens | Mean generated tokens | Solved at 1,024 tokens | Mean generated tokens | Solved with repair, total cap 1,024 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B Q4_K_M | Original | 1/4 | 208.75 | 1/4 | 269.25 | 1/4 |
| 0.5B Q4_K_M | Code-only | 2/4 | 98.50 | 2/4 | 98.50 | 2/4 |
| 1.5B Q4_K_M | Original | 1/4 | 228.75 | 1/4 | 313.25 | 1/4 |
| 1.5B Q4_K_M | Code-only | 2/4 | 54.25 | 2/4 | 54.25 | 2/4 |

Increasing the single-attempt cap rescued zero tasks for either model. With the original prompt, the 0.5B model failed MBPP/168 after 227 tokens and the 1.5B model failed MBPP/257 at the cap. Switching to code-only solved those tasks in 39 and 19 tokens respectively. Both models missed both HumanEval tasks in every condition. The transfer split supplies only two pilot tasks, so it supports trace inspection rather than a population accuracy estimate.

![Solve rate against mean generated tokens](solve_rate.svg)

[Dataset-specific estimates](summary.csv) · [Cap-hit and rescue counts](budget_rescues.csv) · [Paired outcomes](paired_tasks.csv) · [Paired confidence intervals](contrasts.csv) · [0.5B traces](qwen05.jsonl) · [1.5B traces](qwen15.jsonl)
