# Running the 7B comparison

Use the same Qwen2.5-Coder-7B-Instruct revision, hardware, software environment, datasets and verifier for both models. The default precision is BF16 for the backbone and FP32 for Nano-Flint's routed experts and router. Use a BF16-capable GPU with room for the model, adapters and KV cache. The pinned base revision below identifies the weights for this comparison. The historical training script loaded the base by name without recording its revision.

## Recovering the trained model

The Nano-Flint repository publishes the historical per-task outcomes. Its end-of-training save filters for parameter names containing `routed_experts` or `router`, which omits the learned routing bias at every adapted layer. These biases affect top-two selection during inference. The JSON telemetry rounds their values to four decimal places. The published artifacts therefore cannot reconstruct the original tuned policy exactly. [Nano-Flint training and export](https://github.com/arman1o1/nano-flint-moe-grpo/blob/main/colab_train_7b.py)

If you have the original trained `policy_model` in memory, put `model_backend.py` on the notebook import path and export it:

```python
from model_backend import save_nano_flint_adapter

save_nano_flint_adapter(policy_model, "nano_flint_full.pt")
```

The file contains a flat state dictionary of 468 FP32 tensors. For each layer 2–27, the prefix is `model.layers.<layer>.mlp.`. The keys under that prefix are `router.weight`, `expert_bias`, and eight pairs of `routed_experts.<expert>.down_a.weight` and `routed_experts.<expert>.up_b.weight`. A rerun of training followed by this export produces a new experimental checkpoint; record its training provenance separately.

## Generate and score

Use Python 3.12 with PyTorch and Transformers. The CPU integration test uses PyTorch 2.15.0 and Transformers 4.57.6. For the full run install the CUDA build of PyTorch appropriate for your machine, then install `transformers==4.57.6`. Start a supported verifier as described in the main README. With Docker, pull `python:3.11-slim` before starting. Commands below run from the project directory.

```console
python -m unittest -v test_model_backend
python experiment.py --adapter nano_flint_full.pt --out results/full --device cuda
```

The command regenerates the pinned tasks, executes every reference solution with the selected verifier, records exclusions, evaluates both arms, and writes the paired report. Repeat the command to resume committed observations. To inspect a single model independently, use `study.py --help` with the eligible task files generated in the output directory. The original Colab training script saved its partial adapter under `/content/nano_flint_release/nano_flint_moe_experts.pt`.

Token counts include an emitted EOS token. A length stop records a cap hit. Per-attempt latency covers generation after prompt tokenization and excludes verifier time; the trace also records end-to-end elapsed time for each policy. Use the same backend for latency comparisons.
