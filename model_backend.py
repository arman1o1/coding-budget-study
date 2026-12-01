"""Greedy Hugging Face generation and the inference architecture of Nano-Flint 7B.

Install torch and transformers only on the machine running this backend.
"""
from pathlib import Path
import time


BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
BASE_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"


def _adapter_names(layer_index):
    prefix = f"model.layers.{layer_index}.mlp."
    names = ["router.weight", "expert_bias"]
    for i in range(8):
        names.extend([f"routed_experts.{i}.down_a.weight", f"routed_experts.{i}.up_b.weight"])
    return [prefix + name for name in names]


def save_nano_flint_adapter(policy_model, path):
    """Call on the original trained policy to retain the FP32 routing biases."""
    import torch

    state = policy_model.state_dict()
    names = [name for layer in range(2, 28) for name in _adapter_names(layer)]
    torch.save({name: state[name].detach().cpu() for name in names}, path)


def _read_adapter(path):
    import torch

    weights = torch.load(Path(path), weights_only=True, map_location="cpu")
    expected = {name for layer in range(2, 28) for name in _adapter_names(layer)}
    if not isinstance(weights, dict):
        raise ValueError("Expected a Nano-Flint adapter state dictionary.")
    if expected != weights.keys():
        missing = sorted(expected.difference(weights))
        raise ValueError(
            f"Incomplete or incompatible Nano-Flint adapter. Missing {len(missing)} tensors "
            f"(first: {missing[:3]}). Export with save_nano_flint_adapter to include expert_bias."
        )
    if any(not isinstance(t, torch.Tensor) or t.dtype != torch.float32 for t in weights.values()):
        raise ValueError("Expected FP32 Nano-Flint expert, router and bias tensors.")
    return weights


def _attach_adapter(model, weights):
    import torch
    from torch import nn

    class Expert(nn.Module):
        def __init__(self, hidden_size, device):
            super().__init__()
            self.down_a = nn.Linear(hidden_size, 128, bias=False, device=device, dtype=torch.float32)
            self.up_b = nn.Linear(128, hidden_size, bias=False, device=device, dtype=torch.float32)

        def forward(self, x):
            return (self.up_b(nn.functional.silu(self.down_a(x.float()))) * 0.5).to(x.dtype)

    class RoutedMLP(nn.Module):
        def __init__(self, shared, layer_index):
            super().__init__()
            device = shared.gate_proj.weight.device
            hidden = shared.gate_proj.in_features
            self.router = nn.Linear(hidden, 8, bias=False, device=device, dtype=torch.float32)
            self.routed_experts = nn.ModuleList(Expert(hidden, device) for _ in range(8))
            self.register_buffer("expert_bias", torch.zeros(8, device=device, dtype=torch.float32))
            prefix = f"model.layers.{layer_index}.mlp."
            self.load_state_dict({name[len(prefix):]: weights[name] for name in _adapter_names(layer_index)})
            self.shared_expert = shared

        def forward(self, x):
            flat = x.reshape(-1, x.shape[-1])
            probs = self.router(flat.float()).softmax(dim=-1)
            experts = (probs + self.expert_bias).topk(2, dim=-1).indices
            selected = probs.gather(-1, experts)
            mixing = (selected / (selected.sum(dim=-1, keepdim=True) + 1e-8)).to(x.dtype)
            total = torch.zeros_like(flat)
            for idx, expert in enumerate(self.routed_experts):
                rows, positions = torch.where(experts == idx)
                if rows.numel():
                    total.index_add_(0, rows, expert(flat[rows]) * mixing[rows, positions, None])
            return self.shared_expert(x) + total.reshape_as(x)

    if model.config.model_type != "qwen2" or len(model.model.layers) != 28:
        raise ValueError("The Nano-Flint adapter requires the original 28-layer Qwen2 backbone.")
    for index, layer in enumerate(model.model.layers[2:], start=2):
        layer.mlp = RoutedMLP(layer.mlp, index)


class HFBackend:
    def __init__(self, model_id, *, revision=None, adapter=None, device="auto", dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        weights = _read_adapter(adapter) if adapter is not None else None
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, torch_dtype=getattr(torch, dtype),
        ).to(self.device)
        if weights is not None:
            _attach_adapter(self.model, weights)
        self.model.eval()

    def generate(self, messages, max_new_tokens):
        import torch

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        eos = self.tokenizer.eos_token_id
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos,
                eos_token_id=eos,
            )[0, inputs.input_ids.shape[1]:].tolist()
        latency = time.perf_counter() - start
        hit_cap = len(ids) == max_new_tokens and ids[-1] != eos
        return {
            "text": self.tokenizer.decode(ids, skip_special_tokens=True),
            "tokens": len(ids), "cap_hit": hit_cap, "latency_s": latency,
            "stop_reason": "length" if hit_cap else "eos" if ids and ids[-1] == eos else "other",
            "prompt_tokens": inputs.input_ids.shape[1],
        }
