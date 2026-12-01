"""Offline integration check using a tiny Qwen2 fixture; no Hub downloads."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

from model_backend import HFBackend, _adapter_names, _attach_adapter, _read_adapter, save_nano_flint_adapter


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers")), "requires HF backend")
class ModelBackendTests(unittest.TestCase):
    def test_tiny_qwen_adapter_and_capped_generation(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(5)
        config = Qwen2Config(vocab_size=5, hidden_size=8, intermediate_size=16,
                             num_hidden_layers=28, num_attention_heads=2, num_key_value_heads=1)
        model = Qwen2ForCausalLM(config)
        # A zero head gives deterministic output id 0, distinct from eos id 1.
        with torch.no_grad():
            model.lm_head.weight.zero_()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"word": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]")),
            eos_token="[EOS]", unk_token="[UNK]", chat_template="{{messages[0]['content']}}",
            model_input_names=["input_ids", "attention_mask"],
        )
        weights = {}
        for layer in range(2, 28):
            names = _adapter_names(layer)
            for name, shape in zip(names, [(8, 8), (8,)] + [(128, 8), (8, 128)] * 8):
                weights[name] = torch.randn(shape)
        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp)
            tokenizer.save_pretrained(temp)
            _attach_adapter(model, weights)
            target = model.model.layers[2].mlp
            # Force selection of experts 3 and 5, with equal probability.
            with torch.no_grad():
                target.router.weight.zero_()
                target.expert_bias.fill_(-8)
                target.expert_bias[[3, 5]] = 8
                x = torch.randn(1, 3, 8)
                wanted = target.shared_expert(x) + (target.routed_experts[3](x) + target.routed_experts[5](x)) * 0.5
                torch.testing.assert_close(target(x), wanted)
            pt = Path(temp) / "adapter.pt"
            save_nano_flint_adapter(model, pt)
            backend = HFBackend(temp, device="cpu", dtype="float32", adapter=pt)
            torch.testing.assert_close(backend.model.model.layers[2].mlp(x), wanted)
            out = backend.generate([{"role": "user", "content": "word"}], 2)
            self.assertEqual((out["tokens"], out["cap_hit"], out["stop_reason"]), (2, True, "length"))
            backend.tokenizer.eos_token_id = 0
            eos = backend.generate([{"role": "user", "content": "word"}], 1)
            self.assertEqual((eos["tokens"], eos["cap_hit"], eos["stop_reason"]), (1, False, "eos"))
            weights.pop("model.layers.2.mlp.expert_bias")
            torch.save(weights, pt)
            with self.assertRaisesRegex(ValueError, "expert_bias"):
                _read_adapter(pt)
