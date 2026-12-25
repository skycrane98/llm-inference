"""Shared by the DeltaNet and full model tests and by measure_errors.py.

The limits are here, next to the texts, so that the script measures exactly what the tests check.
docs/steps/05-reference-deltanet.md explains how the limits were chosen.
"""

from pathlib import Path

import torch
from conftest import SAMPLE_TEXT
from transformers import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

from llm_inference.model.tokenizer import ChatTokenizer

# Largest accepted relative error in BF16.
DELTANET_LIMIT = 0.005  # output of a layer, and its memory
CONV_INPUTS_LIMIT = 0.001
LOGITS_LIMIT = 0.03  # all scores of a text together, after all layers

MODEL = "Qwen3.5-0.8B"


def read_texts(tokenizer: ChatTokenizer) -> dict[str, list[int]]:
    """The fixed texts, as tokens. Changing one changes the documented measurements."""
    texts = {"mixed": SAMPLE_TEXT}
    for path in sorted((Path(__file__).parent / "texts").glob("*.txt")):
        texts[path.stem] = path.read_text(encoding="utf-8")
    question = tokenizer.format_chat([{"role": "user", "content": "Why is the sky blue?"}])
    everything = "\n".join(texts.values())  # over 1,000 tokens
    texts |= {"chat": question, "all": everything}
    return {name: tokenizer.encode(text) for name, text in texts.items()}


def load_hugging_face(folder: Path, device: str, dtype=torch.bfloat16) -> hf.Qwen3_5ForCausalLM:
    model = hf.Qwen3_5ForCausalLM.from_pretrained(folder, dtype=dtype, attn_implementation="eager")
    return model.requires_grad_(False).to(device)


class Recording:
    """One run of Hugging Face's model: what goes in and out of each part, and the final state."""

    def __init__(self, model: hf.Qwen3_5ForCausalLM, tokens: list[int]) -> None:
        self.parts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        hooks = [
            module.register_forward_hook(self._hook(name), with_kwargs=True)
            for name, module in model.model.named_modules()
            if name.endswith(("layernorm", ".mlp", "_attn"))
        ]
        self._cache = DynamicCache(config=model.config)
        batch = torch.tensor([tokens], device=model.device)
        self.logits = model(batch, cache=self._cache, use_cache=True).logits[0]
        for hook in hooks:
            hook.remove()

    def _hook(self, name: str):
        def hook(module, args, kwargs, output):
            x = args[0] if args else kwargs["hidden_states"]
            y = output[0] if isinstance(output, tuple) else output
            self.parts[name] = (x[0], y[0])  # [0] removes the batch dimension

        return hook

    def deltanet_state(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return memory and convolution inputs in the shapes that we use."""
        return hf_deltanet_state(self._cache, layer)


def hf_deltanet_state(cache: DynamicCache, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    states = cache.layers[layer]
    # Hugging Face keeps 4 inputs per channel. The oldest is never used again, so we keep 3.
    return states.recurrent_states[0][0], states.conv_states[0][0][:, 1:].T
