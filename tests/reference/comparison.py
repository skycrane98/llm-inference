"""Shared by the tests of the PyTorch model: the BF16 limits of step 05, and the fixed texts.

docs/steps/05-reference-deltanet.md explains how the limits were chosen.
"""

from pathlib import Path

import torch
from conftest import SAMPLE_TEXT
from transformers import DynamicCache

from llm_inference.model.tokenizer import ChatTokenizer

# Largest accepted relative error in BF16.
DELTANET_LIMIT = 0.005  # output of a layer, and its memory
CONV_INPUTS_LIMIT = 0.001
LOGITS_LIMIT = 0.03  # all scores of a text together, after all layers


def read_texts(tokenizer: ChatTokenizer) -> dict[str, list[int]]:
    """The fixed texts, as tokens. Changing one changes the documented measurements."""
    texts = {"mixed": SAMPLE_TEXT}
    for path in sorted((Path(__file__).parent / "texts").glob("*.txt")):
        texts[path.stem] = path.read_text(encoding="utf-8")
    question = tokenizer.format_chat([{"role": "user", "content": "Why is the sky blue?"}])
    everything = "\n".join(texts.values())  # over 1,000 tokens
    texts |= {"chat": question, "all": everything}
    return {name: tokenizer.encode(text) for name, text in texts.items()}


def hf_deltanet_state(cache: DynamicCache, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    states = cache.layers[layer]
    # Hugging Face keeps 4 inputs per channel. The oldest is never used again, so we keep 3.
    return states.recurrent_states[0][0], states.conv_states[0][0][:, 1:].T
