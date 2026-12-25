"""Hugging Face's model with the INT4 weights of a GGUF file, as the reference for our INT4 model.

Everything here is Hugging Face's own code: reading the file, unpacking the weights, undoing the
changes of llama.cpp's converter, and the calculation. Nothing comes from llm_inference.

It calculates in FP32. The 27B would need over 100 GB that way, so the weights of a layer are
unpacked just before the layer runs, and dropped after it.
"""

from pathlib import Path

import torch
from torch import nn
from transformers import DynamicCache
from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
from transformers.integrations.gguf.dequant import dequantize
from transformers.integrations.gguf.gguf_conversion_mapping import GGUF_ARCHS
from transformers.integrations.gguf.reader import GgufHeader, load_gguf_state_dict
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

_ROWS_AT_ONCE = 8192  # unpacking needs several times the memory of its result


class GgufWeights:
    """The weights of a GGUF file, with Hugging Face's names, shapes and order."""

    def __init__(self, path: Path, config: Qwen3_5TextConfig) -> None:
        header = GgufHeader.from_file(str(path))
        self._data = load_gguf_state_dict(header)
        self._shapes = {tensor.name: tuple(tensor.shape) for tensor in header.tensors}
        mapping = GGUF_ARCHS["qwen35"](config)
        renamings = [step for step in mapping if isinstance(step, WeightRenaming)]
        converters = [step for step in mapping if isinstance(step, WeightConverter)]
        by_pattern = {p: step for step in converters for p in step.source_patterns}
        self._sources = {}
        for source in self._data:
            name, pattern = rename_source_key(source, renamings, converters)
            if not name.startswith("mtp."):
                operations = by_pattern[pattern].operations if pattern else []
                self._sources[name] = source, operations
        if config.tie_word_embeddings:
            self._sources["lm_head.weight"] = self._sources["model.embed_tokens.weight"]

    def names(self) -> list[str]:
        return list(self._sources)

    def tensor(self, name: str, device: str = "cpu") -> torch.Tensor:
        source, operations = self._sources[name]
        lazy = self._data[source]
        data = lazy[...]
        if data.dtype == torch.uint8:
            data = data.view(-1, data.shape[-1])
            parts = [dequantize(p.to(device), lazy.ggml_type) for p in data.split(_ROWS_AT_ONCE)]
            result = torch.cat(parts)
        else:
            result = data.to(device, torch.float32)
        # llama-quantize fills every shape up to 4 dimensions with ones.
        shape = self._shapes[source]
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
        result = result.reshape(shape)
        for operation in operations:
            result = operation.convert({"x": result}, ["x"], ["x"])["x"]
        return result


def text_config(settings: dict) -> Qwen3_5TextConfig:
    """`settings` is the content of config.json."""
    config = Qwen3_5TextConfig(
        **settings["text_config"] | {"tie_word_embeddings": settings["tie_word_embeddings"]}
    )
    config._attn_implementation = "eager"
    return config


class HuggingFaceInt4:
    """Runs the model, and shows every layer to `on_layer` while its weights are there."""

    def __init__(self, gguf: Path, config: Qwen3_5TextConfig, device: str) -> None:
        self.weights = GgufWeights(gguf, config)
        self.device = device
        with torch.device("meta"):  # no memory yet
            self.model = hf.Qwen3_5ForCausalLM(config).float().requires_grad_(False)
        self.model.model.rotary_emb = hf.Qwen3_5TextRotaryEmbedding(config).to(device)
        parts = {f"model.layers.{i}": layer for i, layer in enumerate(self.model.model.layers)}
        for name in ("model.embed_tokens", "model.norm", "lm_head"):
            parts[name] = self.model.get_submodule(name)
        for name, part in parts.items():
            part.register_forward_pre_hook(lambda module, args, name=name: self._load(name, module))
            part.register_forward_hook(lambda module, args, output: self._drop(module))

    def _load(self, part_name: str, part: nn.Module) -> None:
        for name, parameter in list(part.named_parameters()):
            tensor = self.weights.tensor(f"{part_name}.{name}", self.device)
            if tensor.shape != parameter.shape:
                raise ValueError(f"{part_name}.{name}: {tensor.shape} is not {parameter.shape}")
            self._set(part, name, tensor)

    def _drop(self, part: nn.Module) -> None:
        for name, parameter in list(part.named_parameters()):
            self._set(part, name, parameter.data.to("meta"))

    @staticmethod
    def _set(part: nn.Module, name: str, tensor: torch.Tensor) -> None:
        parent, _, leaf = name.rpartition(".")
        module = part.get_submodule(parent)
        module._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)

    @torch.no_grad()
    def run(self, tokens: list[int], on_layer=None) -> torch.Tensor:
        """Return the scores after every token.

        on_layer(index, parts, cache) is called after each layer. `parts` has the input and output
        of its norms ("input_layernorm", "post_attention_layernorm"), "mlp" and "self_attn" or
        "linear_attn".
        """
        parts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        cache = DynamicCache(config=self.model.config)

        def record(name: str):
            def hook(module, args, kwargs, output):
                x = args[0] if args else kwargs["hidden_states"]
                y = output[0] if isinstance(output, tuple) else output
                parts[name] = (x[0], y[0])  # [0] removes the batch dimension

            return hook

        hooks = []
        if on_layer:
            for index, layer in enumerate(self.model.model.layers):
                for name, module in layer.named_children():
                    hooks.append(module.register_forward_hook(record(name), with_kwargs=True))

                def report(module, args, output, index=index):
                    on_layer(index, dict(parts), cache)
                    parts.clear()

                hooks.append(layer.register_forward_hook(report))
        batch = torch.tensor([tokens], device=self.device)
        logits = self.model(batch, cache=cache, use_cache=True).logits[0]
        for hook in hooks:
            hook.remove()
        return logits
