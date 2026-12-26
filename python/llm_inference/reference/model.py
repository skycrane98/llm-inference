"""The complete model in plain PyTorch, behind the same interface as every other backend.

Try it on a prompt of your own:

    uv run python -m llm_inference.reference.model Qwen3.8-27B-INT4 "Why is the sky blue?"
"""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from llm_inference.api import EngineStats, SamplingParams, Snapshot, StopReason
from llm_inference.model.config import FULL_ATTENTION, ModelConfig, load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import EMBEDDING, OUTPUT_LAYER, Checkpoint
from llm_inference.quant.checkpoint import open_checkpoint
from llm_inference.quant.int4 import Int4Matrix
from llm_inference.reference.deltanet import DeltaNetState, GatedDeltaNet
from llm_inference.reference.layers import (
    MLP,
    GatedAttention,
    KVCache,
    Linear,
    RMSNorm,
    rope_tables,
)

LayerState = KVCache | DeltaNetState


class DecoderLayer:
    """One layer: collect information from earlier tokens, then process each token by itself.

    Both parts add their result to `x` instead of replacing it.
    """

    def __init__(self, config: ModelConfig, checkpoint: Checkpoint, index: int, device) -> None:
        def weights_of(part: str) -> Callable[[str], torch.Tensor]:
            return lambda name: checkpoint.tensor(f"layers.{index}.{part}.{name}", device)

        eps = config.rms_norm_eps
        self.input_norm = RMSNorm(weights_of("input_layernorm")("weight"), eps)
        self.mixer: GatedAttention | GatedDeltaNet
        if config.layer_types[index] == FULL_ATTENTION:
            self.mixer = GatedAttention(config, weights_of("self_attn"))
        else:
            self.mixer = GatedDeltaNet(config, weights_of("linear_attn"))
        self.mlp_norm = RMSNorm(weights_of("post_attention_layernorm")("weight"), eps)
        self.mlp = MLP(weights_of("mlp"))

    def __call__(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, state: LayerState
    ) -> torch.Tensor:
        normed = self.input_norm(x)
        if isinstance(self.mixer, GatedAttention):
            x = x + self.mixer(normed, cos, sin, state)
        else:
            # No RoPE: this layer knows the order of the tokens because it reads them in order.
            x = x + self.mixer(normed, state)
        return x + self.mlp(self.mlp_norm(x))


class Model:
    """The weights and the calculation. It remembers nothing: the caller keeps the state."""

    def __init__(self, checkpoint: Checkpoint, device: str | torch.device) -> None:
        self.config = checkpoint.config
        self.device = device
        self.embedding = checkpoint.tensor(EMBEDDING, device)  # [vocab_size, hidden_size]
        self.layers = [
            DecoderLayer(self.config, checkpoint, i, device) for i in range(self.config.num_layers)
        ]
        self.norm = RMSNorm(checkpoint.tensor("norm.weight", device), self.config.rms_norm_eps)
        # A tied output layer is the embedding table, so do not load it a second time.
        tied = self.config.tie_embeddings
        self.output = Linear(self.embedding if tied else checkpoint.tensor(OUTPUT_LAYER, device))

    def new_state(self, max_context: int) -> list[LayerState]:
        dtype = self.embedding.dtype
        # INT4 models calculate in FP32. Only the KV cache is FP16, because it grows with every
        # token. That changes the final scores by less than 0.0005.
        kv_dtype = torch.float16 if isinstance(self.embedding, Int4Matrix) else dtype
        return [
            KVCache(self.config, max_context, kv_dtype, self.device)
            if layer_type == FULL_ATTENTION
            else DeltaNetState(self.config, dtype, self.device)
            for layer_type in self.config.layer_types
        ]

    def __call__(
        self, tokens: Sequence[int], position: int, state: list[LayerState]
    ) -> torch.Tensor:
        """Process tokens that start at `position`. Returns [tokens, hidden_size].

        `output` turns a row of the result into scores for the token that follows.
        """
        x = self.embedding[torch.tensor(tokens, device=self.device)]
        positions = torch.arange(position, position + len(tokens), device=self.device)
        cos, sin = rope_tables(self.config, positions, x.dtype)
        for layer, layer_state in zip(self.layers, state, strict=True):
            x = layer(x, cos, sin, layer_state)
        return self.norm(x)


def token_probabilities(logits: torch.Tensor, sampling: SamplingParams) -> torch.Tensor:
    """Turn scores into probabilities. Tokens removed by top_k or top_p get 0."""
    scores = logits.float() / sampling.temperature
    if 0 < sampling.top_k < len(scores):
        smallest_kept = scores.topk(sampling.top_k).values[-1]
        scores = scores.masked_fill(scores < smallest_kept, float("-inf"))
    probabilities = scores.softmax(dim=-1)
    if sampling.top_p < 1:
        # Keep the most likely tokens until together they reach top_p.
        ordered, tokens = probabilities.sort(descending=True, stable=True)
        reached_before = ordered.cumsum(dim=-1) - ordered
        probabilities[tokens[reached_before >= sampling.top_p]] = 0
    return probabilities / probabilities.sum()


def choose_token(logits: torch.Tensor, sampling: SamplingParams, position: int) -> int:
    """Choose the token for `position` from the scores of the whole vocabulary."""
    if sampling.temperature == 0:
        return int(logits.argmax())
    # The random number depends only on seed and position. Generating 4 + 4 tokens therefore gives
    # the same text as generating 8, and so does continuing from a snapshot.
    # The mask is for negative seeds, which NumPy does not accept.
    seed = sampling.seed & 0xFFFF_FFFF_FFFF_FFFF
    random = np.random.default_rng((seed, position)).random()
    # Lay the probabilities side by side on a line from 0 to 1, and see where the number falls.
    ends = token_probabilities(logits, sampling).double().cumsum(dim=-1)
    # The line may end just below 1 because of rounding, so scale to its real length.
    return int(torch.searchsorted(ends, random * ends[-1].item(), right=True))


@dataclass(frozen=True)
class _ReferenceSnapshot:
    position: int
    model_dir: Path
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    logits: torch.Tensor | None


def _copy_layer_state(state: LayerState, config: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(state, DeltaNetState):
        return state.memory.clone(), state.conv_inputs.clone()
    # Adding zero tokens changes nothing and returns what the cache holds.
    nothing = torch.empty(config.num_kv_heads, 0, config.head_dim)
    keys, values = state.append(nothing, nothing)
    return keys.clone(), values.clone()


def _restore_layer_state(state: LayerState, saved: tuple[torch.Tensor, torch.Tensor]) -> None:
    if isinstance(state, DeltaNetState):
        state.memory.copy_(saved[0])
        state.conv_inputs.copy_(saved[1])
    else:
        state.length = 0
        state.append(*saved)


class ReferenceEngine:
    """The PyTorch backend: easy to read and to check, not fast. `Engine` explains the methods."""

    def __init__(self, device: str = "cuda") -> None:
        self._device = device
        self._model: Model | None = None
        self._stats = EngineStats()

    def load(self, model_dir: Path, max_context: int) -> None:
        if max_context < 1:
            raise ValueError("max_context must be at least 1")
        self._model = None  # frees the old model first: two may not fit in memory
        self._state: list[LayerState] = []
        self._logits = None
        config = load_config(model_dir)
        model = Model(open_checkpoint(model_dir, config), self._device)
        self._state = model.new_state(max_context)
        self._stop_tokens = ChatTokenizer(model_dir).stop_tokens
        self._model_dir = model_dir
        self._max_context = max_context
        self._model = model
        self.reset()

    def reset(self) -> None:
        self._loaded_model()
        for state in self._state:
            if isinstance(state, DeltaNetState):
                state.reset()
            else:
                state.length = 0
        self._position = 0
        self._logits: torch.Tensor | None = None  # scores for the next token
        self._stats = EngineStats()

    def prefill(self, tokens: Sequence[int]) -> None:
        model = self._loaded_model()
        if len(tokens) == 0:
            raise ValueError("prefill needs at least one token")
        if self._position + len(tokens) > self._max_context:
            raise ValueError(
                f"{len(tokens)} tokens do not fit: "
                f"{self._position} of {self._max_context} are in use"
            )
        # On the GPU, a wrong number would crash the whole process instead of raising an error.
        if not all(0 <= token < model.config.vocab_size for token in tokens):
            raise ValueError(f"tokens must be from 0 to {model.config.vocab_size - 1}")
        start = perf_counter()
        self._add(tokens)
        self._add_stats(prompt_tokens=len(tokens), prefill_seconds=self._seconds_since(start))

    def decode(
        self,
        max_tokens: int,
        sampling: SamplingParams,
        on_token: Callable[[int], bool],
    ) -> StopReason:
        self._loaded_model()
        logits = self._next_logits()
        start = perf_counter()
        generated = 0
        try:
            while generated < max_tokens:
                token = choose_token(logits, sampling, self._position)
                if token in self._stop_tokens and not sampling.ignore_stop_tokens:
                    return StopReason.STOP_TOKEN
                if self._position == self._max_context:
                    return StopReason.CONTEXT_FULL
                # Before on_token, so that the state is right even if on_token raises an error.
                logits = self._add([token])
                generated += 1
                if not on_token(token):
                    return StopReason.CALLBACK
            return StopReason.MAX_TOKENS
        finally:
            self._add_stats(generated_tokens=generated, decode_seconds=self._seconds_since(start))

    def logits(self) -> np.ndarray:
        self._loaded_model()
        return self._next_logits().float().cpu().numpy()  # NumPy has no BF16

    def snapshot(self) -> Snapshot:
        config = self._loaded_model().config
        layers = tuple(_copy_layer_state(state, config) for state in self._state)
        # The scores are replaced by every step but never changed in place, so no copy is needed.
        return _ReferenceSnapshot(self._position, self._model_dir, layers, self._logits)

    def restore(self, snap: Snapshot) -> None:
        self._loaded_model()
        if not isinstance(snap, _ReferenceSnapshot):
            raise TypeError("this snapshot was made by a different backend")
        if snap.model_dir != self._model_dir:
            raise ValueError("this snapshot was made with a different model")
        if snap.position > self._max_context:
            raise ValueError("this snapshot does not fit in max_context")
        for state, saved in zip(self._state, snap.layers, strict=True):
            _restore_layer_state(state, saved)
        self._position = snap.position
        self._logits = snap.logits

    def stats(self) -> EngineStats:
        return self._stats

    def _loaded_model(self) -> Model:
        if self._model is None:
            raise RuntimeError("call load() first")
        return self._model

    def _next_logits(self) -> torch.Tensor:
        if self._logits is None:
            raise RuntimeError("call prefill() first")
        return self._logits

    def _add(self, tokens: Sequence[int]) -> torch.Tensor:
        """Put tokens into the state and return the scores for the one that follows."""
        model = self._loaded_model()
        hidden = model(tokens, self._position, self._state)
        self._position += len(tokens)
        self._logits = model.output(hidden[-1:])[0]
        return self._logits

    def _seconds_since(self, start: float) -> float:
        # PyTorch returns before the GPU has finished. Without waiting, the time would be too short.
        if self._device.startswith("cuda"):
            torch.cuda.synchronize(self._device)
        return perf_counter() - start

    def _add_stats(
        self,
        prompt_tokens: int = 0,
        generated_tokens: int = 0,
        prefill_seconds: float = 0.0,
        decode_seconds: float = 0.0,
    ) -> None:
        old = self._stats
        self._stats = EngineStats(
            prompt_tokens=old.prompt_tokens + prompt_tokens,
            generated_tokens=old.generated_tokens + generated_tokens,
            prefill_seconds=old.prefill_seconds + prefill_seconds,
            decode_seconds=old.decode_seconds + decode_seconds,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reply with the PyTorch model.")
    parser.add_argument("model", help="folder name inside ENGINE_MODELS_DIR")
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = most likely token")
    parser.add_argument("--top-k", type=int, default=0, help="0 = off")
    parser.add_argument("--top-p", type=float, default=1.0, help="1 = off")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")

    model_dir = Path(os.environ["ENGINE_MODELS_DIR"]) / args.model
    tokenizer = ChatTokenizer(model_dir)
    prompt = tokenizer.encode(tokenizer.format_chat([{"role": "user", "content": args.prompt}]))
    engine = ReferenceEngine(args.device)
    engine.load(model_dir, max_context=len(prompt) + args.max_tokens)
    engine.prefill(prompt)

    # The Windows console may use an encoding without emoji.
    sys.stdout.reconfigure(encoding="utf-8")
    tokens: list[int] = []
    printed = ""

    def show(token: int) -> bool:
        nonlocal printed
        tokens.append(token)
        text = tokenizer.decode(tokens)
        # One character can be split over several tokens. Until it is complete, it decodes to this.
        if not text.endswith("\ufffd"):
            print(text[len(printed) :], end="", flush=True)
            printed = text
        return True

    sampling = SamplingParams(args.temperature, args.top_k, args.top_p, args.seed)
    reason = engine.decode(args.max_tokens, sampling, show)
    stats = engine.stats()
    print(
        f"\n\n[{reason.value}: {stats.prompt_tokens} prompt tokens in "
        f"{stats.prefill_seconds:.1f} s, {stats.generated_tokens} generated in "
        f"{stats.decode_seconds:.1f} s]"
    )


if __name__ == "__main__":
    main()
