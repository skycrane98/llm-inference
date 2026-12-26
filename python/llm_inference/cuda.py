"""The CUDA backend: our own kernels, behind the same interface as every other backend.

Ask the model something:

    uv run python -m llm_inference.cuda Qwen3.8-27B-INT4 "Why is the sky blue?"

The token loop is C++ code (cpp/runtime/engine.cpp). This file loads the model and keeps the
statistics. It needs the compiled CUDA code.
"""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from llm_inference import _native
from llm_inference.api import EngineStats, SamplingParams, Snapshot, StopReason
from llm_inference.model.config import ModelConfig, load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.runtime import load_int4


@dataclass(frozen=True)
class Variant:
    """One version of the engine."""

    kernels: dict[str, str]  # kernel name -> variant, for all kernels that are not "simple"
    merge_matrices: bool = False  # one kernel for all matrices with the same input
    fuse_deltanet: bool = False  # two kernels for everything between DeltaNet's matrices
    fuse_attention: bool = False  # three kernels for everything between attention's matrices
    use_graph: bool = False  # start the kernels of all layers with a single call
    sample_on_gpu: bool = False  # choose the next token on the GPU
    batch_prompts: bool = False  # process many prompt tokens at once
    round_prompt_inputs: bool = False  # and round the inputs of their matrices to INT8
    chunk_deltanet: bool = False  # update DeltaNet's table for 64 prompt tokens at once


_FAST_KERNELS = {"int4_matvec": "wide", "rms_norm": "parallel"}

# Every optimization adds an entry, so that each step can be measured again.
KERNEL_VARIANTS = {
    "simple": Variant({}),
    "int4-split": Variant({"int4_matvec": "split"}),
    "int4-wide": Variant({"int4_matvec": "wide"}),
    "rms-norm": Variant(_FAST_KERNELS),
    "merged-matrices": Variant(_FAST_KERNELS, merge_matrices=True),
    "fused-deltanet": Variant(_FAST_KERNELS, merge_matrices=True, fuse_deltanet=True),
    "fused-attention": Variant(
        _FAST_KERNELS, merge_matrices=True, fuse_deltanet=True, fuse_attention=True
    ),
    "graph": Variant(
        _FAST_KERNELS,
        merge_matrices=True,
        fuse_deltanet=True,
        fuse_attention=True,
        use_graph=True,
    ),
    "gpu-sampling": Variant(
        _FAST_KERNELS,
        merge_matrices=True,
        fuse_deltanet=True,
        fuse_attention=True,
        use_graph=True,
        sample_on_gpu=True,
    ),
}
KERNEL_VARIANTS["batched-prompt-fp32"] = replace(
    KERNEL_VARIANTS["gpu-sampling"], batch_prompts=True
)
KERNEL_VARIANTS["batched-prompt"] = replace(
    KERNEL_VARIANTS["batched-prompt-fp32"], round_prompt_inputs=True
)
KERNEL_VARIANTS["tiled-attention"] = replace(
    KERNEL_VARIANTS["batched-prompt"],
    kernels=KERNEL_VARIANTS["batched-prompt"].kernels | {"attention_batch": "tiles"},
)
KERNEL_VARIANTS["chunked-deltanet"] = replace(
    KERNEL_VARIANTS["tiled-attention"], chunk_deltanet=True
)
NEWEST_VARIANT = "chunked-deltanet"


def rope_frequencies(config: ModelConfig) -> list[float]:
    """How fast each pair of numbers rotates. In FP32, as in Hugging Face's code."""
    steps = torch.arange(0, config.rope_dim, 2, dtype=torch.float32)
    return (1.0 / (config.rope_theta ** (steps / config.rope_dim))).tolist()


@dataclass(frozen=True)
class _CudaSnapshot:
    position: int
    model_dir: Path
    state: _native.EngineSnapshot


class CudaEngine:
    """`Engine` in api.py explains the methods."""

    def __init__(self, kernel_variant: str = NEWEST_VARIANT) -> None:
        if kernel_variant not in KERNEL_VARIANTS:
            raise ValueError(f"no variant {kernel_variant}: use {', '.join(KERNEL_VARIANTS)}")
        self.kernel_variant = kernel_variant
        self._engine: _native.Engine | None = None
        self._stats = EngineStats()

    def load(self, model_dir: Path, max_context: int) -> None:
        if max_context < 1:
            raise ValueError("max_context must be at least 1")
        self._engine = None  # frees the old model first: two do not fit in memory
        config = load_config(model_dir)
        self._stop_tokens = ChatTokenizer(model_dir).stop_tokens
        self._model_dir = model_dir
        self._max_context = max_context
        self._memory = None
        self._memory = load_int4(model_dir, max_context)
        variant = KERNEL_VARIANTS[self.kernel_variant]
        self._engine = _native.Engine(
            self._memory,
            config.rms_norm_eps,
            rope_frequencies(config),
            variant.kernels,
            variant.merge_matrices,
            variant.fuse_deltanet,
            variant.fuse_attention,
            variant.use_graph,
            variant.sample_on_gpu,
            variant.batch_prompts,
            variant.round_prompt_inputs,
            variant.chunk_deltanet,
        )
        self._stats = EngineStats()

    def reset(self) -> None:
        self._loaded().reset()
        self._stats = EngineStats()

    def prefill(self, tokens: Sequence[int]) -> None:
        engine = self._loaded()
        start, before = perf_counter(), engine.position
        try:
            engine.prefill(list(tokens))
        finally:
            # Also when a long prompt is interrupted, so the statistics always match the state.
            self._stats = replace(
                self._stats,
                prompt_tokens=self._stats.prompt_tokens + engine.position - before,
                prefill_seconds=self._stats.prefill_seconds + perf_counter() - start,
            )

    def decode(
        self,
        max_tokens: int,
        sampling: SamplingParams,
        on_token: Callable[[int], bool],
    ) -> StopReason:
        engine = self._loaded()
        native_sampling = _native.SamplingParams(
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.seed & 0xFFFF_FFFF_FFFF_FFFF,  # C++ has no negative seeds
            sampling.ignore_stop_tokens,
        )
        start, before = perf_counter(), engine.position
        try:
            reason = engine.decode(
                max(max_tokens, 0), native_sampling, sorted(self._stop_tokens), on_token
            )
            return StopReason[reason.name]
        finally:
            self._stats = replace(
                self._stats,
                generated_tokens=self._stats.generated_tokens + engine.position - before,
                decode_seconds=self._stats.decode_seconds + perf_counter() - start,
            )

    def logits(self) -> np.ndarray:
        return self._loaded().scores()

    def snapshot(self) -> Snapshot:
        state = self._loaded().snapshot()
        return _CudaSnapshot(state.position, self._model_dir, state)

    def restore(self, snap: Snapshot) -> None:
        engine = self._loaded()
        if not isinstance(snap, _CudaSnapshot):
            raise TypeError("this snapshot was made by a different backend")
        if snap.model_dir != self._model_dir:
            raise ValueError("this snapshot was made with a different model")
        engine.restore(snap.state)

    def stats(self) -> EngineStats:
        return self._stats

    def bytes_per_token(self, prompt_tokens: int, generated_tokens: int) -> float:
        """What the GPU must at least move for one generated token, on average over a reply.

        Every weight is read once, DeltaNet's memory is read and written, and attention reads the
        keys and values of all tokens so far, including the new one.
        """
        self._loaded()
        plan = self._memory.plan
        tokens_in_cache = prompt_tokens + (generated_tokens + 1) / 2
        cache_per_token = plan.kv_cache / self._max_context
        return plan.gpu_weights + 2 * plan.recurrent_state + cache_per_token * tokens_in_cache

    # For tests: what the engine calculated on the way to the scores.

    def layer_outputs(self) -> np.ndarray:
        """The output of every layer for the last token, [layers, hidden_size]."""
        return self._loaded().layer_outputs()

    def layer_state(self, layer: int) -> list[np.ndarray]:
        """Keys and values for the whole context, or DeltaNet memory and convolution inputs."""
        self._loaded()
        return self._memory.read_state(layer)

    def _loaded(self) -> _native.Engine:
        if self._engine is None:
            raise RuntimeError("call load() first")
        return self._engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reply with the CUDA engine.")
    parser.add_argument("model", help="folder name inside ENGINE_MODELS_DIR")
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = most likely token")
    parser.add_argument("--top-k", type=int, default=0, help="0 = off")
    parser.add_argument("--top-p", type=float, default=1.0, help="1 = off")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")

    model_dir = Path(os.environ["ENGINE_MODELS_DIR"]) / args.model
    tokenizer = ChatTokenizer(model_dir)
    prompt = tokenizer.encode(tokenizer.format_chat([{"role": "user", "content": args.prompt}]))
    engine = CudaEngine()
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
    speed = stats.generated_tokens / stats.decode_seconds
    print(
        f"\n\n[{reason.value}: {stats.prompt_tokens} prompt tokens in "
        f"{stats.prefill_seconds:.1f} s, {stats.generated_tokens} generated in "
        f"{stats.decode_seconds:.1f} s, {speed:.2f} per second]"
    )


if __name__ == "__main__":
    main()
