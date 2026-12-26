"""Measures llama.cpp on the same weights, with the same measuring loop as our own engine.

    uv run python benchmarks/llamacpp/run.py --llama-cpp FOLDER --power-mode "Turbo"
    uv run python benchmarks/llamacpp/run.py --tensors

FOLDER contains the ready-made Windows build b13713. Its library runs behind our engine interface,
so the prompt, the clock and the energy measurement are the same for both. All settings of llama.cpp
keep their default values, except the size of the context. Every layer runs on the GPU.

This file must not import PyTorch: a process with PyTorch and llama.cpp crashes, because each brings
its own copy of the OpenMP library.
"""

import argparse
import ctypes as C
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "reference"))

import llama_cpp_scores as library
import numpy as np

from llm_inference.api import SamplingParams, StopReason
from llm_inference.bench import results
from llm_inference.bench.machine import REPO, GpuMonitor, describe_machine, gpu_is_locked
from llm_inference.bench.prompts import build_prompt
from llm_inference.bench.results import BandwidthResult, Origin, Workload
from llm_inference.bench.runner import measure_engine
from llm_inference.model.config import FULL_ATTENTION, load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.quant.gguf import FP32, read_gguf

MODEL = "Qwen3.8-27B-INT4"
GGUF = "Qwen3.8-27B-GGUF/Qwen3.8-27B-all-INT4.gguf"


class LlamaCppEngine:
    """The part of `Engine` (api.py) that the benchmark needs, on top of llama.cpp's library."""

    def __init__(self, folder: Path) -> None:
        os.environ["PATH"] = f"{folder};{os.environ['PATH']}"
        ggml = C.CDLL(str(folder / "ggml.dll"))
        self._llama = C.CDLL(str(folder / "llama.dll"))
        log_type = C.CFUNCTYPE(None, C.c_int32, C.c_char_p, C.c_void_p)
        self._silent = log_type(lambda level, text, data: None)  # must stay alive
        self._function("llama_log_set", None, log_type, C.c_void_p)(self._silent, None)
        library._function(ggml, "ggml_backend_load_all_from_path", None, C.c_char_p)(
            str(folder).encode()
        )
        pointer, integer = C.c_void_p, C.c_int32
        tokens = C.POINTER(integer)
        self._batch = self._function("llama_batch_get_one", library._Batch, tokens, integer)
        self._decode = self._function("llama_decode", integer, pointer, library._Batch)
        self._wait = self._function("llama_synchronize", None, pointer)
        scores = C.POINTER(C.c_float)
        self._scores = self._function("llama_get_logits_ith", scores, pointer, integer)
        self._memory = self._function("llama_get_memory", pointer, pointer)
        self._clear = self._function("llama_memory_clear", None, pointer, C.c_bool)

    def _function(self, name: str, result, *arguments):
        return library._function(self._llama, name, result, *arguments)

    def load(self, gguf: Path, max_context: int) -> None:
        pointer = C.c_void_p
        settings = self._function("llama_model_default_params", library._ModelSettings)()
        settings.gpu_layers = 999  # all of them
        load = self._function(
            "llama_model_load_from_file", pointer, C.c_char_p, library._ModelSettings
        )
        model = load(str(gguf).encode(), settings)
        if not model:
            raise RuntimeError(f"llama.cpp cannot load {gguf}")
        settings = self._function("llama_context_default_params", library._ContextSettings)()
        settings.max_context = max_context
        create = self._function("llama_init_from_model", pointer, pointer, library._ContextSettings)
        self._context = create(model, settings)
        if not self._context:
            raise RuntimeError("llama.cpp cannot create a context")
        vocabulary = self._function("llama_model_get_vocab", pointer, pointer)(model)
        self._vocab_size = self._function("llama_vocab_n_tokens", C.c_int32, pointer)(vocabulary)
        self._most_at_once = self._function("llama_n_batch", C.c_uint32, pointer)(self._context)

    def reset(self) -> None:
        self._clear(self._memory(self._context), True)

    def _add(self, tokens: Sequence[int]) -> None:
        array = (C.c_int32 * len(tokens))(*tokens)
        if self._decode(self._context, self._batch(array, len(tokens))):
            raise RuntimeError("llama.cpp cannot process the tokens")

    def prefill(self, tokens: Sequence[int]) -> None:
        for start in range(0, len(tokens), self._most_at_once):
            self._add(tokens[start : start + self._most_at_once])
        self._wait(self._context)  # llama_decode returns before the GPU is finished

    def decode(
        self, max_tokens: int, sampling: SamplingParams, on_token: Callable[[int], bool]
    ) -> StopReason:
        if sampling.temperature != 0 or not sampling.ignore_stop_tokens:
            raise ValueError("only greedy decoding without stop tokens is supported")
        for _ in range(max_tokens):
            # Not llama.cpp's greedy sampler: it first builds a list of all 248,320 candidates.
            # That made the whole loop about 20% slower than llama.cpp's own benchmark.
            scores = np.ctypeslib.as_array(self._scores(self._context, -1), (self._vocab_size,))
            token = int(scores.argmax())
            self._add([token])
            self._wait(self._context)  # like our engine: the token is in the state first
            if not on_token(token):
                return StopReason.CALLBACK
        return StopReason.MAX_TOKENS


def bytes_per_token(gguf: Path, model_dir: Path, prompt_tokens: int, generated: int) -> float:
    """The same count as for our engine: weights, DeltaNet memory twice, average KV cache."""
    config = load_config(model_dir)
    unused = f"blk.{config.num_layers}."  # a layer for speculative decoding, which is not used
    weights = sum(
        tensor.data.nbytes
        for name, tensor in read_gguf(gguf).items()
        if name != "token_embd.weight" and not name.startswith(unused)
    )
    attention = config.layer_types.count(FULL_ATTENTION)
    memory = config.linear_num_value_heads * config.linear_key_head_dim
    memory *= config.linear_value_head_dim * 4 * (config.num_layers - attention)
    cache = attention * 2 * config.num_kv_heads * config.head_dim * 2
    return weights + 2 * memory + cache * (prompt_tokens + (generated + 1) / 2)


def require_same_weights(gguf: Path, model_dir: Path) -> str:
    """Our model was converted from a GGUF file. Check that it was exactly this one."""
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    with gguf.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    if checksum != index["metadata"]["source_sha256"]:
        sys.exit(f"{model_dir} was not converted from {gguf}")
    return checksum


def print_tensor_types(gguf: Path) -> None:
    count, weights, size = defaultdict(int), defaultdict(int), defaultdict(int)
    for tensor in read_gguf(gguf).values():
        kind = "FP32" if tensor.type == FP32 else "Q4_0"
        count[kind] += 1
        weights[kind] += math.prod(tensor.shape)
        size[kind] += tensor.data.nbytes
    print(f"{'Type':8}{'Tensors':>8}{'Weights':>18}{'GB':>9}{'Bits per weight':>17}")
    rows = [*((k, count[k], weights[k], size[k]) for k in count)]
    rows.append(("all", *(sum(table.values()) for table in (count, weights, size))))
    for kind, tensors, numbers, total in rows:
        print(f"{kind:8}{tensors:8}{numbers:18,}{total / 1e9:9.3f}{total * 8 / numbers:17.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tensors", action="store_true", help="only print the types in the file")
    parser.add_argument("--llama-cpp", type=Path, help=f"folder with build {library.BUILD}")
    parser.add_argument("--power-mode", help="the laptop's current power mode")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--generate", type=int, default=256)
    parser.add_argument("--output", type=Path, default=REPO / "results")
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")
    models = Path(os.environ["ENGINE_MODELS_DIR"])
    gguf, model_dir = models / GGUF, models / MODEL
    if args.tensors:
        print_tensor_types(gguf)
        return
    if args.llama_cpp is None or args.power_mode is None:
        parser.error("--llama-cpp and --power-mode are needed")
    if not gpu_is_locked():
        sys.exit("Take the GPU first: uv run python tools/gpu_lock.py acquire --task 03")

    checksum = require_same_weights(gguf, model_dir)
    print(f"Same weights as our engine: sha256 {checksum}")
    origin, machine = Origin.now("03"), describe_machine(args.power_mode)
    context = args.prompt_tokens + args.generate
    engine = LlamaCppEngine(args.llama_cpp)
    engine.load(gguf, context)
    tests = [r for r in results.load_all(REPO / "results") if isinstance(r, BandwidthResult)]
    workload = Workload(
        backend="llama.cpp",
        kernel_variant=library.BUILD,
        model=MODEL,
        model_revision=None,
        weight_format="int4",
        prompt_set="prose",
        prompt_tokens=args.prompt_tokens,
        generated_tokens=args.generate,
        context_tokens=context,
        temperature=0.0,
    )
    result = measure_engine(
        engine,
        build_prompt("prose", args.prompt_tokens, ChatTokenizer(model_dir).encode),
        workload,
        results.MIN_RUNS,
        GpuMonitor(),
        origin,
        machine,
        bytes_per_token(gguf, model_dir, args.prompt_tokens, args.generate),
        tests[-1].read.gb_per_s.median if tests else None,
    )
    for name in ("prompt_tokens_per_s", "decode_tokens_per_s", "first_token_s", "joules_per_token"):
        summary = getattr(result, name)
        print(f"{name:20} {summary.median:10.3f} ({summary.min:.3f} to {summary.max:.3f})")
    if result.bandwidth_use:
        print(f"of measured bandwidth {result.bandwidth_use.of_measured:.1%}")
    clock, power = result.conditions.gpu_clock_mhz.mean, result.conditions.power_w.mean
    print(f"GPU {clock:.0f} MHz, {power:.0f} W")
    time = datetime.fromisoformat(origin.time).strftime("%Y%m%d-%H%M%S")
    path = args.output / f"03-llama.cpp-{MODEL}-int4-{args.prompt_tokens}-{time}.json"
    results.save(result, path)
    print(f"Result written: {path}")


if __name__ == "__main__":
    main()
