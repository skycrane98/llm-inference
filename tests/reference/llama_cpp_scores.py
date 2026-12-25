"""Gets the exact scores of llama.cpp, from its ready-made Windows build b13713.

The programs of llama.cpp print rounded scores, so this calls its library. The settings below only
fit that build: other versions arrange them differently.

`run_llama_cpp` starts this file as a program of its own. llama.cpp and PyTorch each bring a copy of
the OpenMP library, and a process with both of them crashes.
"""

import ctypes as C
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BUILD = "b13713"


class _ModelSettings(C.Structure):
    _fields_ = [
        ("devices", C.c_void_p),
        ("buffer_types", C.c_void_p),
        ("gpu_layers", C.c_int32),
        ("others", C.c_uint8 * 60),
    ]


class _ContextSettings(C.Structure):
    _fields_ = [
        ("max_context", C.c_uint32),
        ("batch", C.c_uint32),
        ("physical_batch", C.c_uint32),
        ("others", C.c_uint8 * 172),
    ]


class _Batch(C.Structure):
    _fields_ = [
        ("count", C.c_int32),
        ("tokens", C.POINTER(C.c_int32)),
        ("embeddings", C.c_void_p),
        ("positions", C.POINTER(C.c_int32)),
        ("sequence_counts", C.POINTER(C.c_int32)),
        ("sequences", C.POINTER(C.POINTER(C.c_int32))),
        ("wants_scores", C.POINTER(C.c_int8)),
    ]


def _function(library, name: str, result, *arguments):
    function = getattr(library, name)
    function.restype, function.argtypes = result, arguments
    return function


def run_llama_cpp(library_dir: Path, gguf: Path, tokens: list[int]) -> np.ndarray:
    """Return the scores after every token, FP32 [tokens, vocab_size], calculated on the GPU."""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "scores.npy"
        command = [sys.executable, __file__, str(library_dir), str(gguf), str(target)]
        subprocess.run(command, input=json.dumps(tokens), text=True, check=True)
        return np.load(target)


def _scores(library_dir: Path, gguf: Path, tokens: list[int]) -> np.ndarray:
    os.environ["PATH"] = f"{library_dir};{os.environ['PATH']}"
    ggml = C.CDLL(str(library_dir / "ggml.dll"))
    llama = C.CDLL(str(library_dir / "llama.dll"))
    pointer = C.c_void_p
    log_type = C.CFUNCTYPE(None, C.c_int32, C.c_char_p, pointer)
    silent = log_type(lambda level, text, data: None)
    _function(llama, "llama_log_set", None, log_type, pointer)(silent, None)
    load_backends = _function(ggml, "ggml_backend_load_all_from_path", None, C.c_char_p)
    load_backends(str(library_dir).encode())

    settings = _function(llama, "llama_model_default_params", _ModelSettings)()
    settings.gpu_layers = 999  # all of them
    load = _function(llama, "llama_model_load_from_file", pointer, C.c_char_p, _ModelSettings)
    model = load(str(gguf).encode(), settings)
    if not model:
        raise RuntimeError(f"llama.cpp cannot load {gguf}")
    vocab = _function(llama, "llama_model_get_vocab", pointer, pointer)(model)
    vocab_size = _function(llama, "llama_vocab_n_tokens", C.c_int32, pointer)(vocab)

    count = len(tokens)
    context_settings = _function(llama, "llama_context_default_params", _ContextSettings)()
    context_settings.max_context = context_settings.batch = context_settings.physical_batch = count
    create = _function(llama, "llama_init_from_model", pointer, pointer, _ContextSettings)
    context = create(model, context_settings)
    if not context:
        raise RuntimeError("llama.cpp cannot create a context")
    sequence = (C.c_int32 * 1)(0)
    batch = _Batch(
        count,
        (C.c_int32 * count)(*tokens),
        None,
        (C.c_int32 * count)(*range(count)),
        (C.c_int32 * count)(*[1] * count),
        (C.POINTER(C.c_int32) * count)(*[C.cast(sequence, C.POINTER(C.c_int32))] * count),
        (C.c_int8 * count)(*[1] * count),
    )
    if _function(llama, "llama_decode", C.c_int32, pointer, _Batch)(context, batch):
        raise RuntimeError("llama.cpp cannot process the tokens")
    scores = _function(llama, "llama_get_logits", C.POINTER(C.c_float), pointer)(context)
    result = np.ctypeslib.as_array(scores, (count, vocab_size)).copy()
    _function(llama, "llama_free", None, pointer)(context)
    _function(llama, "llama_model_free", None, pointer)(model)
    return result


if __name__ == "__main__":
    np.save(sys.argv[3], _scores(Path(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin)))
