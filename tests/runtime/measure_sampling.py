"""Measures the time per token of the 27B with different rules for choosing the token.

uv run python tools/gpu_lock.py acquire --task 13
uv run python tests/runtime/measure_sampling.py --variant gpu-sampling
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

from llm_inference.api import SamplingParams
from llm_inference.bench.machine import gpu_is_locked
from llm_inference.cuda import KERNEL_VARIANTS, NEWEST_VARIANT, CudaEngine
from llm_inference.reference.golden import MODEL

TOKENS = 60
RULES = {
    "the most likely token": {},
    "temperature 0.7": {"temperature": 0.7},
    "temperature 0.7, top_k 20, top_p 0.95": {"temperature": 0.7, "top_k": 20, "top_p": 0.95},
    "temperature 0.7, top_p 0.95": {"temperature": 0.7, "top_p": 0.95},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", default=NEWEST_VARIANT, choices=KERNEL_VARIANTS)
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        sys.exit("Set ENGINE_MODELS_DIR to the folder with the downloaded models.")
    if not gpu_is_locked():
        sys.exit("Take the GPU first: uv run python tools/gpu_lock.py acquire --task 13")
    engine = CudaEngine(args.variant)
    engine.load(Path(os.environ["ENGINE_MODELS_DIR"]) / MODEL, max_context=256)
    engine.prefill([1000] * 128)
    start = engine.snapshot()

    def milliseconds_per_token(rule: dict[str, float]) -> float:
        engine.restore(start)
        begin = time.perf_counter()
        engine.decode(TOKENS, SamplingParams(ignore_stop_tokens=True, **rule), lambda token: True)
        return (time.perf_counter() - begin) / TOKENS * 1000

    milliseconds_per_token({})  # to warm up
    # All rules in turns, so that a changing clock affects all of them in the same way.
    rounds = [[milliseconds_per_token(rule) for rule in RULES.values()] for _ in range(5)]
    print(f"{args.variant}: ms per token, median of {len(rounds)} (lowest to highest)")
    for name, times in zip(RULES, zip(*rounds, strict=True), strict=True):
        middle = statistics.median(times)
        print(f"  {name:40}{middle:7.2f} ({min(times):.2f} to {max(times):.2f})")


if __name__ == "__main__":
    main()
