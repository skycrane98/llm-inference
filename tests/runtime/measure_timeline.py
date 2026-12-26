"""Shows where the time of a token goes, with NVIDIA's profiler Nsight Systems.

    uv run python tests/runtime/measure_timeline.py

The profiler writes down when every kernel starts and ends. This script adds the times up over the
generated tokens, per kernel and for the gaps between them. With --prompt, it adds up the times of
the prompt instead. It needs no administrator rights.
"""

import argparse
import math
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from llm_inference.bench.machine import gpu_is_locked
from llm_inference.cuda import KERNEL_VARIANTS, NEWEST_VARIANT, CudaEngine
from llm_inference.model.config import FULL_ATTENTION, load_config
from llm_inference.model.weights import OUTPUT_LAYER, expected_shapes
from llm_inference.reference.golden import MODEL

PROMPT_TOKENS = 128
GENERATED_TOKENS = 32
DELTANET_MATRICES = ["in_proj_qkv", "in_proj_b", "in_proj_a", "in_proj_z", "out_proj"]
MLP_MATRICES = ["gate", "up", "down"]
# With merged matrices, these belong to the matrix before them.
FOLLOWERS = tuple(f"{n}.weight" for n in ("k_proj", "v_proj", "_z", "_a", "_b", "up_proj"))
# These run after the output layer and still belong to the token.
SAMPLING = ("find_best_kernel", "take_best_kernel")
BYTES_PER_WEIGHT = 0.5 + 2 / 32  # a 4-bit code, and one FP16 scale for 32 weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generate", action="store_true", help="only generate: used by the script")
    parser.add_argument("--variant", default=NEWEST_VARIANT, help="kernels of the engine")
    parser.add_argument("--prompt", type=int, help="show a prompt with this many tokens instead")
    parser.add_argument("--keep", type=Path, help="folder for the profile, to open it in Nsight")
    args = parser.parse_args()
    if args.generate:
        generate(args.variant, args.prompt or PROMPT_TOKENS)
        return
    if "ENGINE_MODELS_DIR" not in os.environ:
        sys.exit("Set ENGINE_MODELS_DIR to the folder with the downloaded models.")
    if not gpu_is_locked():
        sys.exit("Take the GPU first: uv run python tools/gpu_lock.py acquire --task 12")
    with tempfile.TemporaryDirectory() as temporary:
        folder = args.keep or Path(temporary)
        folder.mkdir(parents=True, exist_ok=True)
        database = profile(folder / "engine", args.variant, args.prompt or PROMPT_TOKENS)
        if args.prompt:
            report_prompt(database, args.prompt)
        else:
            report(database, args.variant)


def generate(variant: str, prompt_tokens: int) -> None:
    from llm_inference.api import SamplingParams
    from llm_inference.bench.prompts import build_prompt
    from llm_inference.model.tokenizer import ChatTokenizer

    folder = Path(os.environ["ENGINE_MODELS_DIR"]) / MODEL
    engine = CudaEngine(variant)
    engine.load(folder, max_context=prompt_tokens + GENERATED_TOKENS)
    engine.prefill(build_prompt("prose", prompt_tokens, ChatTokenizer(folder).encode))
    sampling = SamplingParams(ignore_stop_tokens=True)
    engine.decode(GENERATED_TOKENS, sampling, lambda token: True)


def find_nsys() -> str:
    folder = Path(os.environ.get("PROGRAMFILES", "")) / "NVIDIA Corporation"
    found = sorted(folder.glob("Nsight Systems */target-windows-x64/nsys.exe"))
    program = shutil.which("nsys") or (str(found[-1]) if found else None)
    return program or sys.exit("Nsight Systems was not found. It comes with the CUDA Toolkit.")


def profile(target: Path, variant: str, prompt_tokens: int) -> Path:
    nsys, database = find_nsys(), target.with_suffix(".sqlite")
    recording = target.with_suffix(".nsys-rep")
    run = [nsys, "profile", "--trace=cuda", "--cuda-graph-trace=node"]
    run += ["--sample=none", "--cpuctxsw=none"]
    run += ["--force-overwrite=true", f"--output={target}", sys.executable, __file__, "--generate"]
    run += ["--variant", variant, "--prompt", str(prompt_tokens)]
    export = [nsys, "export", "--type=sqlite", "--force-overwrite=true"]
    for command in (run, [*export, f"--output={database}", str(recording)]):
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if result.returncode != 0:
            sys.exit(f"{result.stdout}\n{result.stderr}\nNsight Systems failed, see above.")
    return database


def matrices_of_one_token(variant: str) -> list[tuple[int, int]]:
    """Rows and columns of every matrix, in the order in which engine.cpp multiplies them."""
    merge = KERNEL_VARIANTS[variant].merge_matrices
    config = load_config(Path(os.environ["ENGINE_MODELS_DIR"]) / MODEL)
    shapes = expected_shapes(config)
    mixers = {
        True: [f"self_attn.{name}_proj" for name in "qkvo"],
        False: [f"linear_attn.{name}" for name in DELTANET_MATRICES],
    }
    names = []
    for layer, kind in enumerate(config.layer_types):
        for name in mixers[kind == FULL_ATTENTION] + [f"mlp.{m}_proj" for m in MLP_MATRICES]:
            names.append(f"layers.{layer}.{name}.weight")
    matrices = []
    for name in names:
        # In every layer, all matrices except o_proj, out_proj and down_proj can be merged with
        # their neighbours: they have the same input.
        if merge and matrices and name.endswith(FOLLOWERS):
            matrices[-1] = (matrices[-1][0] + shapes[name][0], matrices[-1][1])
        else:
            matrices.append(shapes[name])
    return [*matrices, shapes[OUTPUT_LAYER]]


def gb_per_s(shape: tuple[int, int], nanoseconds: float) -> str:
    return f"{math.prod(shape) * BYTES_PER_WEIGHT / nanoseconds:.1f} GB/s"


def read_kernels(database: Path) -> list[tuple]:
    """Start, end, name, and how long the CPU needed to start it. Times are in nanoseconds."""
    connection = sqlite3.connect(database)
    kernels = connection.execute(
        "SELECT k.start, k.end, s.value, r.end - r.start "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName "
        "LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId "
        "ORDER BY k.start"
    ).fetchall()
    connection.close()
    return kernels


def report_prompt(database: Path, tokens: int) -> None:
    kernels = read_kernels(database)
    # The first scores end the prompt. Only the output layer uses this kernel in a batch.
    last = next((i for i, kernel in enumerate(kernels) if "int4_matvec" in kernel[2]), None)
    if last is None or not any("matmul" in kernel[2] for kernel in kernels[:last]):
        sys.exit("--prompt needs a variant that processes many prompt tokens at once")
    time = defaultdict(int)
    for start, end, name, _ in kernels[: last + 1]:
        time[name.removesuffix("_kernel")] += end - start
    total = kernels[last][1] - kernels[0][0]
    time["gaps between kernels"] = total - sum(time.values())
    print(f"Per token of a prompt with {tokens} tokens:\n")
    for label, nanoseconds in sorted(time.items(), key=lambda item: -item[1]):
        print(f"{label:28}{nanoseconds / tokens / 1e3:8.0f} us{nanoseconds / total:8.1%}")
    print(f"{'total':28}{total / tokens / 1e3:8.0f} us")


def report(database: Path, variant: str) -> None:
    kernels = read_kernels(database)
    # A generated token ends with its last matrix, the output layer, and the choice of the next one.
    # So count matrices from the end.
    matrices = matrices_of_one_token(variant)
    products = [i for i, kernel in enumerate(kernels) if "int4_matvec" in kernel[2]]
    if KERNEL_VARIANTS[variant].batch_prompts:
        # The prompt uses another kernel, except for the output layer after its last token.
        expected = GENERATED_TOKENS * len(matrices) + 1
    else:  # Prompt tokens except the last one skip the output layer.
        expected = (PROMPT_TOKENS + GENERATED_TOKENS) * len(matrices) - (PROMPT_TOKENS - 1)
    if len(products) != expected:
        sys.exit(f"{len(products)} matrix products found, {expected} expected")
    ends = products[-1 - GENERATED_TOKENS * len(matrices) :: len(matrices)]
    for token, end in enumerate(ends):
        while end + 1 < len(kernels) and kernels[end + 1][2] in SAMPLING:
            end += 1
        ends[token] = end

    total = (kernels[ends[-1]][1] - kernels[ends[0]][1]) / GENERATED_TOKENS
    time, count = defaultdict(int), defaultdict(int)
    inside, between, launches = [], [], []
    for token in range(GENERATED_TOKENS):
        first, last = ends[token] + 1, ends[token + 1]
        between.append(kernels[first][0] - kernels[first - 1][1])
        shapes = iter(matrices)
        for i in range(first, last + 1):
            start, end, name, launch = kernels[i]
            label = name.removesuffix("_kernel")
            if "int4_matvec" in name:
                label = next(shapes)
            time[label] += end - start
            count[label] += 1
            if launch is not None:
                launches.append(launch)
            if i > first:
                inside.append(start - kernels[i - 1][1])

    def line(what: str, nanoseconds: float, number: int | str = "", speed: str = "") -> None:
        time = f"{nanoseconds / 1e6:.2f} ms"
        print(f"{what:28}{number:>8}{time:>12}{nanoseconds / total:8.1%}{speed:>11}".rstrip())

    print(f"Per generated token, average of {GENERATED_TOKENS}:\n")
    print(f"{'':28}{'Kernels':>8}{'Time':>12}{'Share':>8}{'Speed':>11}")
    for label, nanoseconds in sorted(time.items(), key=lambda item: -item[1]):
        number, speed = count[label] // GENERATED_TOKENS, ""
        if isinstance(label, tuple):  # a matrix
            speed = gb_per_s(label, nanoseconds / count[label])
            label = f"matrix {label[0]} x {label[1]}"
        line(label, nanoseconds / GENERATED_TOKENS, number, speed)
    products = sum(nanoseconds for label, nanoseconds in time.items() if isinstance(label, tuple))
    weights = sum(math.prod(shape) for shape in matrices)
    speed = gb_per_s((weights, 1), products / GENERATED_TOKENS)
    line("all matrices", products / GENERATED_TOKENS, len(matrices), speed)
    line("gaps between kernels", sum(inside) / GENERATED_TOKENS)
    line("gap between two tokens", sum(between) / GENERATED_TOKENS)
    line("total", total, sum(count.values()) // GENERATED_TOKENS)
    print(f"\nGap between two kernels: median {statistics.median(inside) / 1e3:.2f} us")
    if KERNEL_VARIANTS[variant].use_graph:
        return  # one call starts many kernels
    print(f"Starting a kernel on the CPU: median {statistics.median(launches) / 1e3:.2f} us")


if __name__ == "__main__":
    main()
