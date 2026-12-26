"""Shows where the time of a token goes, with NVIDIA's profiler Nsight Systems.

    uv run python tests/runtime/measure_timeline.py

The profiler writes down when every kernel starts and ends. This script adds the times up over the
generated tokens, per kernel and for the gaps between them. It needs no administrator rights.
"""

import argparse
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
from llm_inference.reference.golden import MODEL

PROMPT_TOKENS = 128
GENERATED_TOKENS = 32
MATRIX = "int4_matvec_kernel"
HIDDEN_SIZE = 5120
VALUE_HEADS = 48  # rows of the only matrices with less than one block of threads
BYTES_PER_WEIGHT = 0.5 + 2 / 32  # a 4-bit code, and one FP16 scale for 32 weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generate", action="store_true", help="only generate: used by the script")
    parser.add_argument("--keep", type=Path, help="folder for the profile, to open it in Nsight")
    args = parser.parse_args()
    if args.generate:
        generate()
        return
    if "ENGINE_MODELS_DIR" not in os.environ:
        sys.exit("Set ENGINE_MODELS_DIR to the folder with the downloaded models.")
    if not gpu_is_locked():
        sys.exit("Take the GPU first: uv run python tools/gpu_lock.py acquire --task 12")
    with tempfile.TemporaryDirectory() as temporary:
        folder = args.keep or Path(temporary)
        folder.mkdir(parents=True, exist_ok=True)
        report(profile(folder / "engine"))


def generate() -> None:
    from llm_inference.api import SamplingParams
    from llm_inference.bench.prompts import build_prompt
    from llm_inference.cuda import CudaEngine
    from llm_inference.model.tokenizer import ChatTokenizer

    folder = Path(os.environ["ENGINE_MODELS_DIR"]) / MODEL
    engine = CudaEngine()
    engine.load(folder, max_context=PROMPT_TOKENS + GENERATED_TOKENS)
    engine.prefill(build_prompt("prose", PROMPT_TOKENS, ChatTokenizer(folder).encode))
    sampling = SamplingParams(ignore_stop_tokens=True)
    engine.decode(GENERATED_TOKENS, sampling, lambda token: True)


def find_nsys() -> str:
    folder = Path(os.environ.get("PROGRAMFILES", "")) / "NVIDIA Corporation"
    found = sorted(folder.glob("Nsight Systems */target-windows-x64/nsys.exe"))
    program = shutil.which("nsys") or (str(found[-1]) if found else None)
    return program or sys.exit("Nsight Systems was not found. It comes with the CUDA Toolkit.")


def profile(target: Path) -> Path:
    nsys, database = find_nsys(), target.with_suffix(".sqlite")
    recording = target.with_suffix(".nsys-rep")
    run = [nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none"]
    run += ["--force-overwrite=true", f"--output={target}", sys.executable, __file__, "--generate"]
    export = [nsys, "export", "--type=sqlite", "--force-overwrite=true"]
    for command in (run, [*export, f"--output={database}", str(recording)]):
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if result.returncode != 0:
            sys.exit(f"{result.stdout}\n{result.stderr}\nNsight Systems failed, see above.")
    return database


def matrix_shape(rows: int, kernel_before: tuple) -> str:
    """Rows x columns. The profile has only the number of threads: one per row, in blocks of 256."""
    if rows <= 256:
        return f"{VALUE_HEADS} x {HIDDEN_SIZE}"
    # Matrices that return to the hidden size read the result of a gate, with a thread per number.
    # All others read the hidden state itself.
    columns = kernel_before[3] if rows == HIDDEN_SIZE else HIDDEN_SIZE
    return f"{rows} x {columns}"


def gb_per_s(label: str, nanoseconds: float) -> str:
    """How fast the weights of a matrix were read. Empty for all other kernels."""
    if " x " not in label:
        return ""
    rows, columns = (int(part) for part in label.split(maxsplit=1)[1].split(" x "))
    return f"{rows * columns * BYTES_PER_WEIGHT / nanoseconds:.1f} GB/s"


def report(database: Path) -> None:
    connection = sqlite3.connect(database)
    kernels = connection.execute(
        "SELECT k.start, k.end, s.value, k.gridX * k.blockX, r.end - r.start "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName "
        "JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId "
        "ORDER BY k.start"
    ).fetchall()
    connection.close()

    # A token ends with the largest matrix, the output layer. The whole prompt needs it only once.
    largest = max(threads for _, _, name, threads, _ in kernels if name == MATRIX)
    ends = [i for i, kernel in enumerate(kernels) if kernel[2:4] == (MATRIX, largest)]
    if len(ends) != GENERATED_TOKENS + 1:
        sys.exit(f"{len(ends)} output layers found, {GENERATED_TOKENS + 1} expected")

    total = (kernels[ends[-1]][1] - kernels[ends[0]][1]) / GENERATED_TOKENS
    time, count = defaultdict(int), defaultdict(int)
    inside, between, launches = [], [], []
    for token in range(GENERATED_TOKENS):
        first, last = ends[token] + 1, ends[token + 1]
        between.append(kernels[first][0] - kernels[first - 1][1])
        for i in range(first, last + 1):
            start, end, name, threads, launch = kernels[i]
            label = name.removesuffix("_kernel")
            if name == MATRIX:
                label += " " + matrix_shape(threads, kernels[i - 1])
            time[label] += end - start
            count[label] += 1
            launches.append(launch)
            if i > first:
                inside.append(start - kernels[i - 1][1])

    def line(what: str, nanoseconds: float, number: int | str = "", speed: str = "") -> None:
        time = f"{nanoseconds / 1e6:.2f} ms"
        print(f"{what:28}{number:>8}{time:>12}{nanoseconds / total:8.1%}{speed:>11}".rstrip())

    print(f"Per generated token, average of {GENERATED_TOKENS}:\n")
    print(f"{'':28}{'Kernels':>8}{'Time':>12}{'Share':>8}{'Speed':>11}")
    for label, nanoseconds in sorted(time.items(), key=lambda item: -item[1]):
        speed = gb_per_s(label, nanoseconds / count[label])
        line(label, nanoseconds / GENERATED_TOKENS, count[label] // GENERATED_TOKENS, speed)
    line("gaps between kernels", sum(inside) / GENERATED_TOKENS)
    line("gap between two tokens", sum(between) / GENERATED_TOKENS)
    line("total", total, sum(count.values()) // GENERATED_TOKENS)
    print(f"\nGap between two kernels: median {statistics.median(inside) / 1e3:.2f} us")
    print(f"Starting a kernel on the CPU: median {statistics.median(launches) / 1e3:.2f} us")


if __name__ == "__main__":
    main()
