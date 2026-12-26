"""Commands: measure bandwidth, measure an engine, draw a chart.

uv run python -m llm_inference.bench bandwidth --task 02 --power-mode "..."
uv run python -m llm_inference.bench sizes --task 02
uv run python -m llm_inference.bench engine --task 02 --power-mode "..." --backend fake
uv run python -m llm_inference.bench chart --model Qwen3.8-27B
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from llm_inference.api import Engine, FakeEngine
from llm_inference.bench import results
from llm_inference.bench.chart import draw_speed_chart, newest_per_step
from llm_inference.bench.machine import REPO, GpuMonitor, describe_machine, gpu_is_locked
from llm_inference.bench.prompts import build_prompt, prompt_sets
from llm_inference.bench.results import (
    BandwidthResult,
    BandwidthTest,
    Conditions,
    EngineResult,
    Origin,
    Workload,
)
from llm_inference.bench.runner import measure_bandwidth, measure_engine

RESULTS_DIR = REPO / "results"

# Much larger than the GPU's cache, so that nearly every read goes to the memory chips. The
# command "sizes" shows how the size changes the result.
BUFFER_BYTES = 4 * 2**30
READ_PASSES = 400  # about 2 s per run, because the energy counter updates only every 0.1 s
COPY_PASSES = 200


def main() -> None:
    args = _parse_arguments()
    if args.command == "chart":
        _chart(args)
        return
    if not gpu_is_locked():
        sys.exit(f"Take the GPU first: uv run python tools/gpu_lock.py acquire --task {args.task}")
    if args.command == "sizes":
        _sizes()
    elif args.command == "bandwidth":
        _bandwidth(args)
    else:
        _engine(args)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="llm_inference.bench", description="Benchmarks.")
    commands = parser.add_subparsers(dest="command", required=True)

    task = argparse.ArgumentParser(add_help=False)
    task.add_argument("--task", required=True, help="number of the step, for example 02")
    common = argparse.ArgumentParser(add_help=False, parents=[task])
    common.add_argument("--power-mode", required=True, help="the laptop's current power mode")
    common.add_argument("--runs", type=int, default=results.MIN_RUNS)
    common.add_argument("--output", type=Path, default=RESULTS_DIR, help="folder for the result")

    commands.add_parser("bandwidth", parents=[common], help="measure the GPU's memory")

    commands.add_parser("sizes", parents=[task], help="read speed for different buffer sizes")

    engine = commands.add_parser("engine", parents=[common], help="measure an engine")
    engine.add_argument("--backend", required=True, choices=["fake", "reference", "cuda"])
    engine.add_argument("--model", help="folder name inside ENGINE_MODELS_DIR")
    engine.add_argument("--variant", help="kernels of the cuda backend, default: the newest")
    engine.add_argument("--prompt-set", default="prose", choices=prompt_sets())
    engine.add_argument("--prompt-tokens", type=int, default=128)
    engine.add_argument("--generate", type=int, default=256)

    chart = commands.add_parser("chart", help="draw the speed of every step")
    chart.add_argument("--model", required=True)
    chart.add_argument("--prompt-tokens", type=int, default=128)
    chart.add_argument("--results", type=Path, default=RESULTS_DIR)
    chart.add_argument("--output", type=Path, default=RESULTS_DIR / "speed.svg")

    args = parser.parse_args()
    if args.command == "engine" and args.backend != "fake" and args.model is None:
        parser.error("--model is needed for every backend except fake")
    if args.command == "engine" and args.backend != "cuda" and args.variant is not None:
        parser.error("--variant is only for the cuda backend")
    if args.command in ("bandwidth", "engine") and args.runs < results.MIN_RUNS:
        parser.error(f"--runs must be at least {results.MIN_RUNS}")
    return args


def _bandwidth(args: argparse.Namespace) -> None:
    from llm_inference import _native  # not at the top: the other commands work without a build

    # Before the measurement, so that a problem such as battery power shows up at once.
    origin, machine = Origin.now(args.task), describe_machine(args.power_mode)
    print(f"Memory of the {machine.gpu}: {machine.theoretical_gb_per_s:.0f} GB/s theoretical")

    def measure(name: str, passes: int, moves_per_byte: int) -> BandwidthTest:
        kernel = getattr(_native, f"{name}_seconds")
        test = measure_bandwidth(
            kernel, BUFFER_BYTES, passes, moves_per_byte, args.runs, GpuMonitor()
        )
        speed, share = test.gb_per_s, test.gb_per_s.median / machine.theoretical_gb_per_s
        print(
            f"{name}: median {speed.median:.1f} GB/s ({share:.1%}), "
            f"{speed.min:.1f} to {speed.max:.1f} in {args.runs} runs"
        )
        _print_conditions(test.conditions)
        return test

    result = BandwidthResult(
        origin=origin,
        machine=machine,
        read=measure("read", READ_PASSES, moves_per_byte=1),
        copy=measure("copy", COPY_PASSES, moves_per_byte=2),
    )
    _save(result, args.output, "bandwidth")


def _sizes() -> None:
    from llm_inference import _native

    print("  Buffer   Read speed")
    for mebibytes in (16, 32, 64, 128, 256, 512, 1024, 4096, 8192):
        size = mebibytes * 2**20
        passes = 400 * 2**30 // size  # about 0.5 s, whatever the size
        _native.read_seconds(size, passes)  # warm-up
        seconds = _native.read_seconds(size, passes)
        print(f"{mebibytes:5} MiB {size * passes / seconds / 1e9:7.1f} GB/s")


def _engine(args: argparse.Namespace) -> None:
    origin, machine = Origin.now(args.task), describe_machine(args.power_mode)
    engine: Engine
    kernel_variant = bytes_per_token = None
    if args.backend == "fake":
        engine, model_dir, model, weight_format = FakeEngine(), Path(), "none", "none"
        prompt = build_prompt(args.prompt_set, args.prompt_tokens, lambda text: [1] * len(text))
    else:
        # Loading PyTorch takes seconds, so only the backend that needs it does so.
        from llm_inference.model.config import load_config
        from llm_inference.model.tokenizer import ChatTokenizer
        from llm_inference.quant.checkpoint import Int4Checkpoint, open_checkpoint

        if "ENGINE_MODELS_DIR" not in os.environ:
            sys.exit("Set ENGINE_MODELS_DIR to the folder with the downloaded models.")
        model = args.model
        model_dir = Path(os.environ["ENGINE_MODELS_DIR"]) / model
        checkpoint = open_checkpoint(model_dir, load_config(model_dir))  # reads no weights yet
        weight_format = "int4" if isinstance(checkpoint, Int4Checkpoint) else "bf16"
        prompt = build_prompt(args.prompt_set, args.prompt_tokens, ChatTokenizer(model_dir).encode)
        if args.backend == "cuda":
            from llm_inference.cuda import NEWEST_VARIANT, CudaEngine

            kernel_variant = args.variant or NEWEST_VARIANT
            engine = CudaEngine(kernel_variant)
        else:
            from llm_inference.reference.model import ReferenceEngine

            engine = ReferenceEngine()

    context = args.prompt_tokens + args.generate
    engine.load(model_dir, max_context=context)
    if args.backend == "cuda":
        bytes_per_token = engine.bytes_per_token(args.prompt_tokens, args.generate)
    workload = Workload(
        backend=args.backend,
        kernel_variant=kernel_variant,
        model=model,
        model_revision=_model_revision(model_dir),
        weight_format=weight_format,
        prompt_set=args.prompt_set,
        prompt_tokens=args.prompt_tokens,
        generated_tokens=args.generate,
        context_tokens=context,
        temperature=0.0,
    )
    result = measure_engine(
        engine,
        prompt,
        workload,
        args.runs,
        GpuMonitor(),
        origin,
        machine,
        bytes_per_token=bytes_per_token,
        measured_gb_per_s=_measured_bandwidth(),
    )
    for name, unit in (
        ("prompt_tokens_per_s", "prompt tokens per second"),
        ("decode_tokens_per_s", "generated tokens per second"),
        ("first_token_s", "seconds to the first token"),
        ("joules_per_token", "joules per generated token"),
    ):
        summary = getattr(result, name)
        print(f"{summary.median:10.3f}  {unit} ({summary.min:.3f} to {summary.max:.3f})")
    if use := result.bandwidth_use:
        print(
            f"{use.of_measured:10.1%}  of the measured memory bandwidth "
            f"({use.bytes_per_token / 1e9:.3f} GB per token)"
        )
    _print_conditions(result.conditions)
    _save(result, args.output, f"{args.backend}-{model}-{weight_format}-{args.prompt_tokens}")


def _chart(args: argparse.Namespace) -> None:
    matching = [
        result
        for result in results.load_all(args.results)
        if isinstance(result, EngineResult)
        and result.workload.model == args.model
        and result.workload.prompt_tokens == args.prompt_tokens
    ]
    if not matching:
        sys.exit(f"No results for {args.model} with {args.prompt_tokens} prompt tokens.")
    args.output.write_text(draw_speed_chart(newest_per_step(matching)), "utf-8", newline="\n")
    print(f"Chart written: {args.output}")


def _measured_bandwidth() -> float | None:
    """The read speed of the newest official bandwidth result."""
    tests = [r for r in results.load_all(RESULTS_DIR) if isinstance(r, BandwidthResult)]
    return tests[-1].read.gb_per_s.median if tests else None


def _model_revision(model_dir: Path) -> str | None:
    """The version of the model files. The Hugging Face download tool leaves it in this file."""
    path = model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    return path.read_text(encoding="utf-8").splitlines()[0] if path.exists() else None


def _print_conditions(conditions: Conditions) -> None:
    print(
        f"  GPU {conditions.gpu_clock_mhz.mean:.0f} MHz, "
        f"memory {conditions.memory_clock_mhz.mean:.0f} MHz, "
        f"{conditions.temperature_c.max:.0f} °C at most, {conditions.power_w.mean:.0f} W"
    )


def _save(result: results.Result, folder: Path, name: str) -> None:
    time = datetime.fromisoformat(result.origin.time).strftime("%Y%m%d-%H%M%S")
    path = folder / f"{result.origin.task}-{name}-{time}.json"
    results.save(result, path)
    print(f"Result written: {path}")


if __name__ == "__main__":
    main()
