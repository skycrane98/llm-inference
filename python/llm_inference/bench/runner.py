"""Runs the measurements: one warm-up that is thrown away, then several measured runs."""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from time import perf_counter
from typing import Protocol

from llm_inference.api import Engine, SamplingParams, StopReason
from llm_inference.bench.results import (
    BandwidthRun,
    BandwidthTest,
    BandwidthUse,
    Conditions,
    EngineResult,
    EngineRun,
    Machine,
    Origin,
    Summary,
    Workload,
    summarize,
)


class Monitor(AbstractContextManager, Protocol):
    """What the runner needs from GpuMonitor. Tests use a fake one, so they need no GPU."""

    energy_j: float

    def conditions(self) -> Conditions: ...


def measure_bandwidth(
    seconds_for: Callable[[int, int], float],
    buffer_bytes: int,
    passes: int,
    moves_per_byte: int,
    runs: int,
    monitor: Monitor,
) -> BandwidthTest:
    """Measure one kernel. `seconds_for(buffer_bytes, passes)` runs it and returns its time."""
    bytes_moved = buffer_bytes * passes * moves_per_byte
    seconds_for(buffer_bytes, passes)  # warm-up
    measured = []
    for _ in range(runs):
        with monitor:
            seconds = seconds_for(buffer_bytes, passes)
        measured.append(BandwidthRun(seconds, bytes_moved / seconds / 1e9, monitor.energy_j))
    return BandwidthTest(
        buffer_bytes=buffer_bytes,
        bytes_moved=bytes_moved,
        runs=tuple(measured),
        gb_per_s=Summary.of([run.gb_per_s for run in measured]),
        conditions=monitor.conditions(),
    )


def measure_engine(
    engine: Engine,
    prompt: Sequence[int],
    workload: Workload,
    runs: int,
    monitor: Monitor,
    origin: Origin,
    machine: Machine,
    bytes_per_token: float | None = None,
    measured_gb_per_s: float | None = None,
) -> EngineResult:
    """Measure a loaded engine. Bandwidth use is left out if one of its two inputs is None."""
    _run_once(engine, prompt, workload)  # warm-up
    measured = []
    for _ in range(runs):
        with monitor:
            prompt_speed, decode_speed, first_token = _run_once(engine, prompt, workload)
        measured.append(EngineRun(prompt_speed, decode_speed, first_token, monitor.energy_j))

    summaries = summarize(measured, workload.generated_tokens)
    use = None
    if bytes_per_token is not None and measured_gb_per_s is not None:
        gb_per_s = bytes_per_token * summaries["decode_tokens_per_s"].median / 1e9
        use = BandwidthUse(
            bytes_per_token=bytes_per_token,
            measured_gb_per_s=measured_gb_per_s,
            of_measured=gb_per_s / measured_gb_per_s,
            of_theoretical=gb_per_s / machine.theoretical_gb_per_s,
        )
    return EngineResult(
        origin=origin,
        machine=machine,
        workload=workload,
        runs=tuple(measured),
        **summaries,
        bandwidth_use=use,
        conditions=monitor.conditions(),
    )


def _run_once(
    engine: Engine, prompt: Sequence[int], workload: Workload
) -> tuple[float, float, float]:
    """Return prompt tokens per second, generated tokens per second, seconds to first token.

    The clock runs here and not in the engine, so that every backend is timed the same way.
    """
    first_token_at: float | None = None
    generated = 0

    def on_token(_: int) -> bool:
        nonlocal first_token_at, generated
        if first_token_at is None:
            first_token_at = perf_counter()
        generated += 1
        return True

    sampling = SamplingParams(temperature=workload.temperature, ignore_stop_tokens=True)
    engine.reset()
    start = perf_counter()
    engine.prefill(prompt)
    prompt_done = perf_counter()
    reason = engine.decode(workload.generated_tokens, sampling, on_token)
    end = perf_counter()

    if reason is not StopReason.MAX_TOKENS or generated != workload.generated_tokens:
        raise RuntimeError(
            f"the engine generated {generated} of {workload.generated_tokens} tokens "
            f"and stopped with {reason.value}"
        )
    return (
        len(prompt) / (prompt_done - start),
        generated / (end - prompt_done),
        first_token_at - start,
    )
