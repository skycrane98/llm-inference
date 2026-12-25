"""A valid result of each kind, measured with a fake engine and fake sensors: no GPU needed."""

from pathlib import Path

from llm_inference.api import FakeEngine
from llm_inference.bench.results import (
    BandwidthResult,
    Conditions,
    EngineResult,
    Machine,
    Origin,
    Reading,
    Workload,
)
from llm_inference.bench.runner import measure_bandwidth, measure_engine


class FakeMonitor:
    """Counts the measured blocks and always reports 50 J."""

    def __init__(self) -> None:
        self.energy_j = 0.0
        self.blocks = 0

    def __enter__(self) -> "FakeMonitor":
        return self

    def __exit__(self, *_: object) -> None:
        self.blocks += 1
        self.energy_j = 50.0

    def conditions(self) -> Conditions:
        reading = Reading(mean=2.0, min=1.0, max=3.0)
        return Conditions(reading, reading, reading, reading)


ORIGIN = Origin(task="02", time="2026-12-24T20:00:00-08:00", git_commit="abc", git_dirty=False)

MACHINE = Machine(
    gpu="Test GPU",
    driver="1.0",
    cuda="13.3",
    theoretical_gb_per_s=896.0,
    power_limit_w=160.0,
    power_mode="test",
    ac_power=True,
)

WORKLOAD = Workload(
    backend="fake",
    kernel_variant=None,
    model="none",
    model_revision=None,
    weight_format="none",
    prompt_set="prose",
    prompt_tokens=8,
    generated_tokens=20,
    context_tokens=28,
    temperature=0.0,
)


def engine_result() -> EngineResult:
    engine = FakeEngine()
    engine.load(Path(), max_context=WORKLOAD.context_tokens)
    return measure_engine(engine, [1] * 8, WORKLOAD, 5, FakeMonitor(), ORIGIN, MACHINE)


def bandwidth_result() -> BandwidthResult:
    # 100 passes over 1 GB in 0.2 s are 500 GB/s.
    test = measure_bandwidth(lambda size, passes: 0.2, 10**9, 100, 1, 5, FakeMonitor())
    return BandwidthResult(ORIGIN, MACHINE, read=test, copy=test)
