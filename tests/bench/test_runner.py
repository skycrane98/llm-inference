"""Tests for the measuring loop, with a fake engine and fake sensors."""

from pathlib import Path

import pytest
from samples import MACHINE, ORIGIN, WORKLOAD, FakeMonitor

from llm_inference.api import FakeEngine, StopReason
from llm_inference.bench.prompts import build_prompt, prompt_sets
from llm_inference.bench.runner import measure_bandwidth, measure_engine


class CountingEngine(FakeEngine):
    """Remembers how often it was reset, and can stop too early."""

    def __init__(self, stop_after: int | None = None) -> None:
        super().__init__()
        self.resets = 0
        self._stop_after = stop_after

    def reset(self) -> None:
        super().reset()
        self.resets += 1

    def decode(self, max_tokens, sampling, on_token) -> StopReason:
        return super().decode(self._stop_after or max_tokens, sampling, on_token)


def load(engine: FakeEngine) -> FakeEngine:
    engine.load(Path(), max_context=WORKLOAD.context_tokens)
    return engine


def test_one_warm_up_and_a_fresh_start_for_every_run():
    engine = load(CountingEngine())
    resets_by_load = engine.resets
    monitor = FakeMonitor()
    result = measure_engine(engine, [1] * 8, WORKLOAD, 5, monitor, ORIGIN, MACHINE)
    assert engine.resets - resets_by_load == 6  # one warm-up and five measured runs
    assert monitor.blocks == len(result.runs) == 5  # the warm-up is not recorded
    # 50 J for 20 tokens. More tokens than the fake's reply has: stop tokens must be ignored.
    assert result.joules_per_token.median == 2.5
    assert engine.stats().generated_tokens == 20


def test_too_few_generated_tokens_are_an_error():
    engine = load(CountingEngine(stop_after=3))
    with pytest.raises(RuntimeError, match="generated 3 of 20 tokens"):
        measure_engine(engine, [1] * 8, WORKLOAD, 5, FakeMonitor(), ORIGIN, MACHINE)


def test_bandwidth_use():
    engine = load(FakeEngine())
    result = measure_engine(
        engine,
        [1] * 8,
        WORKLOAD,
        5,
        FakeMonitor(),
        ORIGIN,
        MACHINE,
        bytes_per_token=1.0,
        measured_gb_per_s=800.0,
    )
    use = result.bandwidth_use
    assert use.of_measured == pytest.approx(result.decode_tokens_per_s.median / 800e9)
    assert use.of_theoretical == pytest.approx(result.decode_tokens_per_s.median / 896e9)


def test_bandwidth_counts_every_pass_and_direction():
    calls = []

    def seconds_for(size: int, passes: int) -> float:
        calls.append((size, passes))
        return 2.0

    test = measure_bandwidth(seconds_for, 10**9, 100, 2, 5, FakeMonitor())
    assert calls == [(10**9, 100)] * 6
    assert test.gb_per_s.median == 100.0  # 1 GB, 100 times, read and written, in 2 s


@pytest.mark.parametrize("name", prompt_sets())
@pytest.mark.parametrize("length", [1, 128, 32_768])
def test_prompt_has_the_exact_length(name, length):
    tokens = build_prompt(name, length, lambda text: list(text.encode()))
    assert len(tokens) == length


def test_prompt_is_repeated_when_the_text_is_too_short():
    once = build_prompt("prose", 10, lambda text: list(range(7)) * text.count("The town library"))
    assert once == [0, 1, 2, 3, 4, 5, 6, 0, 1, 2]
