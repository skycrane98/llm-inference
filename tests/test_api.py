"""Tests for the engine interface, using the fake backend. No GPU needed."""

from pathlib import Path

import numpy as np
import pytest

from llm_inference.api import Engine, FakeEngine, SamplingParams, StopReason

GREEDY = SamplingParams()


@pytest.fixture
def engine() -> Engine:
    engine = FakeEngine(reply=[5, 6, 7], stop_token=0)
    engine.load(Path("unused"), max_context=20)
    return engine


def generate(engine: Engine, max_tokens: int, sampling: SamplingParams = GREEDY):
    tokens: list[int] = []

    def on_token(token: int) -> bool:
        tokens.append(token)
        return True

    reason = engine.decode(max_tokens, sampling, on_token)
    return tokens, reason


def test_streams_reply_until_stop_token(engine):
    engine.prefill([1, 2])
    assert generate(engine, 10) == ([5, 6, 7], StopReason.STOP_TOKEN)
    # The stop token was not added: 2 prompt tokens + 3 reply tokens.
    assert engine.snapshot().position == 5


def test_two_short_decodes_equal_one_long_decode(engine):
    engine.prefill([1])
    first, reason = generate(engine, 2)
    second, _ = generate(engine, 1)
    assert reason is StopReason.MAX_TOKENS
    assert first + second == [5, 6, 7]


def test_callback_stops_and_keeps_the_reported_token(engine):
    engine.prefill([1])
    assert engine.decode(10, GREEDY, lambda token: False) is StopReason.CALLBACK
    assert engine.snapshot().position == 2
    assert generate(engine, 1)[0] == [6]


def test_ignoring_stop_tokens_gives_a_fixed_count(engine):
    engine.prefill([1])
    tokens, reason = generate(engine, 6, SamplingParams(ignore_stop_tokens=True))
    assert tokens == [5, 6, 7, 0, 5, 6]
    assert reason is StopReason.MAX_TOKENS


def test_stops_when_the_context_is_full(engine):
    engine.prefill([1] * 18)
    assert generate(engine, 10) == ([5, 6], StopReason.CONTEXT_FULL)
    assert engine.snapshot().position == 20


def test_a_prompt_that_does_not_fit_changes_nothing(engine):
    engine.prefill([1] * 15)
    with pytest.raises(ValueError, match="do not fit"):
        engine.prefill([1] * 6)
    assert engine.snapshot().position == 15
    assert engine.stats().prompt_tokens == 15


def test_snapshot_can_be_restored_repeatedly(engine):
    engine.prefill([1, 2])
    generate(engine, 1)
    snap = engine.snapshot()
    for _ in range(2):
        assert generate(engine, 10)[0] == [6, 7]
        engine.restore(snap)
        assert engine.snapshot().position == 3


def test_logits_predict_the_next_token(engine):
    engine.prefill([1])
    predicted = int(np.argmax(engine.logits()))
    assert generate(engine, 1)[0] == [predicted]


def test_stats_count_tokens_until_reset(engine):
    engine.prefill([1, 2])
    generate(engine, 3)
    assert (engine.stats().prompt_tokens, engine.stats().generated_tokens) == (2, 3)
    assert engine.stats().decode_seconds > 0
    engine.reset()
    assert (engine.stats().prompt_tokens, engine.stats().generated_tokens) == (0, 0)
    assert engine.snapshot().position == 0


def test_wrong_call_order_is_an_error():
    engine = FakeEngine()
    with pytest.raises(RuntimeError, match="load"):
        engine.prefill([1])
    engine.load(Path("unused"), max_context=4)
    with pytest.raises(RuntimeError, match="prefill"):
        generate(engine, 1)


@pytest.mark.parametrize("bad", [{"temperature": -1}, {"top_k": -1}, {"top_p": 0}, {"top_p": 1.1}])
def test_invalid_sampling_is_rejected(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)
