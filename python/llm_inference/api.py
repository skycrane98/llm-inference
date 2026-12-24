"""The interface that every engine backend implements, and a fake backend for tests.

The benchmark tools and the API server use only this interface. They work the same way with the
fake, the PyTorch and the CUDA backend.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np


class StopReason(Enum):
    """Why `Engine.decode` returned."""

    MAX_TOKENS = "max_tokens"
    STOP_TOKEN = "stop_token"  # the model ended its reply
    CALLBACK = "callback"  # on_token returned False
    CONTEXT_FULL = "context_full"  # no room for another token


@dataclass(frozen=True)
class SamplingParams:
    """How the next token is chosen. The defaults are greedy: always the most likely token."""

    temperature: float = 0.0  # 0 means greedy
    top_k: int = 0  # 0 means off
    top_p: float = 1.0  # 1 means off
    seed: int = 0
    # Treat stop tokens like any other token. Benchmarks need this to generate a fixed number.
    ignore_stop_tokens: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be 0 or higher")
        if self.top_k < 0:
            raise ValueError("top_k must be 0 or higher")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be above 0 and at most 1")


@dataclass(frozen=True)
class EngineStats:
    """Totals since the last `load` or `reset`. `restore` does not change them."""

    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0


class Snapshot(Protocol):
    """A saved model state. Everything except `position` is private to the backend."""

    @property
    def position(self) -> int:
        """Number of tokens in the saved state."""
        ...


class Engine(Protocol):
    """One loaded model that handles one request at a time.

    `load` must be called first. The state is everything the model remembers: KV cache, recurrent
    state, convolution state and position.
    """

    def load(self, model_dir: Path, max_context: int) -> None:
        """Load the weights and make room for `max_context` tokens."""
        ...

    def reset(self) -> None:
        """Forget all tokens and set the statistics to zero. The weights stay loaded."""
        ...

    def prefill(self, tokens: Sequence[int]) -> None:
        """Add prompt tokens to the state.

        Raises ValueError, without changing the state, if `tokens` is empty or does not fit.
        """
        ...

    def decode(
        self,
        max_tokens: int,
        sampling: SamplingParams,
        on_token: Callable[[int], bool],
    ) -> StopReason:
        """Generate up to `max_tokens` tokens, passing each one to `on_token`.

        `on_token` returns True to continue and False to stop.

        Every token passed to `on_token` is part of the state when this returns, including the
        last one. With greedy decoding, two calls for 4 tokens therefore give the same result as
        one call for 8. A stop token is neither passed to `on_token` nor added to the state,
        unless `ignore_stop_tokens` is set.
        """
        ...

    def logits(self) -> np.ndarray:
        """Return the scores for the next token, one per vocabulary entry. For tests."""
        ...

    def snapshot(self) -> Snapshot:
        """Copy the current state. Later calls do not change the copy."""
        ...

    def restore(self, snap: Snapshot) -> None:
        """Return to a saved state. The same snapshot can be restored many times."""
        ...

    def stats(self) -> EngineStats: ...


@dataclass(frozen=True)
class _FakeSnapshot:
    position: int
    reply_index: int


class FakeEngine:
    """An engine without a model, for testing other code without a GPU or weights.

    After any prompt it "generates" the tokens in `reply`, then the stop token. If stop tokens are
    ignored, the stop token is reported and the reply starts again.
    """

    def __init__(
        self,
        reply: Sequence[int] = (1, 2, 3, 4, 5),
        stop_token: int = 0,
        vocab_size: int = 16,
    ) -> None:
        self._script = (*reply, stop_token)
        if not all(0 <= token < vocab_size for token in self._script):
            raise ValueError("reply and stop_token must be smaller than vocab_size")
        if stop_token in reply:
            raise ValueError("reply must not contain the stop token")
        self._stop_token = stop_token
        self._vocab_size = vocab_size
        self._max_context: int | None = None  # None until load() is called
        self._position = 0
        self._reply_index = 0
        self._stats = EngineStats()

    def load(self, model_dir: Path, max_context: int) -> None:
        # model_dir is ignored: there are no weights.
        if max_context < 1:
            raise ValueError("max_context must be at least 1")
        self._max_context = max_context
        self.reset()

    def reset(self) -> None:
        self._loaded_context()
        self._position = 0
        self._reply_index = 0
        self._stats = EngineStats()

    def prefill(self, tokens: Sequence[int]) -> None:
        max_context = self._loaded_context()
        if len(tokens) == 0:
            raise ValueError("prefill needs at least one token")
        if self._position + len(tokens) > max_context:
            raise ValueError(
                f"{len(tokens)} tokens do not fit: {self._position} of {max_context} are in use"
            )
        start = perf_counter()
        self._position += len(tokens)
        self._reply_index = 0  # a new prompt gets a new reply
        self._add_stats(prompt_tokens=len(tokens), prefill_seconds=perf_counter() - start)

    def decode(
        self,
        max_tokens: int,
        sampling: SamplingParams,
        on_token: Callable[[int], bool],
    ) -> StopReason:
        max_context = self._loaded_context()
        self._require_prompt()
        start = perf_counter()
        generated = 0
        try:
            while generated < max_tokens:
                token = self._next_token()
                if token == self._stop_token and not sampling.ignore_stop_tokens:
                    return StopReason.STOP_TOKEN
                if self._position == max_context:
                    return StopReason.CONTEXT_FULL
                self._position += 1
                self._reply_index = (self._reply_index + 1) % len(self._script)
                generated += 1
                if not on_token(token):
                    return StopReason.CALLBACK
            return StopReason.MAX_TOKENS
        finally:
            # Also runs when on_token raises, so the statistics always match the state.
            self._add_stats(generated_tokens=generated, decode_seconds=perf_counter() - start)

    def logits(self) -> np.ndarray:
        self._loaded_context()
        self._require_prompt()
        scores = np.zeros(self._vocab_size, dtype=np.float32)
        scores[self._next_token()] = 1.0
        return scores

    def snapshot(self) -> Snapshot:
        self._loaded_context()
        return _FakeSnapshot(self._position, self._reply_index)

    def restore(self, snap: Snapshot) -> None:
        max_context = self._loaded_context()
        if not isinstance(snap, _FakeSnapshot):
            raise TypeError("this snapshot was made by a different backend")
        if snap.position > max_context:
            raise ValueError("this snapshot does not fit in max_context")
        self._position = snap.position
        self._reply_index = snap.reply_index

    def stats(self) -> EngineStats:
        return self._stats

    def _loaded_context(self) -> int:
        if self._max_context is None:
            raise RuntimeError("call load() first")
        return self._max_context

    def _require_prompt(self) -> None:
        if self._position == 0:
            raise RuntimeError("call prefill() first")

    def _next_token(self) -> int:
        return self._script[self._reply_index]

    def _add_stats(
        self,
        prompt_tokens: int = 0,
        generated_tokens: int = 0,
        prefill_seconds: float = 0.0,
        decode_seconds: float = 0.0,
    ) -> None:
        old = self._stats
        self._stats = EngineStats(
            prompt_tokens=old.prompt_tokens + prompt_tokens,
            generated_tokens=old.generated_tokens + generated_tokens,
            prefill_seconds=old.prefill_seconds + prefill_seconds,
            decode_seconds=old.decode_seconds + decode_seconds,
        )
