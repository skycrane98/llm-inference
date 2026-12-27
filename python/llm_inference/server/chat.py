"""Answers one chat request with an engine. Knows nothing about HTTP."""

import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

import jinja2

from llm_inference.api import Engine, SamplingParams, StopReason
from llm_inference.energy.meter import EnergyMeter, Usage
from llm_inference.server.metrics import Metrics
from llm_inference.server.protocol import ApiError, ChatRequest
from llm_inference.server.text import Piece, ReplyText

# A prompt is added in parts, so that a client can cancel in between. This is 4 batches of the CUDA
# engine, so the parts cost no speed.
_PROMPT_PART = 2048


class Tokenizer(Protocol):
    """What the server needs from ChatTokenizer."""

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: Sequence[int], skip_special_tokens: bool = False) -> str: ...

    def format_chat(self, messages: Sequence[Mapping[str, Any]], **options: Any) -> str: ...


@dataclass(frozen=True)
class Defaults:
    """Used if a request does not say anything else."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0


@dataclass(frozen=True)
class Job:
    """A request that was checked and can start."""

    prompt: list[int]
    max_tokens: int
    sampling: SamplingParams
    stop: list[str]
    reasoning: bool  # the reply starts with reasoning
    arrived: float  # the time of perf_counter


@dataclass(frozen=True)
class Result:
    finish_reason: str  # "stop" or "length"
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    usage: Usage


class Chat:
    """One loaded model. Only one `run` at a time."""

    def __init__(
        self,
        engine: Engine,
        tokenizer: Tokenizer,
        model: str,
        max_context: int,
        defaults: Defaults,
        meter: EnergyMeter | None = None,
    ) -> None:
        self.model = model
        self.meter = meter or EnergyMeter()
        self.metrics = Metrics()
        self._engine = engine
        self._tokenizer = tokenizer
        self._max_context = max_context
        self._defaults = defaults

    def prepare(self, request: ChatRequest) -> Job:
        """Raises ApiError if the request cannot be answered."""
        arrived = perf_counter()
        if request.model != self.model:
            message = f"the model '{request.model}' does not exist, this server has '{self.model}'"
            raise ApiError(message, status=404, param="model", code="model_not_found")
        messages = [message.for_template() for message in request.messages]
        options = request.chat_template_kwargs.model_dump()
        try:
            text = self._tokenizer.format_chat(messages, **options)
        except jinja2.TemplateError as error:  # for example without a user message
            raise ApiError(f"messages: {error}", param="messages") from error
        prompt = self._tokenizer.encode(text)
        room = self._max_context - len(prompt)
        if room < 1:
            message = f"the messages have {len(prompt)} tokens, the context {self._max_context}"
            raise ApiError(message, param="messages", code="context_length_exceeded")

        def either(value, default):
            return default if value is None else value

        sampling = SamplingParams(
            temperature=either(request.temperature, self._defaults.temperature),
            top_k=either(request.top_k, self._defaults.top_k),
            top_p=either(request.top_p, self._defaults.top_p),
            seed=either(request.seed, secrets.randbits(63)),
        )
        return Job(
            prompt=prompt,
            max_tokens=min(request.token_limit or room, room),
            sampling=sampling,
            stop=request.stop_texts,
            # The template has already opened the reasoning, or opened and closed it.
            reasoning=text.rstrip().endswith("<think>"),
            arrived=arrived,
        )

    def run(
        self, job: Job, on_piece: Callable[[Piece], None], cancelled: threading.Event
    ) -> Result | None:
        """Generate the reply. Returns None if it was cancelled."""
        text = ReplyText(self._decode, job.reasoning, job.stop)
        added = generated = reasoning_tokens = 0
        first_token: float | None = None
        outcome = "error"
        measurement = self.meter.start()

        def send(piece: Piece) -> None:
            if piece != Piece():
                on_piece(piece)

        def on_token(token: int) -> bool:
            nonlocal first_token, generated, reasoning_tokens
            first_token = first_token or perf_counter() - job.arrived
            generated += 1
            reasoning_tokens += text.in_reasoning
            send(text.add(token))
            return not (text.stopped or cancelled.is_set())

        try:
            self._engine.reset()
            while added < len(job.prompt):
                if cancelled.is_set():
                    outcome = "cancelled"
                    return None
                part = job.prompt[added : added + _PROMPT_PART]
                self._engine.prefill(part)
                added += len(part)
            measurement.prompt_done()
            reason = self._engine.decode(job.max_tokens, job.sampling, on_token)
            usage = measurement.stop()
            if cancelled.is_set():
                outcome = "cancelled"
                return None
            send(text.finish())
            outcome = "stop" if reason is StopReason.STOP_TOKEN or text.stopped else "length"
            return Result(outcome, len(job.prompt), generated, reasoning_tokens, usage)
        finally:
            usage, total = measurement.stop(), perf_counter() - job.arrived
            self.metrics.add(outcome, added, generated, usage, first_token, total)

    def _decode(self, tokens: Sequence[int]) -> str:
        return self._tokenizer.decode(tokens, skip_special_tokens=True)
