"""Answers one chat request with an engine. Knows nothing about HTTP."""

import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import jinja2

from llm_inference.api import Engine, SamplingParams, StopReason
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


@dataclass(frozen=True)
class Result:
    finish_reason: str  # "stop" or "length"
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int


class Chat:
    """One loaded model. Only one `run` at a time."""

    def __init__(
        self,
        engine: Engine,
        tokenizer: Tokenizer,
        model: str,
        max_context: int,
        defaults: Defaults,
    ) -> None:
        self.model = model
        self._engine = engine
        self._tokenizer = tokenizer
        self._max_context = max_context
        self._defaults = defaults

    def prepare(self, request: ChatRequest) -> Job:
        """Raises ApiError if the request cannot be answered."""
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
        )

    def run(
        self, job: Job, on_piece: Callable[[Piece], None], cancelled: threading.Event
    ) -> Result | None:
        """Generate the reply. Returns None if it was cancelled."""
        text = ReplyText(self._decode, job.reasoning, job.stop)
        generated = reasoning_tokens = 0

        def send(piece: Piece) -> None:
            if piece != Piece():
                on_piece(piece)

        def on_token(token: int) -> bool:
            nonlocal generated, reasoning_tokens
            generated += 1
            reasoning_tokens += text.in_reasoning
            send(text.add(token))
            return not (text.stopped or cancelled.is_set())

        self._engine.reset()
        for start in range(0, len(job.prompt), _PROMPT_PART):
            if cancelled.is_set():
                return None
            self._engine.prefill(job.prompt[start : start + _PROMPT_PART])
        reason = self._engine.decode(job.max_tokens, job.sampling, on_token)
        if cancelled.is_set():
            return None
        send(text.finish())
        at_the_end = reason is StopReason.STOP_TOKEN or text.stopped
        return Result(
            finish_reason="stop" if at_the_end else "length",
            prompt_tokens=len(job.prompt),
            completion_tokens=generated,
            reasoning_tokens=reasoning_tokens,
        )

    def _decode(self, tokens: Sequence[int]) -> str:
        return self._tokenizer.decode(tokens, skip_special_tokens=True)
