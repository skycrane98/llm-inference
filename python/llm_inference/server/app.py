"""The web server: OpenAI's chat API for one engine.

The engine works in its own thread, because it would block all other requests otherwise. One request
runs, one more can wait, and all others are turned away.
"""

import asyncio
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_inference.server.chat import Chat, Job, Result
from llm_inference.server.metrics import CONTENT_TYPE
from llm_inference.server.protocol import ApiError, ChatRequest, explain
from llm_inference.server.text import Piece

_log = logging.getLogger("uvicorn.error")  # appears in the console
_SECONDS_BETWEEN_CHECKS = 0.2  # whether the client is still there


class _Turns:
    """Lets one request run and one wait."""

    def __init__(self) -> None:
        self._running = asyncio.Lock()
        self._inside = 0

    async def enter(self) -> None:
        if self._inside == 2:
            message = "the server is busy: one request is running and one is waiting"
            raise ApiError(message, status=429, code="server_busy", kind="server_error")
        self._inside += 1
        try:
            await self._running.acquire()
        except asyncio.CancelledError:
            self._inside -= 1
            raise

    def leave(self) -> None:
        self._running.release()
        self._inside -= 1


class _Run:
    """A job in the engine's thread. Iterating returns its pieces, and at the end the result."""

    def __init__(self, chat: Chat, job: Job, thread: ThreadPoolExecutor) -> None:
        self.cancelled = threading.Event()
        self._items: asyncio.Queue[Piece | Result | Exception | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def put(item: Piece | Result | Exception | None) -> None:
            loop.call_soon_threadsafe(self._items.put_nowait, item)

        def work() -> None:
            try:
                put(chat.run(job, put, self.cancelled))
            except Exception as error:
                _log.exception("The engine failed")
                put(error)

        self.done = loop.run_in_executor(thread, work)

    async def __aiter__(self) -> AsyncIterator[Piece | Result]:
        try:
            while True:
                item = await self._items.get()
                if item is None:  # cancelled
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
                if isinstance(item, Result):
                    return
        finally:
            self.cancelled.set()


async def _wait_until_gone(request: Request) -> None:
    while not await request.is_disconnected():
        await asyncio.sleep(_SECONDS_BETWEEN_CHECKS)


def _usage(result: Result) -> dict[str, Any]:
    return {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.prompt_tokens + result.completion_tokens,
        "completion_tokens_details": {"reasoning_tokens": result.reasoning_tokens},
    }


def _energy(result: Result) -> dict[str, Any]:
    """An extra field that OpenAI's API does not have. Empty if the energy was not measured."""
    prompt, generation = result.usage.prompt, result.usage.generation
    if prompt.joules is None or generation.joules is None:
        return {}
    total = prompt.joules + generation.joules
    energy = {
        "prompt_joules": prompt.joules,
        "generation_joules": generation.joules,
        "total_joules": total,
    }
    if prompt.above_idle_joules is not None and generation.above_idle_joules is not None:
        energy["above_idle_joules"] = prompt.above_idle_joules + generation.above_idle_joules
    if result.completion_tokens:
        # Of the whole request, as in our benchmark.
        energy["joules_per_token"] = total / result.completion_tokens
    return {"energy": {name: round(value, 3) for name, value in energy.items()}}


def _delta(piece: Piece) -> dict[str, str]:
    parts = {"reasoning_content": piece.reasoning, "content": piece.content}
    return {name: text for name, text in parts.items() if text}


async def _whole_reply(run: _Run, head: dict[str, Any]) -> dict[str, Any] | None:
    """None if the client is gone."""
    reasoning, content, result = [], [], None
    async for item in run:
        if isinstance(item, Result):
            result = item
        else:
            reasoning.append(item.reasoning)
            content.append(item.content)
    if result is None:
        return None
    message = {"role": "assistant", "content": "".join(content)}
    if any(reasoning):
        message["reasoning_content"] = "".join(reasoning)
    choice = {
        "index": 0,
        "message": message,
        "logprobs": None,
        "finish_reason": result.finish_reason,
    }
    body = {"object": "chat.completion", "choices": [choice], "usage": _usage(result)}
    return head | body | _energy(result)


async def _events(run: _Run, head: dict[str, Any], include_usage: bool) -> AsyncIterator[str]:
    """The reply as server-sent events: lines that start with "data: "."""

    def event(
        delta: dict[str, str], finish_reason: str | None = None, extra: dict[str, Any] | None = None
    ) -> str:
        choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}
        usage = {"usage": None} if include_usage else {}
        return line({"choices": [choice]} | usage | (extra or {}))

    def line(content: dict[str, Any]) -> str:
        body = head | {"object": "chat.completion.chunk"} | content
        return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

    yield event({"role": "assistant", "content": ""})
    try:
        async for item in run:
            if isinstance(item, Piece):
                yield event(_delta(item))
                continue
            if include_usage:
                yield event({}, item.finish_reason)
                yield line({"choices": [], "usage": _usage(item)} | _energy(item))
            else:
                yield event({}, item.finish_reason, _energy(item))
            yield "data: [DONE]\n\n"
    except Exception as error:  # the status 200 is already sent, so the error is an event
        yield f"data: {json.dumps(_internal_error(error).body)}\n\n"


def _internal_error(error: Exception) -> ApiError:
    message = f"the engine failed: {type(error).__name__}: {error}"
    return ApiError(message, status=500, code="engine_error", kind="server_error")


class _QuietStop:
    """When the server stops, it cancels the requests that are left. Without this, the console would
    show a long error for each of them, as if the server had crashed."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        started = False

        async def watched_send(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await self._app(scope, receive, watched_send)
        except asyncio.CancelledError:
            if not started:
                error = ApiError("the server is stopping", status=503, kind="server_error")
                await JSONResponse(error.body, error.status)(scope, receive, send)


def create_app(chat: Chat, allowed_hosts: list[str]) -> FastAPI:
    turns, started = _Turns(), int(time.time())
    thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")
    runs: set[_Run] = set()  # the running one, for the shutdown

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        for run in runs:
            run.cancelled.set()
        thread.shutdown()

    # The automatic documentation pages would load scripts from the internet.
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    # Without this, a website that gives its own name the address 127.0.0.1 could use the server
    # from the user's browser.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    app.add_middleware(_QuietStop)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, error: ApiError) -> JSONResponse:
        headers = {"Retry-After": "1"} if error.status == 429 else None
        return JSONResponse(error.body, error.status, headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        return await api_error(request, explain(list(error.errors())))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        message = f"{request.method} {request.url.path}: {error.detail}"
        return await api_error(request, ApiError(message, error.status_code))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, _: Exception) -> JSONResponse:
        message = "unexpected error, see the console of the server"
        return await api_error(request, ApiError(message, status=500, kind="server_error"))

    model = {"id": chat.model, "object": "model", "created": started, "owned_by": "llm-inference"}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [model]}

    @app.get("/v1/models/{name:path}")
    async def one_model(name: str) -> dict[str, Any]:
        if name != chat.model:
            message = f"the model '{name}' does not exist"
            raise ApiError(message, status=404, param="model", code="model_not_found")
        return model

    @app.get("/metrics")
    async def metrics() -> Response:
        text = chat.metrics.text(chat.meter.gpu, chat.meter.idle_watts)
        return PlainTextResponse(text, media_type=CONTENT_TYPE)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, request: Request) -> Response:
        # A long text takes a while to become tokens, so not in the thread of the web server.
        job = await asyncio.to_thread(chat.prepare, body)

        # Watch the client from now on: it can also leave while it waits.
        gone = asyncio.create_task(_wait_until_gone(request))
        turn = asyncio.create_task(turns.enter())
        await asyncio.wait({gone, turn}, return_when=asyncio.FIRST_COMPLETED)
        if not turn.done():
            turn.cancel()
            return Response(status_code=499)  # nobody will read it
        try:
            turn.result()  # raises if the server is busy
        except ApiError:
            gone.cancel()
            raise
        run = _Run(chat, job, thread)
        runs.add(run)
        gone.add_done_callback(lambda task: task.cancelled() or run.cancelled.set())

        # The turn ends when the engine is really free, not when the client is gone.
        def finish(_: asyncio.Future) -> None:
            turns.leave()
            gone.cancel()
            runs.discard(run)

        run.done.add_done_callback(finish)

        head = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time())}
        head["model"] = chat.model
        if body.stream:
            include_usage = body.stream_options is not None and body.stream_options.include_usage
            events = _events(run, head, include_usage)
            return StreamingResponse(events, media_type="text/event-stream")
        try:
            reply = await _whole_reply(run, head)
        except Exception as error:
            raise _internal_error(error) from error
        return Response(status_code=499) if reply is None else JSONResponse(reply)

    return app
