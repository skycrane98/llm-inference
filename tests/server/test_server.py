"""Tests the server over a real connection, with the official client and with plain requests."""

import http.client
import json
import socket
import struct
import threading
import time
from contextlib import contextmanager

import openai
import pytest
import uvicorn

from llm_inference.api import SamplingParams
from llm_inference.server.__main__ import EVENT_LOOP, LOCAL_NAMES
from llm_inference.server.app import create_app
from llm_inference.server.backends import ByteTokenizer, FakeChatEngine, load_chat, read_defaults
from llm_inference.server.chat import Chat, Defaults

ANSWER = "Hello! I am a fake engine 🤖 and always say the same."
THOUGHTS = "The user wants an answer."
HI = [{"role": "user", "content": "Hi"}]


class SlowEngine(FakeChatEngine):
    """Generates until it is told to stop, and records what the server asks for."""

    def __init__(self) -> None:
        super().__init__()
        self.prefills: list[int] = []
        self.sampling: SamplingParams | None = None
        self.generating = threading.Event()
        self.stopped = threading.Event()
        self.may_continue = threading.Event()
        self.fail = False

    def reset(self) -> None:
        super().reset()
        self.prefills = []

    def prefill(self, tokens) -> None:
        super().prefill(tokens)
        self.prefills.append(len(tokens))

    def decode(self, max_tokens, sampling, on_token):
        self.sampling = sampling
        if self.fail:
            raise RuntimeError("out of memory")
        self.stopped.clear()
        self.generating.set()

        def slowly(token: int) -> bool:
            if not self.may_continue.is_set():
                time.sleep(0.01)
            return on_token(token)

        # The reply starts again and again.
        endless = SamplingParams(ignore_stop_tokens=not self.may_continue.is_set())
        try:
            return super().decode(max_tokens, endless, slowly)
        finally:
            self.generating.clear()
            self.stopped.set()


@contextmanager
def serve(chat: Chat):
    config = uvicorn.Config(
        create_app(chat, LOCAL_NAMES),
        port=0,
        loop=EVENT_LOOP,
        log_config=None,  # so that pytest sees the messages
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.01)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


@pytest.fixture(scope="module")
def port():
    with serve(load_chat("fake", "", max_context=5000)) as port:
        yield port


@pytest.fixture
def slow():
    engine = SlowEngine()
    engine.load(None, 100_000)
    chat = Chat(engine, ByteTokenizer(), "fake", 100_000, Defaults(0.7, 20, 0.95))
    with serve(chat) as port:
        yield engine, port
        engine.may_continue.set()


def client(port: int, **options) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1", api_key="unused", max_retries=0, **options
    )


def post(port: int, body, headers=None) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    data = body if isinstance(body, str) else json.dumps(body)
    headers = {"Content-Type": "application/json"} | (headers or {})
    connection.request("POST", "/v1/chat/completions", data, headers)
    response = connection.getresponse()
    text = response.read().decode()
    connection.close()
    try:
        return response.status, json.loads(text)
    except json.JSONDecodeError:
        return response.status, {"text": text}


# --- The official client ---


def test_models(port):
    assert [model.id for model in client(port).models.list()] == ["fake"]
    assert client(port).models.retrieve("fake").id == "fake"
    with pytest.raises(openai.NotFoundError):
        client(port).models.retrieve("other")


def test_a_whole_reply(port):
    reply = client(port).chat.completions.create(model="fake", messages=HI)
    choice = reply.choices[0]
    assert choice.message.content == ANSWER
    assert choice.message.reasoning_content == THOUGHTS
    assert choice.finish_reason == "stop"
    prompt = len(b"user: Hi\n<think>\n")
    generated = len(f"{THOUGHTS}\n</think>\n\n{ANSWER}".encode())
    assert reply.usage.prompt_tokens == prompt
    assert reply.usage.completion_tokens == generated
    assert reply.usage.total_tokens == prompt + generated
    reasoning = reply.usage.completion_tokens_details.reasoning_tokens
    assert reasoning == len(f"{THOUGHTS}\n</think>".encode())


def test_a_streamed_reply(port):
    options = {"stream": True, "stream_options": {"include_usage": True}}
    events = list(client(port).chat.completions.create(model="fake", messages=HI, **options))
    deltas = [event.choices[0].delta for event in events if event.choices]
    assert deltas[0].role == "assistant"
    assert "".join(delta.content or "" for delta in deltas) == ANSWER
    thoughts = [getattr(delta, "reasoning_content", None) or "" for delta in deltas]
    assert "".join(thoughts) == THOUGHTS
    assert len([text for text in thoughts if text]) > 5  # really in pieces
    reasons = [event.choices[0].finish_reason for event in events if event.choices]
    assert reasons[-1] == "stop"
    assert set(reasons[:-1]) == {None}
    assert events[-1].choices == []
    assert events[-1].usage.completion_tokens > 0
    assert len({event.id for event in events}) == 1


def test_reasoning_can_be_switched_off(port):
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    reply = client(port).chat.completions.create(model="fake", messages=HI, extra_body=extra)
    assert reply.choices[0].message.content == ANSWER
    assert not hasattr(reply.choices[0].message, "reasoning_content")
    assert reply.usage.completion_tokens_details.reasoning_tokens == 0


def test_an_earlier_reply_can_be_sent_back(port):
    chat = client(port).chat.completions
    first = chat.create(model="fake", messages=HI).choices[0].message
    messages = [*HI, first, {"role": "user", "content": [{"type": "text", "text": "And?"}]}]
    assert chat.create(model="fake", messages=messages).choices[0].message.content == ANSWER


@pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens"])
def test_a_token_limit(port, name):
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    reply = client(port).chat.completions.create(
        model="fake", messages=HI, extra_body=extra, **{name: 5}
    )
    assert reply.choices[0].message.content == "Hello"
    assert reply.choices[0].finish_reason == "length"
    assert reply.usage.completion_tokens == 5


def test_stop_texts(port):
    for stop, expected in ((" am", "Hello! I"), (["engine", "fake"], "Hello! I am a ")):
        reply = client(port).chat.completions.create(model="fake", messages=HI, stop=stop)
        assert reply.choices[0].message.content == expected
        assert reply.choices[0].finish_reason == "stop"


# --- What reaches the engine ---


def test_sampling_settings(slow):
    engine, port = slow
    engine.may_continue.set()
    chat = client(port).chat.completions
    chat.create(model="fake", messages=HI)
    first = engine.sampling
    assert (first.temperature, first.top_k, first.top_p) == (0.7, 20, 0.95)  # the model's own
    chat.create(model="fake", messages=HI)
    assert engine.sampling.seed != first.seed  # another reply every time
    chat.create(
        model="fake", messages=HI, temperature=0, top_p=0.5, seed=-7, extra_body={"top_k": 0}
    )
    assert engine.sampling == SamplingParams(temperature=0, top_k=0, top_p=0.5, seed=-7)


def test_the_makers_settings_are_the_defaults(tmp_path):
    assert read_defaults(tmp_path) == Defaults(1.0, 0, 1.0)
    text = '{"temperature": 0.6, "top_k": 20, "eos_token_id": 1}'
    (tmp_path / "generation_config.json").write_text(text, encoding="utf-8")
    assert read_defaults(tmp_path) == Defaults(0.6, 20, 1.0)


def test_a_long_prompt_is_added_in_parts(slow):
    engine, port = slow
    engine.may_continue.set()
    messages = [{"role": "user", "content": "x" * 5000}]
    client(port).chat.completions.create(model="fake", messages=messages)
    assert engine.prefills == [2048, 2048, 5000 + len("user: \n<think>\n") - 4096]


# --- One engine, several clients ---


def open_stream(port: int, stream: bool = True) -> socket.socket:
    body = json.dumps({"model": "fake", "messages": HI, "stream": stream})
    connection = socket.create_connection(("127.0.0.1", port))
    head = f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}"
    connection.sendall(f"{head}\r\nContent-Type: application/json\r\n\r\n{body}".encode())
    return connection


@pytest.mark.parametrize("stream", [True, False])
def test_a_client_that_leaves_frees_the_engine(slow, stream):
    engine, port = slow
    if stream:
        connection = open_stream(port)
        assert engine.generating.wait(5)
        connection.recv(100)
        connection.close()
    else:
        with pytest.raises(openai.APITimeoutError):
            client(port, timeout=0.5).chat.completions.create(model="fake", messages=HI)
    assert engine.stopped.wait(5)
    engine.may_continue.set()
    reply = client(port, timeout=5).chat.completions.create(model="fake", messages=HI)
    assert reply.choices[0].message.content == ANSWER


def test_one_runs_one_waits_and_the_next_is_turned_away(slow):
    engine, port = slow
    first = open_stream(port)
    assert engine.generating.wait(5)
    replies = []
    waiting = threading.Thread(
        target=lambda: replies.append(post(port, {"model": "fake", "messages": HI}))
    )
    waiting.start()
    time.sleep(0.5)
    status, body = post(port, {"model": "fake", "messages": HI})
    assert status == 429
    assert body["error"]["code"] == "server_busy"
    # Other requests are still answered.
    assert [model.id for model in client(port).models.list()] == ["fake"]
    assert replies == []
    engine.may_continue.set()
    first.close()
    waiting.join(10)
    assert replies[0][0] == 200


def test_a_client_that_leaves_while_waiting_makes_room(slow):
    engine, port = slow
    first = open_stream(port)
    assert engine.generating.wait(5)
    second = open_stream(port)
    time.sleep(0.5)
    second.close()
    time.sleep(0.7)
    third = open_stream(port)  # takes the place of the second
    third.settimeout(0.5)
    with pytest.raises(TimeoutError):  # it waits, and is not turned away
        third.recv(100)
    first.close()
    third.settimeout(5)
    assert third.recv(100).startswith(b"HTTP/1.1 200")
    third.close()


def test_an_error_in_the_engine_does_not_stop_the_server(slow, caplog):
    engine, port = slow
    engine.may_continue.set()
    engine.fail = True
    status, body = post(port, {"model": "fake", "messages": HI})
    assert status == 500
    assert "out of memory" in body["error"]["message"]
    assert "RuntimeError: out of memory" in caplog.text  # with the place, for the developer
    caplog.clear()
    with pytest.raises(openai.APIError, match="out of memory"):
        list(client(port).chat.completions.create(model="fake", messages=HI, stream=True))
    assert "RuntimeError: out of memory" in caplog.text
    engine.fail = False
    assert post(port, {"model": "fake", "messages": HI})[0] == 200


@pytest.mark.parametrize("stream", [True, False])
def test_the_server_stops_while_requests_run_and_wait(stream, caplog):
    engine = SlowEngine()
    engine.load(None, 100_000)
    chat = Chat(engine, ByteTokenizer(), "fake", 100_000, Defaults())
    with serve(chat) as port:
        connections = [open_stream(port, stream)]
        assert engine.generating.wait(5)
        connections.append(open_stream(port, stream))
        time.sleep(0.5)
    assert engine.stopped.is_set()
    assert "Traceback" not in caplog.text  # it would look like a crash
    for connection in connections:
        connection.close()


def test_connections_that_break_off_do_not_stop_the_server(port):
    """On Windows, Python's usual event loop would stop listening after some of them."""
    for _ in range(1500):
        connection = socket.create_connection(("127.0.0.1", port), 3)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))
        connection.close()  # with these settings, this is not a normal goodbye
    assert [model.id for model in client(port).models.list()] == ["fake"]


# --- Requests that cannot be answered ---


@pytest.mark.parametrize(
    ("change", "param", "message"),
    [
        ({"tools": []}, "tools", "does not support the field 'tools'"),
        ({"response_format": {"type": "json_object"}}, "response_format", "does not support"),
        ({"logprobs": True}, "logprobs", "False"),
        ({"n": 2}, "n", "1"),
        ({"presence_penalty": 0.5}, "presence_penalty", "less than or equal to 0"),
        ({"temperature": 2.5}, "temperature", "less than or equal to 2"),
        ({"temperature": "1"}, "temperature", "number"),
        ({"top_p": 0}, "top_p", "greater than 0"),
        ({"top_k": -1}, "top_k", "greater than or equal to 0"),
        ({"max_tokens": 0}, "max_tokens", "greater than or equal to 1"),
        ({"max_tokens": 1, "max_completion_tokens": 2}, None, "send only one"),
        ({"stop": ["a"] * 5}, None, "at most 4"),
        ({"stop": ""}, None, "empty"),
        ({"stream_options": {"include_usage": True}}, None, "needs stream=true"),
        ({"chat_template_kwargs": {"x": 1}}, "chat_template_kwargs.x", "does not support"),
        ({"stop": 5}, "stop", "valid string"),
        ({"stream": "yes"}, "stream", "stream: Input should be a valid boolean"),
        ({"user": "me"}, "user", "does not support the field 'user'"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]},
            "messages.0.content.0.type",
            "'text'",
        ),
        ({"messages": [{"role": "user", "content": None}]}, "messages.0.content", "valid string"),
        ({"messages": [{"role": "user", "content": "x", "name": "y"}]}, "messages.0.name", "name"),
        ({"messages": []}, "messages", "at least 1"),
        ({"messages": [{"role": "tool", "content": "x"}]}, "messages.0.role", "'system'"),
        ({"messages": [{"role": "user", "content": "x" * 5000}]}, "messages", "the context 5000"),
    ],
)
def test_a_wrong_request_gets_a_clear_error(port, change, param, message):
    status, body = post(port, {"model": "fake", "messages": HI} | change)
    assert status == 400
    assert message in body["error"]["message"]
    assert body["error"]["param"] == param
    assert body["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "change",
    [
        {"messages": [{"role": "user", "content": "x\ud83e"}]},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "\ud83e"}]}]},
        {"model": "\ud83e"},
        {"stop": "\ud83e"},
        {"stop": ["a", "\ud83e"]},
        {"\ud83e": 1},
    ],
)
def test_half_an_emoji_gets_a_clear_error(port, change):
    """JSON allows it, and a client that cuts a text at the wrong place can send it."""
    status, body = post(port, {"model": "fake", "messages": HI} | change)
    assert status == 400
    assert body["error"]["type"] == "invalid_request_error"


def test_an_error_in_the_server_has_the_same_format(slow, monkeypatch):
    engine, port = slow
    engine.may_continue.set()
    monkeypatch.setattr(Chat, "prepare", lambda *_: 1 / 0)
    status, body = post(port, {"model": "fake", "messages": HI})
    assert status == 500
    assert body["error"]["type"] == "server_error"


def test_fields_that_change_nothing_are_accepted(port):
    neutral = {"n": 1, "logprobs": False, "presence_penalty": 0, "frequency_penalty": 0.0}
    assert (
        post(port, {"model": "fake", "messages": HI, "stop": None, "stream": None} | neutral)[0]
        == 200
    )


def test_other_errors(port):
    assert post(port, {"model": "other", "messages": HI})[0] == 404
    status, body = post(port, "{")
    assert status == 400
    assert "not valid JSON" in body["error"]["message"]
    status, body = post(port, {"model": "fake", "messages": HI}, {"Content-Type": "text/plain"})
    assert status == 400
    assert "must be a JSON object" in body["error"]["message"]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", "/v1/embeddings")
    response = connection.getresponse()
    assert response.status == 404
    assert "/v1/embeddings" in json.loads(response.read())["error"]["message"]


def test_a_foreign_website_cannot_use_the_server(port):
    """Its name could point to 127.0.0.1, but the browser still sends that name."""
    body = {"model": "fake", "messages": HI}
    assert post(port, body, {"Host": "example.com"})[0] == 400
    assert post(port, body, {"Host": f"localhost:{port}"})[0] == 200


def test_the_server_listens_only_on_this_computer_by_default(monkeypatch):
    from llm_inference.server import __main__ as main

    seen = {}
    monkeypatch.setattr(main.uvicorn, "run", lambda app, **options: seen.update(options))
    monkeypatch.setattr("sys.argv", ["server", "--backend", "fake"])
    main.main()
    assert seen["host"] == "127.0.0.1"
