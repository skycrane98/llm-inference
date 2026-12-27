"""Tests the energy of a reply and the page /metrics."""

import http.client
import re

import pytest
from test_server import ANSWER, HI, SlowEngine, client, open_stream, post, serve

from llm_inference.energy.meter import EnergyMeter, Phase, Usage
from llm_inference.server.backends import ByteTokenizer, FakeChatEngine
from llm_inference.server.chat import Chat, Defaults
from llm_inference.server.metrics import Metrics


class FakeGpu:
    """Every look at the counter costs 100 J. So each phase of a request has 100 J."""

    def __init__(self) -> None:
        self.joules = 0.0

    def energy_joules(self) -> float:
        self.joules += 100
        return self.joules

    def power_watts(self) -> float:
        return 20.5

    def temperature_celsius(self) -> float:
        return 50

    def memory_bytes(self) -> tuple[int, int]:
        return 16, 24


def chat(engine=None, meter=None) -> Chat:
    engine = engine or FakeChatEngine()
    engine.load(None, 100_000)
    return Chat(engine, ByteTokenizer(), "fake", 100_000, Defaults(), meter)


@pytest.fixture
def port():
    with serve(chat(meter=EnergyMeter(FakeGpu(), idle_watts=0.0))) as port:
        yield port


def read_metrics(port: int) -> dict[str, float]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", "/metrics")
    response = connection.getresponse()
    assert response.status == 200
    assert response.headers["Content-Type"].startswith("text/plain; version=0.0.4")
    return parse(response.read().decode())


def parse(text: str) -> dict[str, float]:
    """Checks the format on the way: each name is explained once, before its values."""
    values, families = {}, []
    assert text.endswith("\n")
    for line in text.splitlines():
        if line.startswith("# HELP "):
            families.append(line.split()[2])
        elif line.startswith("# TYPE "):
            assert line.split()[2] == families[-1]
            assert line.split()[3] in ("counter", "gauge", "histogram")
        else:
            assert re.fullmatch(r'[a-z_]+(\{[a-z]+="[^"]+"\})? [0-9.e+-]+', line), line
            assert line.startswith(families[-1])
            name, value = line.rsplit(" ", 1)
            assert name not in values
            values[name] = float(value)
    assert len(families) == len(set(families))
    return values


def test_a_reply_has_its_energy(port):
    reply = client(port).chat.completions.create(model="fake", messages=HI, max_tokens=8)
    assert reply.energy == {
        "prompt_joules": 100,
        "generation_joules": 100,
        "total_joules": 200,
        "above_idle_joules": 200,
        "joules_per_token": 25,
    }


@pytest.mark.parametrize("include_usage", [True, False])
def test_the_last_event_of_a_stream_has_the_energy(port, include_usage):
    options = {"stream_options": {"include_usage": True}} if include_usage else {}
    stream = client(port).chat.completions.create(
        model="fake", messages=HI, max_tokens=8, stream=True, **options
    )
    *others, last = list(stream)
    assert last.energy["joules_per_token"] == 25
    assert not any(hasattr(event, "energy") for event in others)


def test_without_nvml_everything_else_works():
    with serve(chat()) as port:
        reply = client(port).chat.completions.create(model="fake", messages=HI)
        assert reply.choices[0].message.content == ANSWER
        assert not hasattr(reply, "energy")
        list(client(port).chat.completions.create(model="fake", messages=HI, stream=True))
        metrics = read_metrics(port)
    assert metrics['llm_requests_total{outcome="stop"}'] == 2
    assert not [name for name in metrics if "joules" in name or "gpu" in name]


def test_a_gpu_without_a_counter_shows_no_energy():
    """0 joules would be wrong. Everything else about the GPU is still there."""
    gpu = FakeGpu()
    gpu.energy_joules = lambda: None
    with serve(chat(meter=EnergyMeter(gpu, idle_watts=8.0))) as port:
        reply = client(port).chat.completions.create(model="fake", messages=HI)
        metrics = read_metrics(port)
    assert not hasattr(reply, "energy")
    assert not [name for name in metrics if "joules" in name]
    assert metrics["llm_gpu_power_watts"] == 20.5


def test_metrics_before_and_after_a_request(port):
    before = read_metrics(port)
    assert before['llm_requests_total{outcome="length"}'] == 0
    assert before["llm_gpu_power_watts"] == 20.5
    assert before["llm_gpu_temperature_celsius"] == 50
    assert before["llm_gpu_memory_used_bytes"] == 16
    assert before["llm_gpu_memory_total_bytes"] == 24
    assert before["llm_gpu_idle_power_watts"] == 0
    usage = client(port).chat.completions.create(model="fake", messages=HI, max_tokens=8).usage
    after = read_metrics(port)
    assert after['llm_requests_total{outcome="length"}'] == 1
    assert after['llm_tokens_total{phase="prompt"}'] == usage.prompt_tokens
    assert after['llm_tokens_total{phase="generation"}'] == 8
    assert after['llm_energy_joules_total{phase="prompt"}'] == 100
    assert after['llm_energy_joules_total{phase="generation"}'] == 100
    assert after['llm_above_idle_energy_joules_total{phase="generation"}'] == 100
    assert after['llm_last_tokens_per_second{phase="generation"}'] > 0
    assert after["llm_time_to_first_token_seconds_count"] == 1
    assert after['llm_request_seconds_bucket{le="+Inf"}'] == 1


def test_requests_that_do_not_finish_count_too():
    engine = SlowEngine()
    with serve(chat(engine, EnergyMeter(FakeGpu(), idle_watts=0.0))) as port:
        connection = open_stream(port)
        assert engine.generating.wait(5)
        connection.recv(100)
        connection.close()
        assert engine.stopped.wait(5)
        engine.fail = True
        assert post(port, {"model": "fake", "messages": HI})[0] == 500
        assert post(port, {"model": "other", "messages": HI})[0] == 404
        metrics = read_metrics(port)
        engine.may_continue.set()
    outcomes = {name: n for name, n in metrics.items() if name.startswith("llm_requests_total")}
    assert outcomes == {
        'llm_requests_total{outcome="stop"}': 0,
        'llm_requests_total{outcome="length"}': 0,
        'llm_requests_total{outcome="cancelled"}': 1,
        'llm_requests_total{outcome="error"}': 1,
    }
    assert metrics['llm_tokens_total{phase="generation"}'] > 0
    assert metrics['llm_energy_joules_total{phase="generation"}'] == 200


def test_the_limits_of_a_histogram_add_up():
    metrics = Metrics()
    usage = Usage(Phase(1.0), Phase(1.0))
    for seconds in (0.1, 0.2, 4.0, 1000.0):
        metrics.add("stop", 1, 1, usage, seconds, seconds)
    values = parse(metrics.text(EnergyMeter()))
    name = "llm_time_to_first_token_seconds"
    limits = {"0.1": 1, "0.25": 2, "2.5": 2, "5": 3, "300": 3, "+Inf": 4}
    assert {limit: values[f'{name}_bucket{{le="{limit}"}}'] for limit in limits} == limits
    assert values[f"{name}_sum"] == pytest.approx(1004.3)


def test_no_reading_of_the_counter_for_the_page():
    """Reading it while the GPU is idle would make it wrong."""
    gpu = FakeGpu()
    with serve(chat(meter=EnergyMeter(gpu, idle_watts=0.0))) as port:
        before = gpu.joules
        read_metrics(port)
    assert gpu.joules == before


def test_the_example_shows_the_energy(port, monkeypatch, capsys):
    from llm_inference.server import example

    url = f"http://127.0.0.1:{port}/v1"
    monkeypatch.setattr("sys.argv", ["example", "Hi", "--url", url])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **_: None, raising=False)
    example.main()
    assert "total_joules: 200.0" in capsys.readouterr().out
