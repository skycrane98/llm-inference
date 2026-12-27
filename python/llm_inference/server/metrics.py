"""Numbers about all requests since the start, in the text format of the program Prometheus.

https://prometheus.io/docs/instrumenting/exposition_formats/
"""

import threading
from collections.abc import Mapping

from llm_inference.energy.meter import EnergyMeter, Phase, Usage

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
OUTCOMES = ("stop", "length", "cancelled", "error")
_PHASES = ("prompt", "generation")
_BUCKETS = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)  # seconds


class _Histogram:
    """Counts how many values were at most as large as each limit."""

    def __init__(self) -> None:
        self._counts = [0] * len(_BUCKETS)
        self._count = 0
        self._sum = 0.0

    def add(self, value: float) -> None:
        for i, limit in enumerate(_BUCKETS):
            self._counts[i] += value <= limit
        self._count += 1
        self._sum += value

    def lines(self, name: str) -> list[str]:
        limits = zip(_BUCKETS, self._counts, strict=True)
        return [
            *(f'{name}_bucket{{le="{limit}"}} {count}' for limit, count in limits),
            f'{name}_bucket{{le="+Inf"}} {self._count}',
            f"{name}_sum {self._sum}",
            f"{name}_count {self._count}",
        ]


class Metrics:
    """The engine's thread adds requests while the web server's thread reads the text."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests = dict.fromkeys(OUTCOMES, 0)
        self._tokens = dict.fromkeys(_PHASES, 0)
        self._seconds = dict.fromkeys(_PHASES, 0.0)
        self._joules = dict.fromkeys(_PHASES, 0.0)
        self._above_idle_joules = dict.fromkeys(_PHASES, 0.0)
        self._last_speed: dict[str, float] = {}
        self._first_token = _Histogram()
        self._duration = _Histogram()

    def add(
        self,
        outcome: str,
        prompt_tokens: int,
        generated_tokens: int,
        usage: Usage,
        first_token_seconds: float | None,
        total_seconds: float,
    ) -> None:
        """Every request that reached the engine, also if it did not finish."""
        with self._lock:
            self._requests[outcome] += 1
            self._add_phase("prompt", prompt_tokens, usage.prompt)
            self._add_phase("generation", generated_tokens, usage.generation)
            if first_token_seconds is not None:
                self._first_token.add(first_token_seconds)
            self._duration.add(total_seconds)

    def _add_phase(self, name: str, tokens: int, phase: Phase) -> None:
        self._tokens[name] += tokens
        self._seconds[name] += phase.seconds
        self._joules[name] += phase.joules or 0.0
        self._above_idle_joules[name] += phase.above_idle_joules or 0.0
        if tokens and phase.seconds:
            self._last_speed[name] = tokens / phase.seconds

    def text(self, meter: EnergyMeter) -> str:
        """Without a GPU, everything about energy and the GPU is left out: 0 would be wrong."""
        gpu, idle_watts = meter.gpu, meter.idle_watts
        lines: list[str] = []

        def family(name: str, kind: str, explanation: str, content: list[str]) -> None:
            lines.extend((f"# HELP {name} {explanation}", f"# TYPE {name} {kind}", *content))

        def numbers(name: str, kind: str, explanation: str, label: str, values: Mapping) -> None:
            content = [f'{name}{{{label}="{key}"}} {value}' for key, value in values.items()]
            family(name, kind, explanation, content)

        def gauge(name: str, explanation: str, value: float | None) -> None:
            if value is not None:
                family(name, "gauge", explanation, [f"{name} {value}"])

        with self._lock:
            text = "Requests that reached the engine, by how they ended."
            numbers("llm_requests_total", "counter", text, "outcome", self._requests)
            text = "Tokens that the engine processed."
            numbers("llm_tokens_total", "counter", text, "phase", self._tokens)
            text = "Time that the engine worked."
            numbers("llm_seconds_total", "counter", text, "phase", self._seconds)
            text = "Speed of each phase when it last ran."
            numbers("llm_last_tokens_per_second", "gauge", text, "phase", self._last_speed)
            name = "llm_time_to_first_token_seconds"
            text = "From the arrival of a request to its first token, with waiting."
            family(name, "histogram", text, self._first_token.lines(name))
            name = "llm_request_seconds"
            text = "From the arrival of a request to its end, with waiting."
            family(name, "histogram", text, self._duration.lines(name))
            if meter.has_energy:
                text = "Energy that the GPU used during requests."
                numbers("llm_energy_joules_total", "counter", text, "phase", self._joules)
            if meter.has_energy and idle_watts is not None:
                name = "llm_above_idle_energy_joules_total"
                text = "The same without the energy that an idle GPU would have used."
                numbers(name, "counter", text, "phase", self._above_idle_joules)

        if gpu is None:
            return "\n".join(lines) + "\n"
        gauge(
            "llm_gpu_idle_power_watts", "Power of the idle GPU, measured at the start.", idle_watts
        )
        gauge("llm_gpu_power_watts", "Power of the GPU now, about 0.5 s late.", gpu.power_watts())
        text = "Temperature of the GPU now."
        gauge("llm_gpu_temperature_celsius", text, gpu.temperature_celsius())
        if memory := gpu.memory_bytes():
            text = "GPU memory in use now, by all programs."
            gauge("llm_gpu_memory_used_bytes", text, memory[0])
            gauge("llm_gpu_memory_total_bytes", "Size of the GPU memory.", memory[1])
        return "\n".join(lines) + "\n"
