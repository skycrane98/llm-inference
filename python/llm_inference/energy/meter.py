"""Measures the time and the energy of the two phases of a request: the prompt and generating."""

from dataclasses import dataclass
from time import perf_counter

from llm_inference.energy.gpu import Gpu


@dataclass(frozen=True)
class Phase:
    seconds: float = 0.0
    joules: float | None = None  # None: not measured
    above_idle_joules: float | None = None  # without what the GPU uses even if it does nothing


@dataclass(frozen=True)
class Usage:
    prompt: Phase
    generation: Phase


class EnergyMeter:
    """One request at a time. Without a GPU, it measures only the time."""

    def __init__(self, gpu: Gpu | None = None, idle_watts: float | None = None) -> None:
        self.gpu = gpu
        self.idle_watts = idle_watts
        # Not every GPU has the counter.
        self.has_energy = gpu is not None and gpu.energy_joules() is not None

    def start(self) -> "Measurement":
        return Measurement(self)


class Measurement:
    """Starts immediately, with the prompt."""

    def __init__(self, meter: EnergyMeter) -> None:
        self._meter = meter
        self._usage: Usage | None = None
        self._prompt: Phase | None = None
        self._last = self._read()

    def prompt_done(self) -> None:
        self._prompt = self._phase()

    def stop(self) -> Usage:
        """The first call ends the measurement. Later calls return the same result."""
        if self._usage is None:
            # If the request ended during the prompt, nothing was generated.
            if self._prompt is None:
                self._usage = Usage(self._phase(), Phase())
            else:
                self._usage = Usage(self._prompt, self._phase())
        return self._usage

    def _phase(self) -> Phase:
        """From the last reading until now."""
        (start, joules_before), (end, joules_after) = self._last, self._read()
        self._last = end, joules_after
        seconds = end - start
        # The counter only grows, except if the driver was started again.
        if joules_before is None or joules_after is None or joules_after < joules_before:
            return Phase(seconds)
        joules = joules_after - joules_before
        if self._meter.idle_watts is None:
            return Phase(seconds, joules)
        return Phase(seconds, joules, max(joules - self._meter.idle_watts * seconds, 0.0))

    def _read(self) -> tuple[float, float | None]:
        gpu = self._meter.gpu
        return perf_counter(), None if gpu is None else gpu.energy_joules()
