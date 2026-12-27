"""Reads the GPU's sensors through NVIDIA's driver library NVML.

Every method returns None if the driver does not have the value. So a computer without NVML, or with
a GPU that lacks a sensor, loses only these numbers.
"""

import time
from collections.abc import Callable
from typing import Any, Protocol

import pynvml


class Gpu(Protocol):
    """What the server needs. Tests use a fake one."""

    def energy_joules(self) -> float | None:
        """A counter that only grows. Read it only right before, during or right after GPU work.

        The driver updates it every 0.1 s. Each read while the GPU is idle adds about 10 J that the
        GPU did not use. That is why it cannot measure the idle power.
        """

    def power_watts(self) -> float | None:
        """Changes only about every 0.5 s, and late. Good for the idle power, not for a request."""

    def temperature_celsius(self) -> float | None: ...

    def memory_bytes(self) -> tuple[int, int] | None:
        """Used and total."""


class NvmlGpu:
    """The first GPU. All programs that use it are included in its numbers."""

    def __init__(self) -> None:
        """Raises NVMLError if there is no NVML."""
        pynvml.nvmlInit()
        self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def energy_joules(self) -> float | None:
        millijoules = self._read(pynvml.nvmlDeviceGetTotalEnergyConsumption)
        return None if millijoules is None else millijoules / 1000

    def power_watts(self) -> float | None:
        milliwatts = self._read(pynvml.nvmlDeviceGetPowerUsage)
        return None if milliwatts is None else milliwatts / 1000

    def temperature_celsius(self) -> float | None:
        return self._read(pynvml.nvmlDeviceGetTemperature, pynvml.NVML_TEMPERATURE_GPU)

    def memory_bytes(self) -> tuple[int, int] | None:
        memory = self._read(pynvml.nvmlDeviceGetMemoryInfo)
        return None if memory is None else (memory.used, memory.total)

    def _read(self, function: Callable[..., Any], *arguments: Any) -> Any:
        try:
            return function(self._gpu, *arguments)
        except pynvml.NVMLError:
            return None


def open_gpu() -> Gpu | None:
    """None if NVML is not available."""
    try:
        return NvmlGpu()
    except pynvml.NVMLError:
        return None


def measure_idle_watts(gpu: Gpu, seconds: float = 2.0) -> float | None:
    """The lowest power in this time. Call it before a model is loaded, while the GPU does nothing.

    A loaded model does not change the idle power, but the GPU needs about 6 s to calm down again.
    """
    end = time.monotonic() + seconds
    readings = []
    while True:
        readings.append(gpu.power_watts())
        if time.monotonic() >= end:
            return min((watts for watts in readings if watts is not None), default=None)
        time.sleep(0.1)
