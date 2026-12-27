"""Tests the measurement of a request's time and energy."""

import threading
import time

import pynvml
import pytest

from llm_inference.energy import gpu as gpu_module
from llm_inference.energy import meter as meter_module
from llm_inference.energy.gpu import NvmlGpu, measure_idle_watts, open_gpu
from llm_inference.energy.meter import EnergyMeter, Phase


class FakeGpu:
    """Uses 100 W during the prompt and 200 W while generating, in seconds that the test sets."""

    def __init__(self) -> None:
        self.now = 0.0
        self.joules: float | None = 5000.0
        self.watts: list[float | None] = [9.0]

    def work(self, seconds: float, watts: float) -> None:
        self.now += seconds
        if self.joules is not None:
            self.joules += seconds * watts

    def energy_joules(self) -> float | None:
        return self.joules

    def power_watts(self) -> float | None:
        return self.watts.pop(0) if len(self.watts) > 1 else self.watts[0]

    def temperature_celsius(self) -> float | None:
        return 50

    def memory_bytes(self) -> tuple[int, int] | None:
        return 16, 24


@pytest.fixture
def gpu(monkeypatch):
    gpu = FakeGpu()
    monkeypatch.setattr(meter_module, "perf_counter", lambda: gpu.now)
    return gpu


def test_both_phases_are_measured(gpu):
    measurement = EnergyMeter(gpu, idle_watts=10).start()
    gpu.work(2, 100)
    measurement.prompt_done()
    gpu.work(3, 200)
    usage = measurement.stop()
    assert usage.prompt == Phase(2, 200, 180)
    assert usage.generation == Phase(3, 600, 570)
    gpu.work(1, 200)
    assert measurement.stop() is usage  # the first call has ended it


def test_a_request_that_ends_during_the_prompt(gpu):
    measurement = EnergyMeter(gpu, idle_watts=10).start()
    gpu.work(2, 100)
    usage = measurement.stop()
    assert usage.prompt == Phase(2, 200, 180)
    assert usage.generation == Phase(0, None, None)


def test_energy_above_idle_is_never_negative(gpu):
    """The counter is a little late, so a very short phase can seem to need nothing."""
    measurement = EnergyMeter(gpu, idle_watts=10).start()
    gpu.work(0.05, 0)
    assert measurement.stop().prompt.above_idle_joules == 0


def test_without_a_gpu_only_the_time_is_measured():
    measurement = EnergyMeter().start()
    measurement.prompt_done()
    usage = measurement.stop()
    assert usage.prompt.seconds >= 0
    assert usage.prompt.joules is usage.generation.joules is None


def test_a_counter_that_fails_in_the_middle(gpu):
    measurement = EnergyMeter(gpu, idle_watts=10).start()
    gpu.work(2, 100)
    gpu.joules = None
    measurement.prompt_done()
    gpu.work(3, 200)
    usage = measurement.stop()
    assert usage.prompt == Phase(2, None, None)
    assert usage.generation == Phase(3, None, None)


def test_a_counter_that_goes_backwards_is_not_used(gpu):
    """For example, because the driver was started again."""
    measurement = EnergyMeter(gpu, idle_watts=10).start()
    gpu.work(2, 100)
    gpu.joules = 5
    assert measurement.stop().prompt == Phase(2, None, None)


def test_the_idle_power_is_the_lowest_reading(monkeypatch):
    gpu = FakeGpu()
    gpu.watts = [30.0, None, 8.0, 9.0]
    monkeypatch.setattr(gpu_module.time, "monotonic", lambda: gpu.now)
    monkeypatch.setattr(gpu_module.time, "sleep", lambda seconds: gpu.work(seconds, 0))
    assert measure_idle_watts(gpu, seconds=0.5) == 8.0
    gpu.watts = [None]
    assert measure_idle_watts(gpu, seconds=0) is None


def test_a_computer_without_nvml(monkeypatch):
    def missing() -> None:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)

    monkeypatch.setattr(pynvml, "nvmlInit", missing)
    assert open_gpu() is None


def test_a_gpu_without_some_sensors(monkeypatch):
    def unsupported(*_: object) -> None:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)

    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda _: None)
    for name in ("TotalEnergyConsumption", "PowerUsage", "Temperature", "MemoryInfo"):
        monkeypatch.setattr(pynvml, f"nvmlDeviceGet{name}", unsupported)
    gpu = NvmlGpu()
    values = (gpu.energy_joules(), gpu.power_watts(), gpu.temperature_celsius(), gpu.memory_bytes())
    assert values == (None, None, None, None)


@pytest.mark.gpu
def test_the_counter_agrees_with_the_power_sensor():
    """While the GPU works steadily. Then the sensor's delay does not matter."""
    from llm_inference import _native

    size = 2**32
    seconds_per_pass = _native.read_seconds(size, 100) / 100
    work = threading.Thread(target=_native.read_seconds, args=(size, int(6 / seconds_per_pass)))
    work.start()
    time.sleep(1.5)
    gpu, watts = open_gpu(), []
    measurement = EnergyMeter(gpu).start()
    for _ in range(60):
        watts.append(gpu.power_watts())
        time.sleep(0.05)
    phase = measurement.stop().prompt
    work.join()
    by_sensor = sum(watts) / len(watts) * phase.seconds
    print(f"\ncounter {phase.joules:.0f} J, sensor {by_sensor:.0f} J, limit 10%")
    assert phase.joules == pytest.approx(by_sensor, rel=0.1)
