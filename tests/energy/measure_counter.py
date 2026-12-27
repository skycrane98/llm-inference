"""Shows how far the energy of a request can be trusted. Takes about a minute.

    uv run python tests/energy/measure_counter.py

It compares two methods: the GPU's energy counter, which the server uses, and the GPU's power sensor
multiplied by the time. It also shows how often the counter changes, and what happens if it is read
while the GPU is idle.
"""

import argparse
import itertools
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import pynvml

from llm_inference.api import SamplingParams
from llm_inference.bench.machine import gpu_is_locked
from llm_inference.cuda import CudaEngine
from llm_inference.energy.gpu import NvmlGpu, measure_idle_watts
from llm_inference.energy.meter import EnergyMeter
from llm_inference.reference.golden import MODEL

# Seconds. Chosen in a trial with values from 0 to 0.55: with this one, both methods agreed best.
SENSOR_DELAY = 0.45
# Prompt tokens and generated tokens.
REQUESTS = [(30, 20)] * 3 + [(100, 60)] * 3 + [(100, 150)] * 3 + [(4096, 30)] * 2 + [(100, 400)]


class PowerRecord:
    """The power sensor in another thread, and the energy that follows from it."""

    def __init__(self) -> None:
        self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._samples: list[tuple[float, float]] = []
        threading.Thread(target=self._record, daemon=True).start()

    def _record(self) -> None:
        field = [pynvml.NVML_FI_DEV_POWER_INSTANT]  # unlike the usual reading, not an average
        while True:
            milliwatts = pynvml.nvmlDeviceGetFieldValues(self._gpu, field)[0].value.uiVal
            self._samples.append((time.perf_counter(), milliwatts / 1000))
            time.sleep(0.02)

    def joules(self, start: float, end: float) -> float:
        total = 0.0
        for (t0, w0), (t1, w1) in itertools.pairwise(self._samples):
            total += max(min(t1, end) - max(t0, start), 0) * (w0 + w1) / 2
        return total


def idle_watts_by_counter(gpu: NvmlGpu, seconds: float, reads: int) -> float:
    """With this many reads, at regular times."""
    start, before = time.perf_counter(), gpu.energy_joules()
    for _ in range(reads - 1):
        time.sleep(seconds / (reads - 1))
        after = gpu.energy_joules()
    return (after - before) / (time.perf_counter() - start)


def update_interval(gpu: NvmlGpu, seconds: float) -> float:
    changes, old, end = [], None, time.perf_counter() + seconds
    while time.perf_counter() < end:
        if (value := gpu.energy_joules()) != old:
            changes.append(time.perf_counter())
            old = value
    return statistics.median(b - a for a, b in itertools.pairwise(changes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if not gpu_is_locked():
        sys.exit("Take the GPU lock first: uv run python tools/gpu_lock.py acquire --task 22")

    gpu = NvmlGpu()
    idle = measure_idle_watts(gpu)
    print(f"Idle GPU: {idle:.1f} W by the power sensor. By the counter, over 3 seconds:")
    for reads in (2, 13, 100):
        print(f"  read {reads:3} times: {idle_watts_by_counter(gpu, 3, reads):6.1f} W")

    engine = CudaEngine()
    engine.load(Path(os.environ["ENGINE_MODELS_DIR"]) / args.model, max_context=8192)
    prompt = [(i * 7919) % 50000 + 100 for i in range(4096)]  # the text does not matter
    sampling = SamplingParams(ignore_stop_tokens=True)
    record, meter, rows = PowerRecord(), EnergyMeter(gpu, idle), []

    def request(prompt_tokens: int, generated: int) -> None:
        engine.reset()
        start, measurement = time.perf_counter(), meter.start()
        engine.prefill(prompt[:prompt_tokens])
        measurement.prompt_done()
        engine.decode(generated, sampling, lambda _: True)
        rows.append((prompt_tokens, generated, start, measurement.stop()))

    request(100, 60)  # warm-up
    rows.clear()
    for prompt_tokens, generated in REQUESTS:
        time.sleep(1.5)
        request(prompt_tokens, generated)
    time.sleep(1)  # the sensor is late

    print("Requests:  prompt  generated  seconds  counter    sensor  difference  counter's power")
    for prompt_tokens, generated, start, usage in rows:
        seconds = usage.prompt.seconds + usage.generation.seconds
        counter = usage.prompt.joules + usage.generation.joules
        sensor = record.joules(start + SENSOR_DELAY, start + seconds + SENSOR_DELAY)
        print(
            f"{prompt_tokens:17} {generated:10} {seconds:8.2f} {counter:6.0f} J {sensor:7.0f} J "
            f"{counter / sensor - 1:+11.1%} {counter / seconds:14.0f} W"
        )

    work = threading.Thread(target=request, args=(100, 200))
    work.start()
    time.sleep(1)
    print(f"The counter changes every {update_interval(gpu, 2) * 1000:.0f} ms")
    work.join()


if __name__ == "__main__":
    main()
