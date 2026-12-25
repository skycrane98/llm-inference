"""Reads the GPU's sensors, and describes the computer and the code that a result comes from."""

import ctypes
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import pynvml

from llm_inference.bench.results import Conditions, Machine, Origin, Reading

REPO = Path(__file__).resolve().parents[3]
SAMPLE_SECONDS = 0.05


class GpuMonitor:
    """Records clocks, temperature, power and energy while a `with` block runs.

    One monitor can be used for several blocks. `energy_j` belongs to the last block, and
    `conditions` covers all of them. The driver updates its energy counter only every 0.1 s, so
    a block should take at least 2 s.
    """

    def __init__(self) -> None:
        pynvml.nvmlInit()
        self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._samples: list[tuple[float, float, float, float]] = []
        self.energy_j = 0.0

    def __enter__(self) -> "GpuMonitor":
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._record, daemon=True)
        self._energy_at_start = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._gpu)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        energy = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._gpu)
        self.energy_j = (energy - self._energy_at_start) / 1000  # from millijoules
        self._stop.set()
        self._thread.join()
        if self._error is not None:
            raise RuntimeError("reading the GPU sensors failed") from self._error

    def conditions(self) -> Conditions:
        columns = zip(*self._samples, strict=True)
        return Conditions(*(Reading(sum(c) / len(c), min(c), max(c)) for c in columns))

    def _record(self) -> None:
        try:
            while True:
                self._samples.append(self._sample())
                if self._stop.wait(SAMPLE_SECONDS):
                    return
        except pynvml.NVMLError as error:  # would otherwise disappear with this thread
            self._error = error

    def _sample(self) -> tuple[float, float, float, float]:
        """In the order of the fields of Conditions."""
        return (
            float(pynvml.nvmlDeviceGetClockInfo(self._gpu, pynvml.NVML_CLOCK_GRAPHICS)),
            float(pynvml.nvmlDeviceGetClockInfo(self._gpu, pynvml.NVML_CLOCK_MEM)),
            float(pynvml.nvmlDeviceGetTemperature(self._gpu, pynvml.NVML_TEMPERATURE_GPU)),
            pynvml.nvmlDeviceGetPowerUsage(self._gpu) / 1000,  # from milliwatts
        )


def describe_machine(power_mode: str) -> Machine:
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    cuda = pynvml.nvmlSystemGetCudaDriverVersion_v2()  # 13030 means 13.3
    clock_mhz = pynvml.nvmlDeviceGetMaxClockInfo(gpu, pynvml.NVML_CLOCK_MEM)
    bus_bits = pynvml.nvmlDeviceGetMemoryBusWidth(gpu)
    return Machine(
        gpu=pynvml.nvmlDeviceGetName(gpu),
        driver=pynvml.nvmlSystemGetDriverVersion(),
        cuda=f"{cuda // 1000}.{cuda % 1000 // 10}",
        # The memory transfers data twice per reported clock tick, on every line of the bus.
        theoretical_gb_per_s=clock_mhz * 1e6 * 2 * bus_bits / 8 / 1e9,
        power_limit_w=pynvml.nvmlDeviceGetEnforcedPowerLimit(gpu) / 1000,
        power_mode=power_mode,
        ac_power=_on_ac_power(),
    )


def describe_origin(task: str) -> Origin:
    # Untracked files do not count: the result files of earlier runs are untracked at first.
    changes = _git("status", "--porcelain", "--untracked-files=no")
    return Origin(
        task=task,
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=changes != "",
    )


def gpu_is_locked() -> bool:
    """True if someone holds the lock of tools/gpu_lock.py."""
    git_folder = _git("rev-parse", "--path-format=absolute", "--git-common-dir")
    return (Path(git_folder) / "gpu.lock").exists()


def _git(*args: str) -> str:
    command = ["git", *args]
    return subprocess.run(
        command, cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


class _PowerStatus(ctypes.Structure):
    """SYSTEM_POWER_STATUS of the Windows API. Only the first field is used."""

    _fields_ = (
        ("ac_line", ctypes.c_ubyte),  # 1 = plugged in, 0 = battery, 255 = unknown
        ("battery_flag", ctypes.c_ubyte),
        ("battery_percent", ctypes.c_ubyte),
        ("system_status", ctypes.c_ubyte),
        ("battery_seconds", ctypes.c_ulong),
        ("battery_full_seconds", ctypes.c_ulong),
    )


def _on_ac_power() -> bool:
    status = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise OSError("Windows did not report the power status")
    return status.ac_line == 1
