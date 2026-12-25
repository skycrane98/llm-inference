"""The format of the result files, and the rules that a file must follow to be accepted.

The rules run whenever a result is created or read, so a wrong file cannot reach a chart.
"""

import dataclasses
import json
import math
import types
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Union, get_args, get_origin, get_type_hints

SCHEMA_VERSION = 1
MIN_RUNS = 5


@dataclass(frozen=True)
class Summary:
    """The middle value and the spread of several runs."""

    median: float
    min: float
    max: float

    @classmethod
    def of(cls, values: Sequence[float]) -> "Summary":
        return cls(median(values), min(values), max(values))


@dataclass(frozen=True)
class Reading:
    """One GPU sensor over all measured runs."""

    mean: float
    min: float
    max: float


@dataclass(frozen=True)
class Conditions:
    """The state of the GPU during the measured runs, without the warm-up."""

    gpu_clock_mhz: Reading
    memory_clock_mhz: Reading
    temperature_c: Reading
    power_w: Reading


@dataclass(frozen=True)
class Origin:
    """Which step the result belongs to, and when it was measured."""

    task: str  # number of the step, for example "02"
    time: str  # ISO 8601 with time zone

    @classmethod
    def now(cls, task: str) -> "Origin":
        return cls(task, datetime.now().astimezone().isoformat(timespec="seconds"))


@dataclass(frozen=True)
class Machine:
    gpu: str
    driver: str
    cuda: str
    theoretical_gb_per_s: float  # memory bandwidth from clock and bus width
    power_limit_w: float  # at the start; laptops change it on their own
    power_mode: str  # as entered by the user: Windows cannot report the maker's own modes
    ac_power: bool

    def __post_init__(self) -> None:
        _require(self.ac_power, "results on battery are not valid: plug the laptop in")
        _require(self.power_mode.strip() != "", "power_mode must not be empty")
        _require_positive(self, "theoretical_gb_per_s", "power_limit_w")


@dataclass(frozen=True)
class BandwidthRun:
    seconds: float
    gb_per_s: float
    energy_j: float


@dataclass(frozen=True)
class BandwidthTest:
    buffer_bytes: int
    bytes_moved: int  # in one run; a copy counts twice, because it reads and writes
    runs: tuple[BandwidthRun, ...]
    gb_per_s: Summary
    conditions: Conditions

    def __post_init__(self) -> None:
        _require_runs(self.runs)
        for run in self.runs:
            _require_positive(run, "seconds", "gb_per_s", "energy_j")
            _require_equal("gb_per_s", run.gb_per_s, self.bytes_moved / run.seconds / 1e9)
        _require_equal("summary", self.gb_per_s, Summary.of([r.gb_per_s for r in self.runs]))


@dataclass(frozen=True)
class BandwidthResult:
    origin: Origin
    machine: Machine
    read: BandwidthTest
    copy: BandwidthTest
    kind: str = "bandwidth"
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_header(self, "bandwidth")
        for test in (self.read, self.copy):
            _require_below_ceiling(test.gb_per_s.max, self.machine)


@dataclass(frozen=True)
class Workload:
    backend: str
    kernel_variant: str | None  # None: the backend has only one
    model: str
    model_revision: str | None  # None: unknown, or no real model
    weight_format: str
    prompt_set: str
    prompt_tokens: int
    generated_tokens: int
    context_tokens: int  # room that was reserved
    temperature: float

    def __post_init__(self) -> None:
        _require_positive(self, "prompt_tokens", "generated_tokens", "context_tokens")


@dataclass(frozen=True)
class EngineRun:
    prompt_tokens_per_s: float
    decode_tokens_per_s: float
    first_token_s: float  # from the start of the prompt to the first generated token
    energy_j: float


@dataclass(frozen=True)
class BandwidthUse:
    """How much of the memory bandwidth the decode speed (median) needs. Values from 0 to 1."""

    bytes_per_token: float
    measured_gb_per_s: float  # read speed from the newest bandwidth result
    of_measured: float
    of_theoretical: float


@dataclass(frozen=True)
class EngineResult:
    origin: Origin
    machine: Machine
    workload: Workload
    runs: tuple[EngineRun, ...]
    prompt_tokens_per_s: Summary
    decode_tokens_per_s: Summary
    first_token_s: Summary
    joules_per_token: Summary  # whole request, including the prompt, per generated token
    bandwidth_use: BandwidthUse | None  # None: bytes per token are not known
    conditions: Conditions
    kind: str = "engine"
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_header(self, "engine")
        _require_runs(self.runs)
        for run in self.runs:
            _require_positive(run, "prompt_tokens_per_s", "decode_tokens_per_s", "first_token_s")
        for name, summary in summarize(self.runs, self.workload.generated_tokens).items():
            _require_equal(name, getattr(self, name), summary)
        if self.bandwidth_use is not None:
            use = self.bandwidth_use
            _require_positive(use, "bytes_per_token", "measured_gb_per_s")
            gb_per_s = use.bytes_per_token * self.decode_tokens_per_s.median / 1e9
            _require_equal("of_measured", use.of_measured, gb_per_s / use.measured_gb_per_s)
            _require_equal(
                "of_theoretical", use.of_theoretical, gb_per_s / self.machine.theoretical_gb_per_s
            )
            _require_below_ceiling(gb_per_s, self.machine)


def summarize(runs: Sequence[EngineRun], generated_tokens: int) -> dict[str, Summary]:
    """The summary fields of an EngineResult."""
    return {
        "prompt_tokens_per_s": Summary.of([run.prompt_tokens_per_s for run in runs]),
        "decode_tokens_per_s": Summary.of([run.decode_tokens_per_s for run in runs]),
        "first_token_s": Summary.of([run.first_token_s for run in runs]),
        "joules_per_token": Summary.of([run.energy_j / generated_tokens for run in runs]),
    }


Result = BandwidthResult | EngineResult


def save(result: Result, path: Path) -> None:
    """Write a result. An existing file is never replaced."""
    text = json.dumps(dataclasses.asdict(result), indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(text + "\n")


def load(path: Path) -> Result:
    """Read a result. Raises ValueError, naming the file, if it breaks any rule."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        kinds = {"bandwidth": BandwidthResult, "engine": EngineResult}
        kind = raw.get("kind") if isinstance(raw, dict) else None
        _require(kind in kinds, f"kind must be one of {', '.join(kinds)}")
        return _parse(kinds[kind], raw, "result")
    except ValueError as error:  # includes broken JSON
        raise ValueError(f"{path.name}: {error}") from error


def load_all(folder: Path) -> list[Result]:
    """Read every result in a folder, oldest first."""
    results = [load(path) for path in sorted(folder.glob("*.json"))]
    return sorted(results, key=lambda result: _parse_time(result.origin.time))


def _parse(expected: Any, value: Any, where: str) -> Any:
    """Convert JSON data to `expected`. Rejects missing, unknown and wrongly typed fields."""
    if get_origin(expected) in (Union, types.UnionType):  # only used here as "X | None"
        if value is None:
            return None
        expected = next(option for option in get_args(expected) if option is not type(None))
    if get_origin(expected) is tuple:
        _require(isinstance(value, list), f"{where} must be a list")
        item_type = get_args(expected)[0]
        return tuple(_parse(item_type, item, f"{where}[{i}]") for i, item in enumerate(value))
    if dataclasses.is_dataclass(expected):
        _require(isinstance(value, dict), f"{where} must be an object")
        hints = get_type_hints(expected)
        _require(
            value.keys() == hints.keys(),
            f"{where} has missing or unknown fields: {sorted(value.keys() ^ hints.keys())}",
        )
        return expected(**{k: _parse(hints[k], v, f"{where}.{k}") for k, v in value.items()})
    if expected is float and type(value) is int:
        value = float(value)
    # type() and not isinstance(): in Python, True also counts as an int.
    _require(type(value) is expected, f"{where} must be of type {expected.__name__}")
    _require(expected is not float or math.isfinite(value), f"{where} must be a finite number")
    return value


def _parse_time(text: str) -> datetime:
    time = datetime.fromisoformat(text)
    _require(time.tzinfo is not None, "time must include the time zone")
    return time


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_header(result: Result, kind: str) -> None:
    _require(result.kind == kind, f"kind must be {kind}")
    _require(
        result.schema_version == SCHEMA_VERSION,
        f"schema_version is {result.schema_version}, but this code reads {SCHEMA_VERSION}",
    )
    _parse_time(result.origin.time)


def _require_runs(runs: Sequence[object]) -> None:
    _require(len(runs) >= MIN_RUNS, f"{len(runs)} runs, but at least {MIN_RUNS} are needed")


def _require_positive(item: object, *names: str) -> None:
    for name in names:
        value = getattr(item, name)
        _require(math.isfinite(value) and value > 0, f"{name} must be above 0, not {value}")


def _require_equal(name: str, stored: object, calculated: object) -> None:
    # Exact: JSON keeps every digit of a float, and both sides use the same formula.
    _require(stored == calculated, f"{name} does not fit the runs: {stored}, not {calculated}")


def _require_below_ceiling(gb_per_s: float, machine: Machine) -> None:
    _require(
        gb_per_s <= machine.theoretical_gb_per_s,
        f"{gb_per_s:.1f} GB/s is above the theoretical {machine.theoretical_gb_per_s:.1f} GB/s, "
        "so something was measured or counted wrongly",
    )
