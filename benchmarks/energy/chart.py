"""Draws the chart of the energy study and prints its table, from the files in results/.

uv run python benchmarks/energy/chart.py
"""

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from llm_inference.bench.results import EngineResult, EngineRun, Summary, load_all, summarize

REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "docs" / "steps" / "23-energy.svg"

OTHER_MODES = ("Performance", "Silent")

WIDTH, HEIGHT = 720, 460
LEFT, RIGHT, TOP, BOTTOM = 64, 696, 96, 408  # of the area with the points
SPEEDS = (15, 45, 5)  # tokens per second: first, last, step of the axis
JOULES = (3.2, 4.6, 0.2)

# Where the label of a point goes: moved by x and y, and which end of the text is there.
LABELS = {
    "at most 700 MHz": (0, -14, "middle"),
    "at most 1200 MHz": (-10, 16, "end"),
    "at most 1650 MHz": (-4, 22, "middle"),
    "at most 1800 MHz": (10, 18, "start"),
    "at most 2100 MHz": (12, 5, "start"),
    "Turbo": (0, -16, "middle"),
    "Performance": (-12, 0, "end"),
    "Silent": (0, -14, "middle"),
}

# The colors change with the reader's light or dark mode.
STYLE = """
  text { font: 13px system-ui, sans-serif; fill: #666666 }
  .title { font-size: 16px; font-weight: 600; fill: #191919 }
  .label { fill: #191919 }
  .surface { fill: #ffffff }
  .grid { stroke: #e8e8e8 }
  .path { fill: none; stroke: #257de0; stroke-width: 2 }
  .clock { fill: #257de0; stroke: #ffffff; stroke-width: 2 }
  .mode { fill: #f47230; stroke: #ffffff; stroke-width: 2 }
  .spread { stroke: #8a8a8a }
  @media (prefers-color-scheme: dark) {
    text { fill: #9c9c9c }
    .title, .label { fill: #efefef }
    .surface { fill: #191919 }
    .grid { stroke: #2e2e2e }
    .path { stroke: #338ced }
    .clock { fill: #338ced; stroke: #191919 }
    .mode { fill: #e76624; stroke: #191919 }
  }
"""


@dataclass(frozen=True)
class Point:
    """All runs with one setting."""

    name: str
    limit: int | None  # of the clock, in MHz
    speed: Summary
    prompt_speed: Summary
    joules: Summary
    clock_mhz: float
    memory_mhz: float
    watts: float


def read_points(folder: Path) -> dict[str, Point]:
    groups: dict[str, list[EngineResult]] = defaultdict(list)
    kinds = set()
    for result in load_all(folder):
        if result.origin.task != "23" or not isinstance(result, EngineResult):
            continue
        work = result.workload
        kinds.add((result.machine.gpu, work.model, work.prompt_tokens, work.generated_tokens))
        name = result.machine.power_mode
        if re.fullmatch(r"Turbo, GPU at most \d+ MHz", name):
            name = name.removeprefix("Turbo, GPU ")
        elif name not in ("Turbo", *OTHER_MODES):
            print(f"Left out: {name}")
            continue
        groups[name].append(result)
    if len(kinds) != 1:
        sys.exit(f"The results must have the same GPU, model and lengths, but there are: {kinds}")
    if "Turbo" not in groups:
        sys.exit("There is no result in Turbo mode without a limit.")
    return {name: _combine(name, results) for name, results in groups.items()}


def _combine(name: str, results: list[EngineResult]) -> Point:
    """The setting without a limit was measured twice. This puts all runs together."""
    runs: list[EngineRun] = [run for result in results for run in result.runs]
    summaries = summarize(runs, results[0].workload.generated_tokens)
    match = re.search(r"(\d+) MHz", name)

    def mean(sensor: str) -> float:
        return sum(getattr(r.conditions, sensor).mean for r in results) / len(results)

    return Point(
        name=name,
        limit=int(match[1]) if match else None,
        speed=summaries["decode_tokens_per_s"],
        prompt_speed=summaries["prompt_tokens_per_s"],
        joules=summaries["joules_per_token"],
        clock_mhz=mean("gpu_clock_mhz"),
        memory_mhz=mean("memory_clock_mhz"),
        watts=mean("power_w"),
    )


def print_table(points: list[Point], full: Point) -> None:
    print("| Setting | GPU clock | Memory clock | Power | Tokens per second | Joules per token |")
    print("|---|---|---|---|---|---|")
    for p in points:
        speed, joules = p.speed, p.joules
        print(
            f"| {p.name} | {p.clock_mhz:,.0f} | {p.memory_mhz:,.0f} | {p.watts:.0f} W "
            f"| {speed.median:.1f} ({speed.min:.1f} to {speed.max:.1f}), "
            f"{speed.median / full.speed.median:.1%} "
            f"| {joules.median:.2f} ({joules.min:.2f} to {joules.max:.2f}), "
            f"{joules.median / full.joules.median:.1%} |"
        )
    print("\n| Setting | Prompt tokens per second |\n|---|---|")
    for p in points:
        share = p.prompt_speed.median / full.prompt_speed.median
        print(f"| {p.name} | {p.prompt_speed.median:.0f} ({share:.0%}) |")


def draw(clocks: list[Point], modes: list[Point]) -> str:
    def x(speed: float) -> float:
        return LEFT + (RIGHT - LEFT) * (speed - SPEEDS[0]) / (SPEEDS[1] - SPEEDS[0])

    def y(joules: float) -> float:
        return BOTTOM - (BOTTOM - TOP) * (joules - JOULES[0]) / (JOULES[1] - JOULES[0])

    def ticks(axis: tuple[float, float, float]) -> list[float]:
        first, last, step = axis
        return [first + step * i for i in range(round((last - first) / step) + 1)]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" '
        f'aria-label="Energy per token and speed with different clock limits and power modes">',
        f"<style>{STYLE}</style>",
        f'<rect class="surface" width="{WIDTH}" height="{HEIGHT}"/>',
        '<text class="title" x="16" y="26">Joules per generated token, by speed</text>',
        '<text x="16" y="46">Qwen3.8-27B INT4, RTX 5090 Laptop, 128 prompt tokens, 256 generated. '
        "Lower and further right is better.</text>",
        '<circle class="clock" cx="22" cy="67" r="6"/>',
        '<text x="34" y="71">Turbo mode with a limit for the GPU clock</text>',
        '<circle class="mode" cx="322" cy="67" r="6"/>',
        '<text x="334" y="71">Other power modes of the laptop</text>',
    ]
    for value in ticks(JOULES):
        at = y(value)
        lines += [
            f'<line class="grid" x1="{LEFT}" x2="{RIGHT}" y1="{at:.1f}" y2="{at:.1f}"/>',
            f'<text x="{LEFT - 8}" y="{at + 4.5:.1f}" text-anchor="end">{value:.1f}</text>',
        ]
    lines += [
        f'<text x="{x(value):.1f}" y="{BOTTOM + 20}" text-anchor="middle">{value:.0f}</text>'
        for value in ticks(SPEEDS)
    ]
    middle = (LEFT + RIGHT) / 2
    lines.append(
        f'<text x="{middle}" y="{HEIGHT - 12}" text-anchor="middle">'
        "Generated tokens per second</text>"
    )
    path = " ".join(f"{x(p.speed.median):.1f},{y(p.joules.median):.1f}" for p in clocks)
    lines.append(f'<polyline class="path" points="{path}"/>')
    for style, points in (("clock", clocks), ("mode", modes)):
        for p in points:
            at_x, at_y = x(p.speed.median), y(p.joules.median)
            lines += [
                f'<line class="spread" x1="{at_x:.1f}" x2="{at_x:.1f}" '
                f'y1="{y(p.joules.min):.1f}" y2="{y(p.joules.max):.1f}"/>',
                f'<circle class="{style}" cx="{at_x:.1f}" cy="{at_y:.1f}" r="6">'
                f"<title>{p.name}: {p.speed.median:.1f} tokens per second, "
                f"{p.joules.median:.2f} J per token ({p.joules.min:.2f} to {p.joules.max:.2f}), "
                f"{p.watts:.0f} W</title></circle>",
            ]
            if p.name in LABELS:
                move_x, move_y, anchor = LABELS[p.name]
                text = f"{p.limit:,} MHz" if p.limit else p.name
                text = "Turbo, no limit" if p.name == "Turbo" else text
                lines.append(
                    f'<text class="label" x="{at_x + move_x:.1f}" y="{at_y + move_y:.1f}" '
                    f'text-anchor="{anchor}">{text}</text>'
                )
    return "\n".join([*lines, "</svg>"]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--output", type=Path, default=CHART)
    args = parser.parse_args()
    points = read_points(args.results)
    full = points["Turbo"]
    limited = [p for p in points.values() if p.limit is not None]
    clocks = [full, *sorted(limited, key=lambda p: -p.limit)]
    modes = [points[name] for name in OTHER_MODES if name in points]
    print_table([*clocks, *modes], full)
    args.output.write_text(draw(clocks, modes), encoding="utf-8", newline="\n")
    print(f"\nChart: {args.output.name}")


if __name__ == "__main__":
    main()
