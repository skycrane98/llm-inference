"""Draws the speed of every step as an SVG bar chart.

SVG is text, so the chart needs no plotting library, and it stays sharp at any size.
"""

from collections.abc import Sequence
from html import escape

from llm_inference.bench.results import EngineResult

OFFICIAL_MODE = "Turbo"  # of the laptop, for all results that can be compared

LABEL_WIDTH = 220
PLOT_WIDTH = 440
VALUE_WIDTH = 60
ROW_HEIGHT = 34
BAR_HEIGHT = 18
TOP = 64

# The colors change with the reader's light or dark mode.
STYLE = """
  text { font: 13px system-ui, sans-serif; fill: #666666 }
  .title { font-size: 16px; font-weight: 600; fill: #191919 }
  .value { fill: #191919 }
  .surface { fill: #ffffff }
  .bar { fill: #257de0 }
  .axis { stroke: #d9d9d9 }
  @media (prefers-color-scheme: dark) {
    text { fill: #9c9c9c }
    .title, .value { fill: #efefef }
    .surface { fill: #191919 }
    .bar { fill: #338ced }
    .axis { stroke: #3a3a3a }
  }
"""


def newest_per_step(results: Sequence[EngineResult]) -> list[EngineResult]:
    """Keep the newest result of each step, engine version and weight format.

    `results` are oldest first. If some were made in the official power mode, all others are left
    out: a slower mode or a limited GPU clock would make a step look slower than it is.
    """
    official = [result for result in results if result.machine.power_mode == OFFICIAL_MODE]
    newest: dict[tuple[str, str, str | None, str], EngineResult] = {}
    for result in official or results:
        work = result.workload
        key = (result.origin.task, work.backend, work.kernel_variant, work.weight_format)
        newest[key] = result
    return sorted(newest.values(), key=lambda result: result.origin.task)


def draw_speed_chart(results: Sequence[EngineResult]) -> str:
    """One bar per result, in the given order. All must measure the same work."""
    if not results:
        raise ValueError("there are no results to draw")
    work = {
        (r.workload.model, r.workload.prompt_tokens, r.workload.generated_tokens) for r in results
    }
    if len(work) > 1:
        raise ValueError("results with different models or lengths cannot share a chart")
    model, prompt_tokens, generated_tokens = work.pop()

    fastest = max(result.decode_tokens_per_s.median for result in results)
    bottom = TOP + ROW_HEIGHT * len(results)
    width = LABEL_WIDTH + PLOT_WIDTH + VALUE_WIDTH
    height = bottom + 16
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="Decode speed by step">',
        f"<style>{STYLE}</style>",
        f'<rect class="surface" width="{width}" height="{height}"/>',
        '<text class="title" x="16" y="26">Generated tokens per second</text>',
        f'<text x="16" y="46">{escape(model)}, {prompt_tokens:,} prompt tokens, '
        f"{generated_tokens:,} generated, median of all runs</text>",
    ]
    for row, result in enumerate(results):
        speed = result.decode_tokens_per_s
        length = PLOT_WIDTH * speed.median / fastest
        top = TOP + ROW_HEIGHT * row + (ROW_HEIGHT - BAR_HEIGHT) / 2
        text_y = top + BAR_HEIGHT / 2 + 4.5
        value = f"{speed.median:,.1f}"
        lines += [
            f'<text x="{LABEL_WIDTH - 10}" y="{text_y}" text-anchor="end">'
            f"{escape(_label(result))}</text>",
            f'<path class="bar" d="{_bar(LABEL_WIDTH, top, length)}">'
            f"<title>{value} tokens per second ({speed.min:,.1f} to {speed.max:,.1f} "
            f"in {len(result.runs)} runs)</title></path>",
            f'<text class="value" x="{LABEL_WIDTH + length + 8:.1f}" y="{text_y}">{value}</text>',
        ]
    lines += [
        f'<line class="axis" x1="{LABEL_WIDTH}" x2="{LABEL_WIDTH}" y1="{TOP}" y2="{bottom}"/>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def _label(result: EngineResult) -> str:
    work = result.workload
    variant = f" {work.kernel_variant}" if work.kernel_variant else ""
    return f"{result.origin.task} {work.backend}{variant}, {work.weight_format}"


def _bar(x: float, y: float, length: float) -> str:
    """A bar that is square at the start and rounded at the end that shows the value."""
    radius = min(4.0, length)
    return (
        f"M{x} {y}h{length - radius:.1f}q{radius} 0 {radius} {radius}"
        f"v{BAR_HEIGHT - 2 * radius}q0 {radius} -{radius} {radius}H{x}z"
    )
