"""Builds the results page and the numbers in the README from the files in results/.

    uv run python site/build.py          writes site/public/ and the README's results
    uv run python site/build.py --check  only says whether they are up to date

No number on the page or in the README's results is typed by hand.
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from pathlib import Path

from llm_inference.bench.results import EngineResult, Summary, load

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks" / "energy"))
from chart import read_points  # noqa: E402 (this folder is not a package)

GITHUB = "https://github.com/skycrane98/llm-inference"
MODEL = "Qwen3.8-27B-INT4"
LENGTHS = (128, 4096, 32768)  # prompt tokens
GENERATED = 256
OURS, LLAMA = "cuda", "llama.cpp"
START, END = "<!-- results: written by site/build.py -->", "<!-- end of results -->"

# The versions of the engine, oldest first: what changed, and the guide that explains it.
VERSIONS = {
    "simple": ("First complete engine", "12-cuda-decode-loop"),
    "int4-wide": ("Read the weights in wide blocks", "14-opt-int4-gemv"),
    "rms-norm": ("Norm with many threads", "14-opt-int4-gemv"),
    "merged-matrices": ("Merge matrices with the same input", "15-opt-fusion"),
    "fused-deltanet": ("DeltaNet in two kernels", "16-opt-deltanet"),
    "fused-attention": ("Attention in three kernels", "15-opt-fusion"),
    "graph": ("Start all kernels with one call", "17-opt-cuda-graphs"),
    "gpu-sampling": ("Choose the token on the GPU", "13-opt-sync"),
    "batched-prompt": ("Many prompt tokens at once", "19-prefill-batched"),
    "tiled-attention": ("Attention for long prompts", "19-prefill-batched"),
    "chunked-deltanet": ("DeltaNet for 64 tokens at once", "20-prefill-deltanet"),
}
NEWEST = list(VERSIONS)[-1]

# The colors change with the reader's light or dark mode.
PICTURE_STYLE = """
  text { font: 13px system-ui, sans-serif; fill: #666666 }
  .title { font-size: 16px; font-weight: 600; fill: #191919 }
  .label { fill: #191919 }
  .surface { fill: #ffffff }
  .ours { fill: #257de0 }
  .llama { fill: #f47230 }
  @media (prefers-color-scheme: dark) {
    text { fill: #9c9c9c }
    .title, .label { fill: #efefef }
    .surface { fill: #191919 }
    .ours { fill: #338ced }
    .llama { fill: #e76624 }
  }
"""


@dataclass(frozen=True)
class Metric:
    key: str
    name: str
    note: str
    value: Callable[[EngineResult], Summary]
    form: str


def _bandwidth_share(result: EngineResult) -> Summary:
    """The speed in tokens per second, as a share of what the memory allows."""
    speed, use = result.decode_tokens_per_s, result.bandwidth_use
    factor = use.of_measured / speed.median * 100
    return Summary(speed.median * factor, speed.min * factor, speed.max * factor)


METRICS = [
    Metric(
        "speed",
        "Writing speed",
        "Generated tokens per second. Higher is better.",
        lambda r: r.decode_tokens_per_s,
        "{:.1f}",
    ),
    Metric(
        "bandwidth",
        "Memory use",
        "Share of the measured memory bandwidth that writing uses. Each token must read all "
        "weights in the GPU's memory, so 100% is the limit. Higher is better.",
        _bandwidth_share,
        "{:.0f}%",
    ),
    Metric(
        "prompt",
        "Reading speed",
        "Prompt tokens per second. Higher is better.",
        lambda r: r.prompt_tokens_per_s,
        "{:,.0f}",
    ),
    Metric(
        "energy",
        "Energy",
        "Joules per generated token, for the whole request with its prompt. Lower is better.",
        lambda r: r.joules_per_token,
        "{:.1f} J",
    ),
]
COMPARISONS = [
    Metric("c-speed", "Writing", "Tokens per second", lambda r: r.decode_tokens_per_s, "{:.1f}"),
    Metric(
        "c-prompt",
        "Reading the prompt",
        "Tokens per second",
        lambda r: r.prompt_tokens_per_s,
        "{:,.0f}",
    ),
    Metric(
        "c-first",
        "Waiting for the first token",
        "Seconds, lower is better",
        lambda r: r.first_token_s,
        "{:.1f} s",
    ),
]


class Results:
    """The newest result of each engine version and prompt length."""

    def __init__(self, folder: Path) -> None:
        self.files: dict[int, str] = {}
        self._newest: dict[tuple[str, str, int], EngineResult] = {}
        found = [(load(path), path.name) for path in folder.glob("*.json")]
        engines = [(r, name) for r, name in found if isinstance(r, EngineResult)]
        for result, name in sorted(engines, key=lambda pair: pair[0].origin.time):
            work = result.workload
            official = result.machine.power_mode == "Turbo" and result.origin.task != "23"
            if not official or work.model != MODEL or work.generated_tokens != GENERATED:
                continue
            variant = LLAMA if work.backend == LLAMA else work.kernel_variant
            self._newest[work.backend, variant, work.prompt_tokens] = result
            self.files[id(result)] = name

    def ours(self, variant: str = NEWEST, length: int = LENGTHS[0]) -> EngineResult:
        return self._newest[OURS, variant, length]

    def llama(self, length: int = LENGTHS[0]) -> EngineResult:
        return self._newest[LLAMA, LLAMA, length]


def bar(
    label: str, metric: Metric, result: EngineResult, largest: float, css: str, file: str
) -> str:
    value = metric.value(result)
    text = metric.form.format(value.median)
    spread = f"{metric.form.format(value.min)} to {metric.form.format(value.max)}"
    return (
        f'<li class="bar {css}"><span class="name">{label}</span>'
        f'<span class="track"><span class="fill" style="width:{value.median / largest:.2%}">'
        f'</span><a class="value" href="{GITHUB}/blob/main/results/{file}" '
        f'data-tip="{len(result.runs)} runs: {spread}">{text}</a></span></li>'
    )


def version_panels(results: Results) -> str:
    panels = []
    for metric in METRICS:
        shown = [results.ours(variant) for variant in VERSIONS] + [results.llama()]
        largest = max(metric.value(result).median for result in shown)
        rows = []
        for (name, guide), result in zip(VERSIONS.values(), shown, strict=False):
            label = f'<a href="{GITHUB}/blob/main/docs/steps/{guide}.md">{escape(name)}</a>'
            rows.append(bar(label, metric, result, largest, "ours", results.files[id(result)]))
        llama = results.llama()
        rows.append(bar("llama.cpp", metric, llama, largest, "llama", results.files[id(llama)]))
        hidden = "" if metric is METRICS[0] else " hidden"
        panels.append(
            f'<div class="panel" id="{metric.key}"{hidden}><p class="note">{metric.note}</p>'
            f'<ol class="bars">{"".join(rows)}</ol></div>'
        )
    return "\n".join(panels)


def version_buttons() -> str:
    return "".join(
        f'<button type="button" aria-pressed="{str(m is METRICS[0]).lower()}" '
        f'data-panel="{m.key}">{m.name}</button>'
        for m in METRICS
    )


def comparison_panels(results: Results) -> str:
    panels = []
    for metric in COMPARISONS:
        pairs = [(n, results.ours(length=n), results.llama(n)) for n in LENGTHS]
        largest = max(metric.value(r).median for _, *both in pairs for r in both)
        groups = []
        for length, ours, llama in pairs:
            rows = "".join(
                bar(name, metric, result, largest, css, results.files[id(result)])
                for name, css, result in (("This engine", "ours", ours), (LLAMA, "llama", llama))
            )
            groups.append(f'<h4>{length:,} prompt tokens</h4><ul class="bars">{rows}</ul>')
        panels.append(
            f'<div class="card"><h3>{metric.name}</h3><p class="note">{metric.note}</p>'
            f"{''.join(groups)}</div>"
        )
    return "\n".join(panels)


def energy_data() -> tuple[list[dict], str, dict[str, str]]:
    """The points of the chart, the same numbers as rows of a table, and those in the text."""
    points = read_points(REPO / "results")
    limited = points["at most 1800 MHz"]
    full = points.pop("Turbo")
    performance = points.pop("Performance")
    clocks = [full, *sorted(points.values(), key=lambda p: -p.limit)]
    data, rows = [], []
    for point in [*clocks, performance]:
        if not (15 <= point.speed.median <= 45 and 3.2 <= point.joules.median <= 4.6):
            raise ValueError(f"{point.name} is outside the chart: change draw() in template.html")
        name = f"At most {point.limit:,} MHz" if point.limit else f"{point.name} mode"
        data.append(
            {
                "name": name,
                "mode": point is performance,
                "speed": round(point.speed.median, 2),
                "joules": round(point.joules.median, 3),
                "watts": round(point.watts),
            }
        )
        rows.append(
            f"<tr><td>{name}</td><td>{point.speed.median:.1f}</td>"
            f"<td>{point.joules.median:.2f}</td><td>{point.watts:.0f} W</td></tr>"
        )
    text = {
        "ECO_SPEED": f"{limited.speed.median / full.speed.median:.0%}",
        "ECO_PROMPT": f"{limited.prompt_speed.median / full.prompt_speed.median:.0%}",
        "ECO_JOULES": f"{limited.joules.median / full.joules.median:.1%}",
    }
    return data, "".join(rows), text


def build_page(results: Results) -> str:
    ours, llama, first = results.ours(), results.llama(), results.ours("simple")
    long_ours, long_llama = results.ours(length=4096), results.llama(4096)
    points, rows, energy_text = energy_data()
    speed = ours.decode_tokens_per_s.median
    values = {
        "SPEED": f"{speed:.1f}",
        "FIRST_SPEED": f"{first.decode_tokens_per_s.median:.1f}",
        "FASTER": f"{speed / first.decode_tokens_per_s.median:.1f}",
        "LLAMA_SPEED": f"{llama.decode_tokens_per_s.median:.1f}",
        "SHARE": f"{speed / llama.decode_tokens_per_s.median:.0%}",
        "PROMPT_SHARE": _share(long_ours, long_llama),
        "LONGEST": _longest_text(results),
        "BANDWIDTH": f"{ours.bandwidth_use.of_measured:.0%}",
        "JOULES": f"{ours.joules_per_token.median:.1f}",
        "FIRST_JOULES": f"{first.joules_per_token.median:.1f}",
        **energy_text,
        "GPU": ours.machine.gpu.removeprefix("NVIDIA GeForce ").removesuffix(" GPU"),
        "DATE": ours.origin.time[:10],
        "BUTTONS": version_buttons(),
        "VERSIONS": version_panels(results),
        "COMPARISON": comparison_panels(results),
        "ENERGY_ROWS": rows,
        "ENERGY_DATA": json.dumps(points),
        "GITHUB": GITHUB,
    }
    page = (REPO / "site" / "template.html").read_text(encoding="utf-8")
    for name, value in values.items():
        if f"{{{{{name}}}}}" not in page:
            raise ValueError(f"the template does not use {name}")
        page = page.replace(f"{{{{{name}}}}}", value)
    if "{{" in page:
        raise ValueError("the template has a name without a value")
    return page


def _share(ours: EngineResult, other: EngineResult) -> str:
    return f"{ours.prompt_tokens_per_s.median / other.prompt_tokens_per_s.median:.0%}"


def _longest_text(results: Results) -> str:
    """Both shares for the longest prompt, where the engine is weakest."""
    length = LENGTHS[-1]
    ours, llama = results.ours(length=length), results.llama(length)
    writing = ours.decode_tokens_per_s.median / llama.decode_tokens_per_s.median
    return (
        f"With {length:,} tokens, it reaches {writing:.0%} when writing and "
        f"{_share(ours, llama)} when reading."
    )


def draw_versions(results: Results) -> str:
    """The writing speed of all versions as a picture for the README."""
    names = [name for name, _ in VERSIONS.values()]
    rows = [(name, results.ours(v), "ours") for name, v in zip(names, VERSIONS, strict=True)]
    rows.append((LLAMA, results.llama(), "llama"))
    fastest = max(result.decode_tokens_per_s.median for _, result, _ in rows)
    left, plot, top, step = 250, 400, 72, 30
    height = top + step * len(rows) + 12
    gpu = results.ours().machine.gpu.removeprefix("NVIDIA ")
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" width="720" '
        f'height="{height}" role="img" aria-label="Writing speed of each version">',
        f"<style>{PICTURE_STYLE}</style>",
        f'<rect class="surface" width="720" height="{height}"/>',
        '<text class="title" x="16" y="26">Generated tokens per second, by version</text>',
        f'<text x="16" y="46">{MODEL}, {escape(gpu)}, {LENGTHS[0]} prompt tokens, '
        f"{GENERATED} generated</text>",
    ]
    for i, (name, result, css) in enumerate(rows):
        speed = result.decode_tokens_per_s.median
        y, width = top + step * i, plot * speed / fastest
        lines += [
            f'<text class="label" x="{left - 10}" y="{y + 13}" text-anchor="end">'
            f"{escape(name)}</text>",
            f'<rect class="{css}" x="{left}" y="{y}" width="{width:.1f}" height="17" rx="3"/>',
            f'<text class="label" x="{left + width + 8:.1f}" y="{y + 13}">{speed:.1f}</text>',
        ]
    return "\n".join([*lines, "</svg>"]) + "\n"


def build_readme_results(results: Results) -> str:
    ours, llama, first = results.ours(), results.llama(), results.ours("simple")
    speed, reference = ours.decode_tokens_per_s.median, llama.decode_tokens_per_s.median
    lines = [
        f"With a prompt of {LENGTHS[0]} tokens, the engine writes **{speed:.1f} tokens per "
        f"second**. The first complete version wrote {first.decode_tokens_per_s.median:.1f}.",
        "",
        f"[llama.cpp](https://github.com/ggml-org/llama.cpp), a widely used and much more general "
        f"engine, writes {reference:.1f} with the same weights. So this engine reaches "
        f"{speed / reference:.0%} of its speed when writing, and "
        f"{_share(results.ours(length=4096), results.llama(4096))} when reading a prompt of "
        f"4,096 tokens. {_longest_text(results)}",
        "",
        "| Prompt tokens | | This engine | llama.cpp |",
        "|---|---|---|---|",
    ]
    for length in LENGTHS:
        for i, metric in enumerate(COMPARISONS):
            unit = "" if metric.key == "c-first" else " tokens/s"
            a, b = (
                metric.form.format(metric.value(r).median) + unit
                for r in (results.ours(length=length), results.llama(length))
            )
            lines.append(f"| {f'{length:,}' if i == 0 else ''} | {metric.name} | {a} | {b} |")
    return "\n".join(lines)


def replace_results(readme: str, new: str) -> str:
    before, _, rest = readme.partition(START)
    _, end, after = rest.partition(END)
    if not end:
        raise ValueError("the README has no place for the results")
    return f"{before}{START}\n{new}\n{END}{after}"


def build(results: Results) -> dict[Path, str]:
    readme = REPO / "README.md"
    return {
        REPO / "site" / "public" / "index.html": build_page(results),
        REPO / "site" / "public" / "speed.svg": draw_versions(results),
        readme: replace_results(readme.read_text(encoding="utf-8"), build_readme_results(results)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="write nothing")
    args = parser.parse_args()
    old = []
    for path, text in build(Results(REPO / "results")).items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            old.append(path.relative_to(REPO).as_posix())
            if not args.check:
                path.write_text(text, encoding="utf-8", newline="\n")
    if args.check and old:
        sys.exit(f"Not up to date: {', '.join(old)}. Run: uv run python site/build.py")
    print(f"Written: {', '.join(old)}" if old else "Everything is up to date.")


if __name__ == "__main__":
    main()
