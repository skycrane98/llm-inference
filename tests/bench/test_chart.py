"""Tests for the speed chart."""

import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest
from samples import engine_result

from llm_inference.bench.chart import draw_speed_chart, newest_per_step

RESULT = engine_result()
SVG = "{http://www.w3.org/2000/svg}"


def with_step(result, task: str, **workload):
    return replace(
        result,
        origin=replace(result.origin, task=task),
        workload=replace(result.workload, **workload),
    )


def test_chart_has_one_labeled_bar_per_result():
    second = with_step(RESULT, "12", kernel_variant="a<b")
    chart = ET.fromstring(draw_speed_chart([RESULT, second]))  # also checks escaping
    assert len(chart.findall(f"{SVG}path")) == 2
    texts = [text.text for text in chart.findall(f"{SVG}text")]
    assert "02 fake, none" in texts
    assert "12 fake a<b, none" in texts


def test_only_the_newest_result_of_a_step_is_drawn():
    step_12 = with_step(RESULT, "12")
    newer = with_step(RESULT, "02", prompt_set="code")
    assert newest_per_step([RESULT, step_12, newer]) == [newer, step_12]


@pytest.mark.parametrize("mode", ["Silent", "Turbo, GPU at most 900 MHz"])
def test_results_in_other_power_modes_are_left_out(mode):
    official = replace(RESULT, machine=replace(RESULT.machine, power_mode="Turbo"))
    slower = replace(RESULT, machine=replace(RESULT.machine, power_mode=mode))
    assert newest_per_step([official, slower]) == [official]
    assert newest_per_step([slower]) == [slower]  # better than no chart


def test_weight_formats_of_one_step_are_all_drawn():
    bf16 = with_step(RESULT, "07", weight_format="bf16")
    int4 = with_step(RESULT, "07", weight_format="int4")
    assert newest_per_step([bf16, int4]) == [bf16, int4]


def test_different_work_cannot_share_a_chart():
    with pytest.raises(ValueError, match="cannot share"):
        draw_speed_chart([RESULT, with_step(RESULT, "12", prompt_tokens=9)])


def test_empty_chart_is_an_error():
    with pytest.raises(ValueError, match="no results"):
        draw_speed_chart([])
