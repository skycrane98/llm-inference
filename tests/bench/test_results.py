"""Tests for the result format: good files survive, and broken ones are rejected."""

import json
from dataclasses import replace

import pytest
from samples import MACHINE, ORIGIN, bandwidth_result, engine_result

from llm_inference.bench import results


@pytest.mark.parametrize("measure", [bandwidth_result, engine_result])
def test_saved_result_reads_back_identical(measure, tmp_path):
    result = measure()
    results.save(result, tmp_path / "result.json")
    assert results.load(tmp_path / "result.json") == result


def test_existing_file_is_not_replaced(tmp_path):
    results.save(engine_result(), tmp_path / "result.json")
    with pytest.raises(FileExistsError):
        results.save(engine_result(), tmp_path / "result.json")


def test_load_all_sorts_by_time_across_time_zones(tmp_path):
    result = engine_result()
    # 05:00 in UTC is 21:00 the evening before in California, one hour after 20:00.
    later = replace(ORIGIN, time="2026-12-25T05:00:00+00:00")
    results.save(replace(result, origin=later), tmp_path / "a.json")
    results.save(result, tmp_path / "b.json")
    assert [r.origin for r in results.load_all(tmp_path)] == [ORIGIN, later]


def remove_field(raw):
    del raw["machine"]["driver"]


def set_value(*path_and_value):
    *path, last, value = path_and_value

    def change(raw):
        for key in path:
            raw = raw[key]
        raw[last] = value

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (remove_field, "missing or unknown fields: .'driver'"),
        (set_value("machine", "color", "red"), "missing or unknown fields: .'color'"),
        (set_value("kind", "other"), "kind must be one of"),
        (set_value("schema_version", 99), "schema_version is 99"),
        (set_value("machine", "driver", 610), "driver must be of type str"),
        (set_value("origin", "git_dirty", 0), "git_dirty must be of type bool"),
        (set_value("machine", "power_limit_w", True), "power_limit_w must be of type float"),
        (set_value("machine", "power_limit_w", float("nan")), "must be a finite number"),
        (set_value("machine", "ac_power", False), "plug the laptop in"),
        (set_value("machine", "power_mode", " "), "power_mode must not be empty"),
        (set_value("origin", "time", "2026-12-24T20:00:00"), "time zone"),
        (set_value("runs", []), "0 runs, but at least 5"),
        (set_value("runs", 0, "decode_tokens_per_s", 0), "decode_tokens_per_s must be above 0"),
        (set_value("decode_tokens_per_s", "median", 1e9), "does not fit the runs"),
    ],
)
def test_invalid_file_is_rejected(tmp_path, change, message):
    path = tmp_path / "broken.json"
    results.save(engine_result(), path)
    raw = json.loads(path.read_text("utf-8"))
    change(raw)
    path.write_text(json.dumps(raw), "utf-8")
    with pytest.raises(ValueError, match=f"broken.json: .*{message}"):
        results.load(path)


def test_file_that_is_not_json_is_rejected(tmp_path):
    (tmp_path / "broken.json").write_text("{", "utf-8")
    with pytest.raises(ValueError, match=r"broken\.json"):
        results.load(tmp_path / "broken.json")


def test_bandwidth_above_the_theoretical_limit_is_rejected():
    slower_memory = replace(MACHINE, theoretical_gb_per_s=499.0)
    with pytest.raises(ValueError, match="above the theoretical"):
        replace(bandwidth_result(), machine=slower_memory)
