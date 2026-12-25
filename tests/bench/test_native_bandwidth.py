"""Tests for the bandwidth kernels and the sensors. These need the GPU and a finished build."""

from time import sleep

import pytest

from llm_inference.bench.machine import GpuMonitor, describe_machine

pytestmark = pytest.mark.gpu

MIB = 2**20


# The compiled function compares a checksum of the data and raises if anything was skipped.
@pytest.mark.parametrize("name", ["read_seconds", "copy_seconds"])
@pytest.mark.parametrize("mebibytes", [1, 3, 256])
def test_kernel_reads_all_data(name, mebibytes):
    from llm_inference import _native

    assert getattr(_native, name)(mebibytes * MIB, 2) > 0


@pytest.mark.parametrize("name", ["read_seconds", "copy_seconds"])
@pytest.mark.parametrize(("size", "passes"), [(0, 1), (MIB + 16, 1), (MIB, 0), (2**34 + MIB, 1)])
def test_bad_sizes_are_rejected(name, size, passes):
    from llm_inference import _native

    with pytest.raises(ValueError, match="must be"):
        getattr(_native, name)(size, passes)


def test_monitor_records_the_sensors():
    monitor = GpuMonitor()
    with monitor:
        sleep(0.5)
    conditions = monitor.conditions()
    assert monitor.energy_j > 0
    assert conditions.power_w.min <= conditions.power_w.mean <= conditions.power_w.max
    assert 0 < conditions.temperature_c.max < 120


def test_theoretical_bandwidth_is_plausible():
    machine = describe_machine("test")
    assert 100 < machine.theoretical_gb_per_s < 5000
