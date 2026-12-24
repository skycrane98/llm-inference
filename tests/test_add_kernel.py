"""Tests for the example kernel. These need the GPU and a finished build."""

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.fixture
def native():
    # Imported here, not at the top: CPU-only runs collect this file without a compiled module.
    from llm_inference import _native

    return _native


# 255 to 257 surround the block size of 256, where an off-by-one error would show.
@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 1_000_003])
def test_matches_numpy(native, n):
    rng = np.random.default_rng(seed=0)
    a = rng.standard_normal(n, dtype=np.float32)
    b = rng.standard_normal(n, dtype=np.float32)
    result = native.add(a, b)
    assert result.dtype == np.float32
    # One float32 addition is exactly rounded on both CPU and GPU, so the bits must match.
    np.testing.assert_array_equal(result, a + b)


def test_different_lengths_are_rejected(native):
    with pytest.raises(ValueError, match="same length"):
        native.add(np.zeros(2, np.float32), np.zeros(3, np.float32))


def test_other_types_are_rejected_instead_of_converted(native):
    with pytest.raises(TypeError):
        native.add(np.zeros(2, np.float64), np.zeros(2, np.float64))
