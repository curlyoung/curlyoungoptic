import numpy as np
import pytest

from curlyoungoptic.timing import recover_clock, timing_error


@pytest.mark.parametrize("method", ["standard", "modified"])
def test_detector_and_loop(method):
    triples = np.array([[1, 1j], [.1, .2j], [-1, 2j]])
    expected = [-.2, .2] if method == "standard" else [0, -.12]
    np.testing.assert_allclose(timing_error(triples, method), expected)
    np.testing.assert_allclose([timing_error(x, method) for x in triples.T], expected)
    r = recover_clock(np.sin(np.arange(101)), sps=4, method=method)
    assert len(r["samples"]) == 2 * len(r["timing_error"])
    assert np.all(np.diff(r["sample_positions"]) > 0)
    assert np.all(abs(r["sps_estimate"] - 4) <= .002001)


def test_no_extrapolation_or_tail_trimming():
    assert recover_clock([1, 2, 3])["samples"].size == 0
    r = recover_clock(np.zeros(20))
    np.testing.assert_array_equal(r["sample_positions"], np.arange(2, 16))
    with pytest.raises(ValueError):
        timing_error([1, 2])


def test_detector_conditioning_preserves_observed_voltage():
    wave = np.tile([.1, .2, .3, .4, .7, .6, .5, .4], 80)
    result = recover_clock(wave, 4, remove_dc=True, normalize=True)
    reference = recover_clock((wave - wave.mean()) / wave.std(), 4)
    np.testing.assert_allclose(result["symbol_positions"], reference["sample_positions"][::2])
    np.testing.assert_allclose(result["symbols"], reference["samples"][::2]*wave.std() + wave.mean())
    np.testing.assert_array_equal(result["midpoints"], result["samples"][1::2])
    with pytest.raises(ValueError):
        recover_clock(np.ones(128), remove_dc=True, normalize=True)


@pytest.mark.parametrize("is_complex", [False, True])
def test_shared_dual_clock_uses_the_same_cubic_samples_as_each_column(is_complex):
    from curlyoungoptic.timing import lagrange4, track_dual_clock

    rng = np.random.default_rng(609)
    x = rng.standard_normal((2048, 2))
    if is_complex:
        x = x+1j*rng.standard_normal(x.shape)
    trace = track_dual_clock(x, 4, start=5.25)
    for j in range(2):
        expected = lagrange4(x[:, j], trace["sample_positions"])
        np.testing.assert_allclose(trace["samples"][:, j], expected, atol=1e-15, rtol=1e-15)
