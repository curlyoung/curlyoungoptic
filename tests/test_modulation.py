import numpy as np
import pytest
from numpy.testing import assert_allclose

from curlyoungoptic.modulation import (calibrate_levels, demodulate_gray, detect_symbols,
                                      gray_mapping, modulate_gray)
from curlyoungoptic.source import ints_to_bits


@pytest.mark.parametrize("mode, order", [("pam", 4), ("psk", 8), ("qam", 16), ("apsk", 16)])
def test_all_labels(mode, order):
    bits = ints_to_bits(np.arange(order), order.bit_length() - 1).ravel()
    symbols = modulate_gray(bits=bits, order=order, mode=mode, normalize=True)
    np.testing.assert_array_equal(symbols, gray_mapping(order, mode=mode, normalize=True))
    np.testing.assert_array_equal(demodulate_gray(symbols, order, mode=mode, normalize=True), bits)
    assert np.mean(abs(symbols) ** 2) == pytest.approx(1)


def test_empty_stream():
    symbols = modulate_gray(np.array([], dtype=bool), 4, "pam")
    bits = demodulate_gray(symbols, 4, "pam")
    assert bits.shape == (0,) and bits.dtype == np.uint8


def test_ml_tie_across_blocks():
    received = np.resize([0, -1, 1], 4099)
    result = detect_symbols(received=received, points=[1, -1])
    np.testing.assert_array_equal(result["labels"], received < 0)
    np.testing.assert_array_equal(result["symbols"], np.where(received < 0, -1, 1))


def test_map_prior_and_excluded_point():
    points = [-1j, 1j, 2j]
    received = [-0.1j, 2j]
    result = detect_symbols(received, points, rule="map", noise_variance=1,
                            probabilities=[0.1, 0.9, 0])
    np.testing.assert_array_equal(result["labels"], [1, 1])


def test_binary_pam_rejects_nonbinary_input():
    with pytest.raises(ValueError):
        modulate_gray([1, 2], 2, "pam")


@pytest.mark.parametrize("priors", [[0, 0], [-1, 2], [np.nan, 1], [1]])
def test_invalid_priors(priors):
    with pytest.raises(ValueError):
        detect_symbols([0], [-1, 1], rule="map", noise_variance=1, probabilities=priors)


def test_lesson_pam_levels():
    bits = [1, 0, 0, 1, 1, 1, 0, 0]
    expected = np.array([3, -1, 1, -3])
    np.testing.assert_array_equal(modulate_gray(bits, 4, "pam"), expected)
    np.testing.assert_allclose(modulate_gray(bits, 4, "pam", normalize=True), expected / np.sqrt(5))


def test_apsk_unsigned_order():
    np.testing.assert_array_equal(gray_mapping(np.uint64(16), "apsk"), gray_mapping(16, "apsk"))


@pytest.mark.parametrize("order", [64, 256, 1024])
@pytest.mark.parametrize("normalized", [False, True])
def test_qam_axes_match_joint_decision_at_boundaries(order, normalized):
    from scipy.spatial.distance import cdist

    points = gray_mapping(order, "qam", normalize=normalized)
    levels = np.unique(points.real)
    mid = (levels[1:]+levels[:-1])/2
    axis = np.r_[levels, mid, np.nextafter(mid, -np.inf), np.nextafter(mid, np.inf)]
    y = (axis[None, :]+1j*axis[:, None]).ravel()
    result = detect_symbols(y, points)
    for i in range(0, y.size, 512):
        block = slice(i, i+512)
        costs = cdist(y[block].view(float).reshape(-1, 2), points.view(float).reshape(-1, 2),
                      metric="sqeuclidean")
        np.testing.assert_array_equal(result["labels"][block], costs.argmin(axis=1))


def test_nonseparable_labels_and_map_do_not_use_independent_axes():
    p = gray_mapping(64, "qam")
    scrambled = np.random.default_rng(41).permutation(p)
    np.testing.assert_array_equal(detect_symbols(scrambled, scrambled)["labels"], np.arange(64))
    priors = np.zeros(64)
    priors[-1] = 1.
    result = detect_symbols(p, p, rule="map", noise_variance=.1, probabilities=priors)
    np.testing.assert_array_equal(result["labels"], np.full(64, 63))


def test_calibration_preserves_gray_labels_and_rejects_missing_levels():
    levels, thresholds = calibrate_levels([1, 3, 5, 7, 5], [0, 1, 3, 2, 3], order=4)
    assert_allclose(levels, [1, 3, 7, 5])
    assert_allclose(thresholds, [2, 4, 6])
    np.testing.assert_array_equal(detect_symbols([1, 2, 4, 5, 6, 7], levels)["labels"], [0, 0, 1, 3, 2, 2])
    with pytest.raises(ValueError):
        calibrate_levels([1, 2, 3, 4], [0, 1, 1, 3], order=4)
    with pytest.raises(ValueError):
        calibrate_levels([1, 2, 2, 4], [0, 1, 2, 3], order=4)
    with pytest.raises(ValueError, match="全部 4 档"):
        calibrate_levels([1, 2, 3], [0, 1, 2], order=4)
