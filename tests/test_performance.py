import numpy as np
import pytest
from scipy.stats import norm

from curlyoungoptic.modulation import gray_mapping
from curlyoungoptic.performance import (error_rates, evm_rms, eye_heights, receiver_sensitivity,
                                       theoretical_error_rates)


@pytest.mark.parametrize("order", [4, 16, 64, 256])
def test_qam_against_full_constellation(order):
    points = gray_mapping(order, "qam", normalize=True)
    width = order.bit_length() - 1
    levels = np.unique(points.real)
    edges = np.r_[-np.inf, (levels[:-1] + levels[1:]) / 2, np.inf]
    labels = np.arange(order)
    distances = np.vectorize(lambda x: int(x).bit_count())(labels[:, None] ^ labels)
    for db in (-2, 4, 10):
        sigma = 1 / np.sqrt(2 * width * 10**(db / 10))
        probabilities = 1.
        for axis in (points.real, points.imag):
            cdf = norm.cdf((edges - axis[:, None]) / sigma)
            probabilities = probabilities * np.diff(cdf)[:, np.searchsorted(levels, axis)]
        result = theoretical_error_rates(db, order, mode="qam")
        assert result["ser"] == pytest.approx(1 - np.trace(probabilities) / order)
        assert result["ber"] == pytest.approx(np.sum(distances * probabilities) / (order * width))


def test_counts_evm_and_theory():
    r = error_rates([0, 0, 0, 0], [1, 1, 0, 0], bits_per_symbol=2)
    assert r["bit_errors"] == 2 and r["symbol_errors"] == 1
    assert evm_rms([-1, 1], [1, -1]) == 2
    with pytest.raises(ValueError):
        error_rates([0], [0, 0])
    result = theoretical_error_rates([0, 10], 2, "pam")
    np.testing.assert_allclose(result["ber"], norm.sf(np.sqrt([2, 20])))


def test_three_signed_eye_heights_in_amplitude_order():
    # 电平按 00、01、10、11 交错出现，中眼交叠不能截到零。
    sent = np.tile([-3, -1, 3, 1], 2)
    volts = [.08, .28, .72, .50, .10, .51, .69, .52]
    np.testing.assert_allclose(eye_heights(sent, volts, points=[-3, -1, 1, 3]), [.18, -.01, .17])
    with pytest.raises(ValueError):
        eye_heights(sent[:3], volts[:3], points=[-3, -1, 1, 3])
    with pytest.raises(ValueError):
        eye_heights(sent, volts[:-1], points=[-3, -1, 1, 3])


def test_sensitivity_uses_adjacent_positive_log_rates_or_an_exact_measurement():
    result = receiver_sensitivity([-20, -18, -16, -14], [None, .01, .0001, 0], target_ber=.001)
    assert result["bracket_dbm"] == [-18, -16]
    assert result["sensitivity_dbm"] == pytest.approx(-17.)
    exact = receiver_sensitivity([-18, -16], [.001, 0], target_ber=.001)
    assert exact["status"] == "measured" and exact["sensitivity_dbm"] == -18
    with pytest.raises(ValueError):
        receiver_sensitivity([-18, -18], [.01, 0], target_ber=.001)


@pytest.mark.parametrize("rates, status", [
    ([None, None, None], "no_data"), ([.01, .003, .002], "above_range"),
    ([None, .0001, 0], "below_range"), ([.01, None, .0001], "gap"),
    ([.01, 0, 0], "zero_errors"), ([.01, .0001, .005], "ambiguous")])
def test_sensitivity_never_invents_a_crossing(rates, status):
    result = receiver_sensitivity([-20, -18, -16], rates, target_ber=.001)
    assert result["sensitivity_dbm"] is None and result["status"] == status
    if status != "no_data":
        measured = [x for x in rates if x is not None]
        assert result["ber_range"] == [min(measured), max(measured)]
