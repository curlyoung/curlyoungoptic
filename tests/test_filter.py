import numpy as np
import pytest
from scipy import signal

from curlyoungoptic.filter import filter_coefficients


@pytest.mark.parametrize("alpha", [0.125, 0.25, 0.5, 1.0])
def test_rrc_formula_and_limits(alpha):
    h = filter_coefficients("rrc", 8, 16, alpha, normalize="none")
    t = np.arange(-64, 65) / 8
    x = 4 * alpha * t
    regular = (t != 0) & (abs(x) != 1)
    u, v = t[regular], x[regular]
    expected = (np.sin(np.pi * (1 - alpha) * u) + v * np.cos(np.pi * (1 + alpha) * u))
    expected /= np.pi * u * (1 - v**2)
    np.testing.assert_allclose(h[regular], expected, atol=1e-14)
    assert h[64] == pytest.approx(1 + alpha * (4 / np.pi - 1))
    angle = np.pi / (4 * alpha)
    limit = alpha / np.sqrt(2) * (
        (1 + 2 / np.pi) * np.sin(angle) + (1 - 2 / np.pi) * np.cos(angle)
    )
    np.testing.assert_allclose(h[abs(x) == 1], limit, atol=1e-14)


@pytest.mark.parametrize("mode", ["rc", "rrc"])
def test_zero_rolloff(mode):
    h = filter_coefficients(mode, 5, 4, 0, normalize="none")
    np.testing.assert_allclose(h, np.sinc(np.arange(-10, 11) / 5))


@pytest.mark.parametrize("mode", ["rc", "rrc", "duobinary"])
def test_normalization(mode):
    assert filter_coefficients(mode=mode).sum() == pytest.approx(1)
    h = filter_coefficients(mode, normalize="energy")
    assert np.vdot(h, h) == pytest.approx(1)


def test_matched_rrc_symbol_samples():
    h = filter_coefficients("rrc", 8, 16, 0.25, normalize="energy")
    response = signal.convolve(h, h[::-1].conj())
    assert np.argmax(response) == 128
    assert response[128] == pytest.approx(1)
    np.testing.assert_allclose(response[::8], np.eye(33)[16], atol=6e-4)
