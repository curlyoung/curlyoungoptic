import numpy as np
import pytest

from curlyoungoptic.delivery import occupied_band, power_spectrum, score_qpsk
from curlyoungoptic.single_carrier import qpsk


def test_delivery_weights_and_excludes_missing_and_misplaced():
    d, b = qpsk(3, 5)
    good = score_qpsk(b, dict(success=True, symbols=d, bits=b))
    r = dict(success=True, valid=np.array([True, False, False]), symbols=d/2, bits=b[:2])
    partial = score_qpsk(b, r)
    missing = score_qpsk(b, dict(success=False))
    misplaced = score_qpsk(b, r, aligned=False)
    assert missing.ber is None and misplaced.evm is None
    v = good+partial+missing+misplaced
    assert v.evm == .25
    assert (v.decided, v.missing, v.intact_bits, v.errors) == (8, 16, 6, 0)
    assert (v.rejected, v.misplaced, v.accepted) == (1, 1, 2)
    assert v.rates(.5) == (16., 16., 12.)
    assert missing.status(dict(reason="weak_header")) == "weak_header"
    assert misplaced.status(r) == "wrong_start" and partial.status(r) == "accepted"
    with pytest.raises(ValueError):
        v.status(r)
    with pytest.raises(ValueError):
        v.rates(0.)


def test_band_is_contiguous_and_does_not_wrap():
    f = np.fft.fftfreq(8, 1/8)
    p = np.zeros(8)
    p[[3, 4]] = (.49, .51)
    assert occupied_band(f, p) == (-4.5, 3.5)
    assert occupied_band(f, p, .5) == (-4.5, -3.5)
    with pytest.raises(ValueError):
        occupied_band(f, np.zeros(8))


def test_welch_power_band_and_negative_frequency():
    x = np.exp(-2j*np.pi*.125*np.arange(4096))
    f, p = power_spectrum(x, 4096)
    assert p.sum() == pytest.approx(1)
    assert occupied_band(f, p) == (-513.5, -510.5)


@pytest.mark.parametrize("n", [71, 4096, 8217])
def test_two_polarization_spectrum_is_sum_of_column_powers(n):
    x = np.exp(2j*np.pi*.125*np.arange(n))
    y = .4*np.conj(x)-x
    f, p = power_spectrum(np.column_stack([x, y]), 32e9)
    g, px = power_spectrum(x, 32e9)
    _, py = power_spectrum(y, 32e9)
    np.testing.assert_array_equal(f, g)
    np.testing.assert_allclose(p, px+py, rtol=2e-14, atol=1e-30)
    with pytest.raises(ValueError):
        power_spectrum(np.empty((n, 0)), 32e9)
