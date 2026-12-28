import numpy as np
import pytest
from scipy.constants import h

from curlyoungoptic.amplifier import edfa


def test_ideal_gain_compensates_field_loss_without_changing_phase_or_input():
    source = np.array([0., .01j, -.02+.03j])[:, None]
    attenuated = source / 10
    attenuated.setflags(write=False)
    out = edfa(attenuated, sample_rate=80e9, gain_db=20., noise_figure_db=None)
    np.testing.assert_allclose(out, source)
    np.testing.assert_array_equal(attenuated, source / 10)


def test_per_polarization_ase_is_absolute_and_independent_of_input_power():
    fs, fc = 640e9, 193.1e12
    settings = dict(sample_rate=fs, gain_db=10., noise_figure_db=4.5, carrier_frequency=fc, seed=789)
    dark = np.zeros((65536, 2))
    noise = edfa(dark, **settings)
    output = edfa(dark + .01j, **settings)
    np.testing.assert_allclose(output - noise, .01j * np.sqrt(10.))
    # 分别检查两偏振的 I、Q 功率，并检查四路之间的互相关。
    nsp = (10 * 10**.45 - 1) / (2 * (10 - 1))
    power = 9 * nsp * h * fc * fs
    components = np.column_stack((noise.real, noise.imag)) / np.sqrt(power/2)
    np.testing.assert_allclose(components.mean(axis=0), 0, atol=.02)
    np.testing.assert_allclose(np.cov(components.T), np.eye(4), atol=.025)


@pytest.mark.parametrize("settings", [dict(gain_db=0), dict(noise_figure_db=2.9),
                                      dict(carrier_frequency=np.inf), dict(sample_rate=0)])
def test_invalid_amplifier_parameters(settings):
    with pytest.raises(ValueError):
        edfa([0j], **(dict(sample_rate=80e9) | settings))
