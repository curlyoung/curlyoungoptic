import numpy as np
import pytest

from curlyoungoptic.channel import add_noise_density
from curlyoungoptic.electrical import ElectricalLink


def test_per_axis_clipping_before_quantization():
    link = ElectricalLink(8, 4, None, 0, 1., None, None, 1., .6)
    x = np.array([1+.7j, -1-.6j, .1-.2j, 1.2+.3j])
    r = link.transmit(x)
    assert r["dac_clip"] == (.5, 0.)
    assert r["adc_clip"] == (.75, .25)
    np.testing.assert_allclose(r["clipping"], [.25, .5])


def test_noise_floor_in_silence_and_grid_scaling():
    x = np.zeros(100000)
    noise = add_noise_density(x, .002, 10, seed=5)
    np.testing.assert_allclose(add_noise_density(x+1, .002, 10, seed=5)-1, noise, atol=3e-16)
    assert np.mean(abs(noise)**2) == pytest.approx(.02, rel=.01)
    np.testing.assert_allclose(add_noise_density(x, .002, 40, seed=5), 2*noise)
    with pytest.raises(ValueError):
        add_noise_density(x, -1, 10)


def test_causal_echo_and_delay():
    x = np.r_[.4j, np.zeros(14)]
    for grid in [2, 4, 8]:
        link = ElectricalLink(1, grid, None, 0, 1., None, None)
        r = link.transmit(x, echo=.5)
        assert r["delay_seconds"] == (grid-1)/(2*grid)
        np.testing.assert_allclose(r["samples"], np.pad(x, (0, 4))+.5*np.pad(x, (4, 0)))
