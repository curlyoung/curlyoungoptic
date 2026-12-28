import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from curlyoungoptic.converter import adc, dac, four_adc, jitter_offsets


def test_voltage_scale_and_midrise_codes():
    options = dict(sample_rate=8, simulation_rate=64, bits=3, volts_per_unit=0.25)
    tx = dac([1.2, -1.2, 4], **options)
    np.testing.assert_array_equal(tx["codes"], [5, 2, 7])
    np.testing.assert_allclose(tx["samples"][::8], [0.375, -0.375, 0.875])
    assert tx["clipped_fraction"] == pytest.approx(1 / 3)
    rx = adc(tx["samples"], sample_count=3, **options)
    np.testing.assert_array_equal(rx["codes"], tx["codes"])
    np.testing.assert_allclose(rx["samples"], [1.5, -1.5, 3.5])
    assert rx["clipped_fraction"] == 0


@pytest.mark.parametrize("scale", [0, -1, np.inf, np.nan, True])
def test_invalid_voltage_scale(scale):
    options = dict(sample_rate=8, simulation_rate=64, volts_per_unit=scale)
    with pytest.raises(ValueError):
        dac([0], **options)
    with pytest.raises(ValueError):
        adc([0], sample_count=1, **options)


def test_midrise_limits_and_hold():
    r = dac([-1.2, -1., 0., 1.], sample_rate=8, simulation_rate=64, bits=3)
    np.testing.assert_array_equal(r["codes"], [0, 0, 4, 7])
    np.testing.assert_allclose(r["samples"], np.repeat([-.875, -.875, .125, .875], 8))
    assert r["clipped_fraction"] == .5


@pytest.mark.parametrize("start,ppm", [(0, 0), (.01, 100), (.02, -100)])
def test_adc_sampling(start, ppm):
    t = np.arange(128) / 64
    x = .7 * np.exp(2j * np.pi * t)
    r = adc(x, sample_rate=8, simulation_rate=64, sample_count=15, start_time=start, clock_ppm=ppm, bits=None)
    times = start + np.arange(15) / (8 * (1 + ppm * 1e-6))
    np.testing.assert_allclose(r["samples"], CubicSpline(t, x)(times))
    np.testing.assert_allclose(r["times"], times)


def test_adc_step_has_continuous_time_and_uses_last_valid_sample():
    # 前四个间隔为 1/8 s，后两个间隔为 1/4 s。
    t = np.arange(65) / 64
    rx = adc(t, sample_rate=8, simulation_rate=64, sample_count=None,
             clock_step=(4, -500000), bits=None)
    expected = [0, .125, .25, .375, .5, .75, 1]
    np.testing.assert_allclose(rx["times"], expected)
    np.testing.assert_allclose(rx["samples"], expected)
    with pytest.raises(ValueError):
        adc(t, sample_rate=8, simulation_rate=64, sample_count=8, clock_step=(4, -500000))


def test_adc_limits_and_enob():
    with pytest.raises(ValueError):
        adc(np.ones(8), sample_rate=8, simulation_rate=8, sample_count=9)
    with pytest.raises(ValueError):
        dac([0], sample_rate=8, simulation_rate=64, bits=4, enob=5)
    x = np.zeros(10000)
    r = dac(x, sample_rate=8, simulation_rate=8, bits=12, enob=6, seed=25)
    assert np.var(r["samples"]) == pytest.approx(4 * (2**-12 - 2**-24) / 12, rel=.05)


def test_irregular_edges_and_fir_tail():
    x = np.array([.25, -.5, .75])
    r = dac(x, sample_rate=7, simulation_rate=64, bits=None, jitter_rms=.002, seed=25)
    indices = np.searchsorted(r["update_times"], r["times"], side="right") - 1
    np.testing.assert_array_equal(r["samples"], x[indices])
    low = dac(x, sample_rate=8, simulation_rate=64, bandwidth=2, filter_taps=17)
    assert low["samples"].size == 40
    assert low["filter_delay_seconds"] == 8 / 64


def test_complex_codes_and_input_preservation():
    wave = np.array([1 - 1j, 0j, -2 + 2j, .5 - .5j])
    original = wave.copy()
    tx = dac(wave[::-2], sample_rate=2, simulation_rate=4, bits=2)
    rx = adc(wave, sample_rate=2, simulation_rate=4, start_time=.25, sample_count=2, bits=2)
    for result in (tx, rx):
        assert result["codes"].dtype == np.uint32
        assert result["filter_delay_seconds"] == 0
    np.testing.assert_array_equal(tx["codes"], [[3, 1], [2, 2]])
    np.testing.assert_array_equal(rx["codes"], [[2, 2], [3, 1]])
    np.testing.assert_array_equal(rx["samples"], [.25 + .25j, .75 - .25j])
    np.testing.assert_array_equal(wave, original)


def test_empty_complex_adc():
    result = adc(np.ones(8, complex), sample_rate=3, simulation_rate=8, start_time=.01, sample_count=0)
    assert result["samples"].shape == result["times"].shape == (0,)
    assert result["codes"].shape == (0, 2)
    assert result["clipped_fraction"] == 0


def test_noninteger_hold_switches_at_exact_edge():
    result = dac([.25, .5, .75, 1.], sample_rate=2, simulation_rate=3, bits=None)
    np.testing.assert_array_equal(result["samples"], [.25, .25, .5, .75, .75, 1.])


def test_adc_short_record_and_default_start():
    result = adc([.25], sample_rate=8, simulation_rate=8, sample_count=1, bits=None)
    np.testing.assert_array_equal(result["times"], [0.])
    np.testing.assert_array_equal(result["samples"], [.25])
    with pytest.raises(ValueError, match="三次样条"):
        adc([0., .5], sample_rate=8, simulation_rate=8, sample_count=1, start_time=.01)


def test_adc_includes_last_grid_point():
    result = adc([0., .1, .2, .3], sample_rate=10, simulation_rate=10,
                 start_time=.1, sample_count=3, bits=None)
    np.testing.assert_array_equal(result["times"], [.1, .2, .3])
    np.testing.assert_array_equal(result["samples"], [.1, .2, .3])


def test_four_axis_no_implicit_jitter():
    x = np.column_stack((np.linspace(-.4, .4, 10), np.linspace(-.1, .2, 10)*(1+1j)))
    rx = four_adc(x, sample_rate=1., simulation_rate=1., sample_count=10, bits=None)
    np.testing.assert_array_equal(rx["offsets"], np.zeros((10, 4)))
    np.testing.assert_array_equal(rx["samples"], x)
    with pytest.raises(ValueError, match="公共"):
        jitter_offsets(8, "mixed", rms=.01)
