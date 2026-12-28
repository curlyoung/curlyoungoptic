import numpy as np
import pytest
from numpy.testing import assert_array_equal

from _baseband import device_waveform, pam_observations
from curlyoungoptic.baseband import eye_samples, symbol_coordinates, symbol_voltages
from curlyoungoptic.modulation import demodulate_gray
from curlyoungoptic.performance import evm_rms


def test_voltage_scale_applied_once_per_converter():
    stages = {}
    options = dict(bits=None, bandwidth=None)
    link = dict(dac_options=options, adc_options=options)
    symbols = [1, -1] * 10
    matched, _, _ = device_waveform(symbols, volts_per_unit=0.3, stages=stages, **link)
    np.testing.assert_allclose(stages["dac"]["samples"][::8], 0.3 * stages["shaped"])
    np.testing.assert_allclose(stages["adc"]["samples"], stages["shaped"][4:])
    reference, _, _ = device_waveform(symbols, volts_per_unit=1, **link)
    np.testing.assert_allclose(matched, reference, atol=1e-14)


def test_nominal_start_independent_of_adc_errors():
    for offset, ppm in [(0, 0), (.2, 100), (-.2, -100)]:
        _, start, _ = device_waveform([1, -1] * 50, offset=offset, ppm=ppm)
        assert start == 140.4375
    _, start, _ = device_waveform([1, -1], simulation_sps=128, adc_options={"bandwidth": None})
    assert start == 132.46875


@pytest.mark.parametrize("adc_options,rms", [
    (None, 0.030553),
    ({"bandwidth": 450}, 0.385969),
])
def test_known_index_device_chain(adc_options, rms):
    data = pam_observations(settling_count=16384, evaluation_count=4096,
                            offset=0.2, ppm=100, adc_options=adc_options)
    tx, rx = data["transmitted"], data["received"]
    assert data["clipping"] == (0, 0)
    assert tx.size == rx.size == data["positions"].size == 4096
    assert data["bits"].size == 8192
    assert np.sqrt(np.mean((rx - tx)**2)) == pytest.approx(rms, abs=5e-7)
    assert evm_rms(tx, rx) == pytest.approx(rms / np.sqrt(np.mean(tx**2)), abs=5e-7)
    np.testing.assert_array_equal(demodulate_gray(tx, 4, "pam"), data["bits"])
    if adc_options is None:
        np.testing.assert_array_equal(demodulate_gray(rx, 4, "pam"), data["bits"])


def test_unexpected_integer_shift_is_not_scored():
    with pytest.raises(RuntimeError, match="符号错位"):
        pam_observations(settling_count=256, evaluation_count=128, offset=1, ppm=0)


def test_empty_evaluation_window():
    with pytest.raises(ValueError, match="评价段"):
        pam_observations(settling_count=256, evaluation_count=0, offset=0, ppm=0)


def test_known_symbol_times_account_for_adc_clock_and_digital_delay():
    # 以线性斜坡直接读出样本坐标，物理时刻 1 和 2 秒对应 ADC 索引 2 和 6。
    rx = dict(matched=np.arange(15.), adc_times=.5 + np.arange(10)/4,
              sample_rate=2., adc_start=2., start=5.)
    np.testing.assert_allclose(symbol_voltages(rx, 2, [0, 1]), [5., 7.])
    actual = symbol_voltages(rx, 2, [0, 1], use_adc_times=True)
    np.testing.assert_allclose(actual, [5., 9.])
    np.testing.assert_allclose(symbol_coordinates(rx, 2, actual), [0., 1.])
    with pytest.raises(ValueError):
        symbol_voltages(rx, 2, 2, use_adc_times=True)


def test_eye_windows_share_samples_and_match_the_decision_times():
    rx = dict(matched=np.sin(np.arange(96) / 5), start=6.4375)
    k = np.arange(2, 9)
    centers, offsets, windows = eye_samples(rx, 8, k, 4, steps=32)
    assert windows.shape == (65, 4)
    assert_array_equal(offsets, np.linspace(-1, 1, 65))
    assert_array_equal(centers, symbol_voltages(rx, 8, k))
    assert_array_equal(windows[32], centers[:4])
    assert_array_equal(windows[32:, :-1], windows[:33, 1:])
    assert_array_equal(windows, symbol_voltages(rx, 8, k[:4] + offsets[:, None]))


def test_eye_windows_on_two_channels_and_a_different_grid():
    wave = np.arange(96.)[:, None]*[1., -1j]
    rx = dict(matched=wave, start=8.)
    k = np.arange(2, 8)
    centers, offsets, windows = eye_samples(rx, 8, k, 3, steps=4)
    assert windows.shape == (9, 3, 2)
    assert_array_equal(centers, wave[8+8*k])
    assert_array_equal(windows, wave[(8+8*(k[:3]+offsets[:, None])).astype(int)])
    with pytest.raises(ValueError, match="间隔"):
        eye_samples(rx, 8, k, 3, steps=0)
    with pytest.raises(ValueError, match="超出记录"):
        symbol_voltages(rx, 8, [12])
