import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from _imdd import ReceiverConfig, receive_pam4, transmit_pam4
from curlyoungoptic.baseband import symbol_coordinates, symbol_voltages
from curlyoungoptic.fiber import propagate_linear_fiber
from curlyoungoptic.modulation import calibrate_levels, detect_symbols, modulate_gray
from curlyoungoptic.performance import eye_heights
from curlyoungoptic.receiver import direct_receiver
from curlyoungoptic.source import ints_to_bits


def test_independent_adc_and_zero_fiber():
    tx = transmit_pam4(np.repeat([-3, -1, 1, 3], 64))
    cfg = ReceiverConfig(sps=4, adc_hz=12e9)
    field = propagate_linear_fiber(tx["field"], tx["simulation_rate"], length_km=0)
    direct = receive_pam4(tx["field"], cfg, **tx["timebase"])
    via = receive_pam4(field, cfg, **tx["timebase"])
    for key in ("adc", "matched", "adc_start", "start", "delay_seconds"):
        assert_array_equal(direct[key], via[key])
    assert_allclose([direct["adc_start"], direct["start"]], [48.21875, 80.21875])
    assert_allclose(symbol_voltages(direct, 4, np.arange(32, 256, 64)), [.08, .27832, .52168, .72], atol=.001)


def test_external_field_no_tx_metadata():
    field = np.full(4096, .01j)
    cfg = ReceiverConfig(sps=6, adc_bits=None, adc_hz=None)
    rx = receive_pam4(field, cfg, symbol_rate=10e9, simulation_sps=64)
    assert rx["adc"].size == (4095 + 256) * 6 // 64 + 1
    assert_allclose(rx["adc"][30:-30], .08)
    assert rx["adc_start"] == 12


def test_adc_drift_is_excluded_from_nominal_start():
    cfg = ReceiverConfig(adc_offset=.2, adc_ppm=100)
    rx = receive_pam4(np.full(8192, .01j), cfg, symbol_rate=10e9, simulation_sps=64)
    assert rx["start"] == pytest.approx(88)
    k = np.array([0, 16, 64])
    q = symbol_coordinates(rx, 8, rx["start"] + k * 8)
    np.testing.assert_allclose(q, .2 + (3 + k) / 1.0001 - 3)
    with pytest.raises(ValueError):
        symbol_coordinates(rx, 8, 0)


def test_four_level_voltage_calibration_and_gray_round_trip():
    # 按电压递增的顺序训练，随后覆盖所有 64 种连续三个符号的组合。
    labels = np.repeat([0, 1, 3, 2], 64)
    tx = transmit_pam4(np.repeat([-3, -1, 1, 3], 64))
    rx = receive_pam4(tx["field"], **tx["timebase"])
    k = np.arange(256)
    keep = k[(k % 64 >= 16) & (k % 64 < 48)]
    levels, thresholds = calibrate_levels(symbol_voltages(rx, 8, keep), labels[keep], order=4)
    assert_array_equal(np.argsort(levels), [0, 1, 3, 2])
    assert_allclose(thresholds, [.17916, .4, .62084], atol=.001)
    with pytest.raises(ValueError, match="超出记录"):
        symbol_voltages(rx, 8, [-1000])

    bits = ints_to_bits(np.arange(64), 6).ravel()
    symbols = modulate_gray(bits, 4, "pam")
    tx = transmit_pam4(np.pad(symbols, 32, mode="edge"))
    rx = receive_pam4(tx["field"], **tx["timebase"])
    volts = symbol_voltages(rx, 8, 32 + np.arange(symbols.size))
    detected = detect_symbols(volts, levels)["labels"]
    assert_array_equal(ints_to_bits(detected, 2).ravel(), bits)


@pytest.mark.parametrize("order", [2, 8])
def test_arbitrary_label_count_and_signed_eye_height(order):
    points = np.linspace(-2., 3., order)
    labels = np.arange(order)[::-1]
    observations = np.repeat(points[labels], 2) + np.tile([-.1, .1], order)
    levels, boundaries = calibrate_levels(observations, np.repeat(labels, 2), order=order)
    assert_allclose(levels, points, atol=1e-14)
    assert_allclose(boundaries, (points[:-1]+points[1:])/2, atol=1e-14)
    sent = np.repeat(points[labels], 2)
    assert_allclose(eye_heights(sent, observations, points=points), np.diff(points)-.2)
    with pytest.raises(ValueError):
        calibrate_levels(observations, np.repeat(labels, 2), order=order+1)


def test_direct_receiver_preserves_unfiltered_voltage_and_adc_grid():
    x = np.linspace(.002, .02, 96)*np.exp(1j*np.arange(96)*.2)
    st = {}
    cfg = dict(sample_rate=32e9, simulation_rate=128e9, bits=None)
    record = direct_receiver(x, adc_options=cfg, responsivity=.68, transimpedance=300., stages=st)
    assert record["sample_rate"] == 32e9
    assert record["filter_delay_seconds"] == record["front_delay_seconds"] == 0.
    assert_allclose(record["samples"], 300*.68*abs(x[::4])**2)
    assert_allclose(st["current"], .68*abs(x)**2)
    assert "matched" not in record and "sample_count" not in cfg


def test_independent_pd_and_tia_settings_reach_the_adc():
    stages = {}
    optical = np.sqrt([0., .0001, .0004, .001])
    rx = direct_receiver(optical, adc_options=dict(sample_rate=10., simulation_rate=10., bits=None),
                         pd=dict(responsivity=1., saturation="hard", saturation_current=.0005),
                         amplifier=dict(ideal=False, transimpedance=1000., saturation="hard",
                                        voltage_min=-1., voltage_max=.45), stages=stages)
    assert_allclose(stages["current"], [0., .0001, .0004, .0005])
    assert_allclose(rx["samples"], [0., .1, .4, .45])
