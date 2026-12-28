import numpy as np
import pytest
from numpy.testing import assert_allclose

from _imdd import TransmitterConfig, transmit_pam4
from curlyoungoptic.converter import dac
from curlyoungoptic.field import field_to_power
from curlyoungoptic.modulation import gray_mapping
from curlyoungoptic.transmitter import intensity_transmitter


def test_outer_drive_and_inner_only_block():
    cfg = TransmitterConfig(dac_bits=None)
    st = {}
    tx = transmit_pam4(np.repeat([-3, -1, 1, 3], 64), cfg, stages=st)
    assert tx["simulation_rate"] == 640e9
    assert_allclose(tx["timebase"]["first_symbol_seconds"] * 80e9, 72.4375)
    centers = np.arange(32, 256, 64) + 9
    drive = st["drive"]
    # 每段取一个完整符号周期的均值，消除有限长 RRC 连码微小纹波。
    means = [drive[k*64:(k+1)*64].mean() for k in centers]
    assert_allclose(means, cfg.amplitude * np.array([-1, -1/3, 1/3, 1]))
    assert_allclose(field_to_power(tx["field"][centers*64])*1e3,
                    [.1, .3479, .6521, .9], atol=.002)
    inner = transmit_pam4([-1, 1], cfg)
    assert inner["gain"] == tx["gain"]


def test_invalid_transmitter_inputs():
    with pytest.raises(TypeError):
        transmit_pam4([1j])
    with pytest.raises(ValueError):
        transmit_pam4([1], TransmitterConfig(amplitude=0))
    with pytest.raises(ValueError, match="4-PAM"):
        transmit_pam4([-3, -1, 0, 3])
    with pytest.raises(ValueError):
        transmit_pam4([1], TransmitterConfig(simulation_sps=63))


@pytest.mark.parametrize("order", [2, 4, 8])
def test_arbitrary_drive_with_time_varying_source(order):
    x = gray_mapping(order, "pam", normalize=True)*.13
    optical = .041*np.exp(1j*np.arange(order)*.17)
    tx = intensity_transmitter(x, optical_field=optical, simulation_rate=120e9,
                               v_pi=4., bias=-2., extinction_db=20.)
    angle = np.pi*(x-2)/8
    expected = optical*(np.cos(angle)+.1j*np.sin(angle))/np.sqrt(1.01)
    assert_allclose(tx["field"], expected)


def test_optional_dac_runs_once_and_retains_full_response():
    x = np.linspace(-1.4, 1.4, 29)
    saved = x.copy()
    rate = 72e9
    settings = dict(sample_rate=24e9, bits=9, volts_per_unit=.8, bandwidth=9e9, filter_taps=31)
    st = {}
    first = intensity_transmitter(x, optical_field=1j, simulation_rate=rate, dac_options=settings, stages=st)
    ref = dac(x, simulation_rate=rate, **settings)
    again = intensity_transmitter(ref["samples"], optical_field=1j, simulation_rate=rate)
    np.testing.assert_array_equal(first["field"], again["field"])
    np.testing.assert_array_equal(st["drive"], ref["samples"])
    assert len(st["drive"]) == len(x)*3+30
    assert first["dac_delay_seconds"] == 15/rate
    assert first["dac_clip"] == ref["clipped_fraction"] > 0
    np.testing.assert_array_equal(x, saved)
