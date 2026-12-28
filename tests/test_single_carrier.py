import numpy as np
import pytest

from _baseband import packet
from curlyoungoptic.electrical import ElectricalLink
from curlyoungoptic.filter import shape_rrc
from curlyoungoptic.single_carrier import Burst, decode_burst, receive_qpsk
from curlyoungoptic.synchronization import fit_gain


@pytest.mark.parametrize("ppm,gain", [(-100, .5j), (100, -.8), (0, .6+.4j)])
def test_unknown_frame_gain_and_timing(ppm, gain):
    x, fmt, bits = packet(31, prefix=4991, count=1000)
    link = ElectricalLink(8000, 8, 1500, 16, .5)
    record = link.transmit(shape_rrc(x), start=5.6, ppm=ppm, gain=gain)
    data = record["samples"]
    before = data.copy()
    result = receive_qpsk(data, fmt, 8000)
    assert result["success"]
    np.testing.assert_array_equal(data, before)
    np.testing.assert_array_equal(result["bits"], bits)
    assert abs(result["gain"]-gain) < .02
    assert not fmt.training.flags.writeable


@pytest.mark.parametrize("fault,reason", [("missing", "low_correlation"),
                                          ("truncated", "low_correlation"),
                                          ("duplicate", "ambiguous_peak")])
def test_corrupt_training_rejected(fault, reason):
    x, fmt, _ = packet(11, prefix=900, fault=fault)
    r = decode_burst(dict(symbols=x, symbol_positions=np.arange(len(x))), fmt, 1)
    assert r["reason"] == reason and not r["success"] and "bits" not in r


def test_training_only_and_frame_boundaries():
    x, fmt, _ = packet(11, prefix=30, count=256, training=128)
    for n, failure in [(60, "insufficient_samples"), (200, "short_frame")]:
        assert decode_burst(dict(symbols=x[:n], symbol_positions=np.arange(n)), fmt, 1)["reason"] == failure
    assert fit_gain(.5j*fmt.training, fmt.training) == .5j
    with pytest.raises(ValueError):
        Burst([1, 0], 12)


def test_training_frequency_fit_and_search():
    x, form, bits = packet(2, prefix=97, training=512, count=2000)
    t = np.arange(len(x))*8.0003
    y = x*np.exp(2j*np.pi*.008*t/8)
    stream = dict(symbols=y, symbol_positions=t)
    assert not decode_burst(stream, form, 8, correct_frequency=True)["success"]
    out = decode_burst(stream, form, 8, correct_frequency=True, candidates=(-.008, 0, .008))
    np.testing.assert_array_equal(out["bits"], bits)
    assert out["frequency_hz"] == pytest.approx(.008)
