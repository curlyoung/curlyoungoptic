import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import constants, signal

from curlyoungoptic.field import optical_combiner
from curlyoungoptic.photodetector import direct_detection, photodiode, receiver_filter, tia

FS = 100e9
N = 200_000
QUIET = dict(ideal=False, dark_current=0, shot_noise="off")


def test_direct_detection_single_filter_and_noise():
    st = {}
    field = np.full(1024, .01j)
    volts, delay = direct_detection(field, sample_rate=FS, bandwidth=10e9,
                                    shot_noise="gaussian", load_resistance=50, seed=7, stages=st)
    current = photodiode(field, responsivity=.8, ideal=False, sample_rate=FS, dark_current=0.,
                         shot_noise="gaussian", load_resistance=50, seed=7)
    assert_allclose(volts, np.convolve(1000 * current, st["front"]))
    assert delay == 127 / FS


def test_photodiode_after_combiner():
    phi = np.arange(5) * np.pi / 2
    a = np.full(5, np.sqrt(.001))
    b = a * np.exp(1j * phi)
    assert_allclose(photodiode(b), .001)
    plus, minus = optical_combiner(a, b)
    assert_allclose(photodiode(plus) * 1000, [2, 1, 0, 1, 2], atol=1e-14)
    assert_allclose(photodiode(plus) + photodiode(minus), .002)


def test_ideal_four_levels_and_mode_shapes():
    # 两个正交分量承载不同比例的光功率，光场相位不影响独立探测。
    powers = np.array([.1, .3479, .6521, .9])
    field = np.sqrt(powers[:, None] * 1e-3) * np.array([.8, .6j])
    before = field.copy()
    i = photodiode(field, mode="independent", responsivity=.8)
    volts = np.array([.08, .27832, .52168, .72])
    assert_allclose(tia(i), volts[:, None]*[.64, .36])
    assert_allclose(tia(photodiode(field, mode="orthogonal", responsivity=.8)), volts)
    assert photodiode(field[:, :1]).shape == (4, 1)
    assert tia(photodiode(1j)) == 1000
    assert_allclose(field, before)
    with pytest.raises(ValueError, match="多列"):
        photodiode(field)


@pytest.mark.parametrize("bandwidth, gain_db", [(8e9, -1.18), (2.5e9, -12.06)])
def test_frontend_gain_at_half_symbol_rate(bandwidth, gain_db):
    stages = {}
    direct_detection(np.ones(64) * .01, sample_rate=640e9, bandwidth=bandwidth,
                     taps=257, stages=stages)
    _, response = signal.freqz(stages["front"], fs=640e9, worN=[5e9])
    assert_allclose(20 * np.log10(abs(response[0])), gain_db, atol=.01)


def test_saturation_after_mode_sum():
    field = np.full((3, 2), np.sqrt(.003))
    hard = dict(**QUIET, saturation="hard")
    assert_allclose(photodiode(field, mode="independent", **hard), .003)
    assert_allclose(photodiode(field, mode="orthogonal", **hard), .005)
    assert_allclose(photodiode(field, mode="orthogonal", saturation="soft", **QUIET),
                    .005 * np.tanh(1.2))
    assert_allclose(photodiode(field, mode="orthogonal", ideal=False, shot_noise="off"),
                    .006 + 5e-9, rtol=1e-12)


def test_voltage_saturation():
    opts = dict(ideal=False, voltage_min=0, voltage_max=.8, offset=.1)
    assert_allclose(tia([-.001, 0, .00072], saturation="hard", **opts), [0, .1, .8])
    x = np.array([-1, -.0001, -1e-10, 0, 1e-10, .0007, 1])
    y = tia(x, saturation="soft", **opts)
    assert np.all(np.diff(y) > 0)
    assert_allclose(y[[0, 1, 3, 5, 6]], [0, .1-.1*np.tanh(1), .1, .1+.7*np.tanh(1), .8])
    assert_allclose((y[4] - y[2]) / 2e-10, 1000)


@pytest.mark.parametrize("model", ["poisson", "gaussian"])
def test_dark_statistics(model):
    opts = dict(ideal=False, sample_rate=FS, seed=7, shot_noise=model)
    raw = photodiode(np.zeros(N), **opts)
    corrected = photodiode(np.zeros(N), subtract_dark=True, **opts)
    assert_allclose(raw - corrected, 5e-9)
    assert_allclose(raw.mean(), 5e-9, rtol=.025)
    assert_allclose(raw.var(), constants.e * FS * 5e-9, rtol=.025)
    if model == "poisson":
        counts = raw / (constants.e * FS)
        assert_allclose(counts, np.round(counts))
        assert_allclose(np.mean(raw == 0), np.exp(-5e-9/(constants.e * FS)), atol=.005)


def test_thermal_and_seed_isolation():
    options = dict(**QUIET, sample_rate=FS, load_resistance=50, shunt_resistance=150,
                   mode="independent", seed=8)
    state = np.random.get_state()
    noise = photodiode(np.zeros((N, 2)), **options)
    np.testing.assert_equal(state, np.random.get_state())
    assert_allclose(noise, photodiode(np.zeros((N, 2)), **options))
    assert_allclose(noise.var(axis=0), 4*constants.k*298.15*(1/50 + 1/150)*FS/2, rtol=.02)
    assert abs(np.corrcoef(noise.T)[0, 1]) < .01
    assert_allclose(photodiode(np.zeros(3), **QUIET), 0)


def test_tia_noise_equivalence():
    options = dict(ideal=False, sample_rate=FS, seed=42)
    density = np.sqrt((5e-12)**2 + 4*constants.k*298.15/1000)
    current = np.zeros(N)
    current.setflags(write=False)
    total = tia(current, total_noise=density, **options)
    parts = tia(current, noise_mode="components", amplifier_noise=5e-12,
                feedback_resistance=1000, **options)
    assert_allclose(total, parts)
    assert_allclose(total.var(), 1000**2*density**2*FS/2, rtol=.02)


@pytest.mark.parametrize("response", ["first_order", "gauss", "rect"])
@pytest.mark.parametrize("ratio", [.02, .1, .4])
def test_passband_and_impulse(response, ratio):
    b, a = receiver_filter(FS, FS*ratio, response=response)
    _, h = signal.freqz(b, a, worN=np.linspace(0, np.pi*2*ratio, 401))
    assert_allclose(abs(h[[0, -1]])**2, [1, .5], atol=1e-8)
    assert np.all(abs(h[:-1])**2 > .5)
    opts = dict(sample_rate=FS, bandwidth=FS*ratio, response=response)
    x = np.zeros(500)
    x[10] = 1
    if response == "rect":
        y = photodiode(x, **QUIET, **opts)
    else:
        y = tia(x, ideal=False, transimpedance=1, **opts)
    assert_allclose(y[:10], 0)
    assert_allclose(y.sum(), 1)
    if response != "first_order":
        assert np.argmax(y) == 137


@pytest.mark.parametrize("shot", ["poisson", "gaussian"])
def test_cascade_noise_and_gain(shot):
    opts = dict(sample_rate=FS, bandwidth=10e9, ideal=False, seed=11)
    i = photodiode(np.full(N, .01), response="gauss", dark_current=0, shot_noise=shot, **opts)
    v = tia(i, total_noise=6e-12, **opts)[512:]
    # 独立按两段冲激响应求等效噪声带宽，TIA 噪声只经过后一级。
    h = receiver_filter(FS, 10e9, response="gauss")[0]
    b, a = signal.butter(1, .2)
    g = signal.lfilter(b, a, np.r_[1., np.zeros(255)])
    variance = FS * (constants.e * 1e-4 * np.sum(np.convolve(h, g)**2)
                     + (6e-12)**2 / 2 * np.sum(g**2))
    assert_allclose(v.mean(), .1, atol=1e-5)
    assert_allclose(v.var(), 1e6 * variance, rtol=.04)


@pytest.mark.parametrize("call", [
    lambda: photodiode([]), lambda: photodiode([np.nan]),
    lambda: photodiode(1, responsivity=-1), lambda: photodiode([1], ideal=False),
    lambda: photodiode([1], **QUIET, load_resistance=-1),
    lambda: photodiode([1], **QUIET, shunt_resistance=10, temperature_c=-300),
    lambda: photodiode([1], ideal=False, dark_current=-1),
    lambda: tia([1j]), lambda: tia([1], ideal=False, total_noise=1, amplifier_noise=1),
    lambda: tia([1], ideal=False, noise_mode="components", total_noise=1),
    lambda: tia([1], ideal=False, saturation="soft", voltage_min=0, voltage_max=1),
    lambda: receiver_filter(FS, FS/2, response="rect"),
    lambda: receiver_filter(FS, 1, response="gauss", taps=3),
    lambda: receiver_filter(FS, 1e9, response="rect", taps=8),
])
def test_invalid_inputs(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def test_linear_limit_and_cascade_seed():
    field = np.array([0, .1j, .01 + .02j])
    ideal_current = photodiode(field)
    assert_allclose(tia(photodiode(field, **QUIET), ideal=False), tia(ideal_current))
    opts = dict(ideal=False, sample_rate=FS, seed=5)
    i = photodiode(np.zeros(N), **opts)
    v = tia(np.zeros(N), total_noise=1e-12, **opts)
    assert abs(np.corrcoef(i, v)[0, 1]) < .01


def test_dark_and_thermal_after_filter():
    opts = dict(ideal=False, sample_rate=FS, seed=6, load_resistance=50,
                shot_noise="off", bandwidth=10e9)
    i = photodiode(np.zeros(N), **opts)[512:]
    h, _ = receiver_filter(FS, 10e9, response="rect")
    expected = 4 * constants.k * 298.15 / 50 * (FS / 2) * np.dot(h, h)
    assert_allclose(i.var(), expected, rtol=.03)
