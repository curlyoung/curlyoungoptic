import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from curlyoungoptic.field import field_to_power, optical_combiner, power_to_field, voa


def test_scalar_field_and_quadrants():
    assert power_to_field(0) == 0j
    assert isinstance(power_to_field(1), complex)
    assert isinstance(field_to_power(1j), float)
    p = np.full(4, 1e-3)
    phase = np.arange(4) * np.pi / 2
    wave = power_to_field(p, phase)
    assert_allclose(wave, np.sqrt(.001) * np.array([1, 1j, -1, -1j]), atol=1e-17)
    assert_allclose(field_to_power(wave), p)
    assert_allclose(field_to_power(wave[::2].mean()), 0, atol=1e-34)
    assert_allclose(field_to_power(wave[::2]).mean(), .001)


def test_conversion_is_pointwise_and_only_broadcasts_scalar_phase():
    power = np.array([[0, 1], [4, 9], [16, 25]])
    original = power.copy()
    field = power_to_field(power, np.pi / 2)
    assert field.shape == power.shape and field.dtype == np.complex128
    assert_allclose(field, 1j * np.sqrt(power), atol=1e-15)
    assert_array_equal(field_to_power(field), original)
    assert_array_equal(power, original)
    assert_array_equal(field_to_power([3+4j, 0, -2j]), [25, 0, 4])
    for p, phi in [(1., [0., 1.]), (power, [1, 2]), (power, np.zeros((3, 1)))]:
        with pytest.raises(ValueError):
            power_to_field(p, phi)


@pytest.mark.parametrize("loss, power_ratio", [(0, 1), (10, .1), (20, .01), (20*np.log10(2), .25)])
def test_voa_preserves_phase_and_scales_power(loss, power_ratio):
    x = np.array([[0, 1j], [-1 + 1j, 3 - 4j]])
    before = x.copy()
    y = voa(x, attenuation_db=loss)
    assert y.shape == x.shape and not np.shares_memory(x, y)
    assert_array_equal(x, before)
    assert_allclose(abs(y)**2, abs(x)**2 * power_ratio, rtol=1e-14)
    assert_allclose(np.angle(y[x != 0]), np.angle(x[x != 0]))
    assert_allclose(voa(1j, attenuation_db=loss), 1j * np.sqrt(power_ratio))


def test_voa_cascade():
    x = np.array([1, 2j, -3])
    assert_array_equal(voa(x), x)
    assert_allclose(voa(voa(x, attenuation_db=3), attenuation_db=7),
                    voa(x, attenuation_db=10))


def test_combiner_ports_keep_field_sign_and_phase():
    assert_allclose(optical_combiner(1, 0), [np.sqrt(.5)] * 2)
    assert_allclose(optical_combiner(0, 1j), np.array([1j, -1j]) / np.sqrt(2))
    a = np.full(4, np.sqrt(.001))
    b = a * np.array([1, 1j, -1, -1j])
    plus, minus = optical_combiner(a, b)
    assert_allclose(abs(plus)**2 * 1e3, [2, 1, 0, 1], atol=1e-15)
    assert_allclose(abs(minus)**2 * 1e3, [0, 1, 2, 1], atol=1e-15)
    plus, minus = optical_combiner(a, b / 2)
    assert_allclose(abs(plus)**2 * 1e3, [1.125, .625, .125, .625])
    assert_allclose(abs(minus)**2 * 1e3, [.125, .625, 1.125, .625])


def test_combiner_conserves_power_for_each_sample_and_channel():
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal((2, 257, 2)) + 1j * rng.standard_normal((2, 257, 2))
    plus, minus = optical_combiner(a, b)
    assert_allclose(abs(plus)**2 + abs(minus)**2, abs(a)**2 + abs(b)**2, rtol=2e-15)
    assert_allclose(optical_combiner(plus, minus), (a, b), atol=2e-15)
    with pytest.raises(ValueError):
        optical_combiner(a, 1)
    with pytest.raises(ValueError):
        optical_combiner(a, b[:, :1])


@pytest.mark.parametrize("invalid", [[], [np.inf], [np.nan], np.zeros((1, 2, 1))])
def test_bad_field_shapes_and_values(invalid):
    with pytest.raises(ValueError):
        power_to_field(invalid)
    with pytest.raises(ValueError):
        field_to_power(invalid)
    with pytest.raises(ValueError):
        voa(invalid)
    with pytest.raises(ValueError):
        optical_combiner(invalid, invalid)


def test_invalid_power_phase_and_loss():
    for value in [-1, np.nan, np.inf]:
        with pytest.raises(ValueError):
            power_to_field(value)
        with pytest.raises(ValueError):
            voa(1, attenuation_db=value)
    with pytest.raises(ValueError):
        voa(1, attenuation_db=[3])
    with pytest.raises(ValueError):
        power_to_field(1, np.nan)
    for value in [True, 1j, "1"]:
        with pytest.raises(TypeError):
            power_to_field(value)
        with pytest.raises(TypeError):
            power_to_field(1, value)
        with pytest.raises(TypeError):
            voa(1, attenuation_db=value)


def test_unrepresentable_results():
    for x in [1e200, 1e-200]:
        with pytest.raises(ValueError):
            field_to_power(x)
    with pytest.raises(ValueError):
        voa(1, attenuation_db=10000)
    with pytest.raises(ValueError):
        optical_combiner(1.7e308, 1.7e308)
