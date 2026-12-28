import numpy as np
import pytest

from curlyoungoptic.channel import add_awgn, average_power


def test_add_awgn_is_deterministic_without_changing_global_rng():
    signal = np.ones(10000)
    np.random.seed(123)
    expected_state = np.random.get_state()

    first = add_awgn(signal, 10.0, 7, False)
    after_state = np.random.get_state()
    second = add_awgn(signal, 10.0, 7, False)

    assert np.array_equal(first, second)
    assert np.array_equal(after_state[1], expected_state[1])
    assert after_state[2:] == expected_state[2:]


@pytest.mark.parametrize("complex_noise", [False, True])
def test_add_awgn_noise_power(complex_noise):
    signal = np.ones(50000, dtype=np.complex128 if complex_noise else np.float64)
    received = add_awgn(signal, 10.0, seed=11, complex_noise=complex_noise)
    noise_power = average_power(received - signal)

    assert noise_power == pytest.approx(average_power(signal) / 10.0, rel=0.08)


@pytest.mark.parametrize("complex_noise", [False, True])
def test_add_awgn_accepts_seed_none(complex_noise):
    received = add_awgn(np.ones(16), 10.0, seed=None, complex_noise=complex_noise)

    assert received.shape == (16,)
