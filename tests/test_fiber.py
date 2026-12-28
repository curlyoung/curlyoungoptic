import numpy as np
from scipy.constants import c

from curlyoungoptic.fiber import propagate_linear_fiber


def test_multichannel_fiber_phase_loss_and_inverse():
    fs, carrier = 64e9, 193.1e12
    f = np.array([0., 8e9, -12e9])
    x = np.exp(2j*np.pi * np.arange(256)[:, None] * f / fs)
    y = propagate_linear_fiber(x, fs, length_km=50, carrier_frequency=carrier)
    # 直接用频率与波长写出解析相位，核对 D 的符号及 km、ps、nm 的换算。
    phase = -np.pi * 17e-6 * (c/carrier)**2 * 50000 * f**2 / c
    np.testing.assert_allclose(y, x * np.exp(1j*phase) / np.sqrt(10), atol=1e-12)
    back = propagate_linear_fiber(y, fs, length_km=-50)
    np.testing.assert_allclose(back, x, atol=1e-12)
    assert propagate_linear_fiber(x[:, :1], fs).shape == (256, 1)
