"""电域链路的频率平移。"""

import numpy as np

from ._validation import _as_finite_array, _as_finite_scalar


def derotate(samples, frequency_hz, sample_rate):
    """乘以负相位斜坡，频率单位 Hz。可传入公共频率或逐列频率。"""
    x = _as_finite_array(samples, "复样本", dtype=complex, dimensions=(1, 2))
    frequency = _as_finite_array(frequency_hz, "频偏", dimensions=(0, 1))
    if frequency.ndim and (x.ndim != 2 or len(frequency) != x.shape[1]):
        raise ValueError("频偏须为标量或与各列一一对应。")
    t = np.arange(len(x), dtype=float)/_as_finite_scalar(sample_rate, "采样率", positive=True)
    phase = (t if x.ndim == 1 else t[:, None])*frequency
    return x*np.exp(-2j*np.pi*phase)
