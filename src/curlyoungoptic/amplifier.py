"""未饱和、平坦增益的等效光放大器。光场单位 √W，频率单位 Hz。"""

import numpy as np
from scipy.constants import h

from ._validation import _as_finite_array, _as_finite_scalar
from .channel import db_to_linear

__all__ = ["edfa"]


def edfa(optical_field, *, sample_rate, gain_db=20., noise_figure_db=4.5,
         carrier_frequency=193.1e12, seed=None, return_parameters=False):
    """对复光场施加功率增益 G，再逐偏振加入圆对称复高斯 ASE。

    输入 (N,) 或 (N,C)，第 0 轴为时间，各列独立，输出同形 complex128。
    增益须为正 dB。按参考模型取噪声系数 ≥ 3 dB，None 表示仅放大。
    每偏振双边谱密度为 (G F - 1) hν/2 W/Hz，G、F 是线性功率比。
    噪声占满复包络采样带宽 Fs，I、Q 均分功率。整数种子只用于局部随机流。
    return_parameters=True 时另返回线性功率增益和单偏振双边谱密度。
    """
    field = _as_finite_array(optical_field, "光场", dtype=complex, dimensions=(1, 2))
    fs = _as_finite_scalar(sample_rate, "采样率", positive=True)
    fc = _as_finite_scalar(carrier_frequency, "载波频率", positive=True)
    gain = db_to_linear(_as_finite_scalar(gain_db, "放大增益", positive=True))
    if not isinstance(return_parameters, (bool, np.bool_)):
        raise TypeError("return_parameters 须为布尔值。")
    density = 0.
    with np.errstate(over="ignore", invalid="ignore"):
        output = field * np.sqrt(gain)
        if noise_figure_db is not None:
            nf = _as_finite_scalar(noise_figure_db, "噪声系数")
            if nf < 3:
                raise ValueError("等效 EDFA 的噪声系数须至少为 3 dB。")
            density = (gain * db_to_linear(nf) - 1) * h * fc / 2
            power = density * fs
            if not np.isfinite(power) or power <= 0:
                raise ValueError("ASE 功率超出可表示的正数范围。")
            rng = np.random.RandomState(seed)
            sigma = np.sqrt(power / 2)
            output.real += rng.normal(0., sigma, field.shape)
            output.imag += rng.normal(0., sigma, field.shape)
    if not np.all(np.isfinite(output)):
        raise ValueError("放大后的光场超出有限数值范围。")
    if return_parameters:
        return output, dict(gain=gain, ase_w_per_hz=density)
    return output
