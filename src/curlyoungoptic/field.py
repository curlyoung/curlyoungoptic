"""光场使用复包络（√W），功率单位 W。二维输入的第 0 轴为时间，各列独立。"""

import numpy as np
from scipy.constants import c

from ._validation import _as_finite_array, _as_finite_scalar

__all__ = ["power_to_field", "field_to_power", "voa", "optical_combiner", "optical_hybrid", "laser_phase",
           "frequency_to_wavelength", "wavelength_to_frequency"]


def _reciprocal(value, name):
    x = _as_finite_array(value, name)
    if np.any(x <= 0):
        raise ValueError(f"{name}须为正数。")
    with np.errstate(over="raise"):
        y = c/x
    return float(y) if x.ndim == 0 else y


def frequency_to_wavelength(frequency_hz):
    """绝对光频率（Hz）转换成真空波长（m）。"""
    return _reciprocal(frequency_hz, "绝对光频率")


def wavelength_to_frequency(wavelength_m):
    """真空波长（m）转换成绝对光频率（Hz）。"""
    return _reciprocal(wavelength_m, "真空波长")


def power_to_field(power_watts, phase_rad=0.0):
    """E=√P*exp(jφ)：P 单位 W，φ 单位 rad，归一化包络 E 单位 √W。

    功率为非负有限实数标量或非空一/二维数组；相位为实数标量或同形数组，
    仅标量相位广播。标量返回 complex，数组返回 complex128，输入不变。
    """
    power = _as_finite_array(power_watts, "光功率", dimensions=(0, 1, 2))
    phase = _as_finite_array(phase_rad, "相位", dimensions=(0, 1, 2))
    if np.any(power < 0):
        raise ValueError("光功率不能为负数。")
    if phase.ndim != 0 and phase.shape != power.shape:
        raise ValueError("相位必须为标量，或与功率完全同形。")
    field = np.sqrt(power) * np.exp(1j * phase)
    return complex(field) if field.ndim == 0 else field


def field_to_power(optical_field):
    """P=|E|²，单位 W，逐点计算；不求平均、不对通道求和。

    输入为非空有限实/复数标量或一/二维数组，输出 float 或同形 float64。
    输入不变；非零场模平方溢出或完全下溢为零时报错。
    """
    field = _as_finite_array(optical_field, "光场", dtype=None, dimensions=(0, 1, 2))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        power = np.abs(field) ** 2
    if not np.all(np.isfinite(power)) or np.any((power == 0) & (field != 0)):
        raise ValueError("光功率超出双精度可表示的范围。")
    return float(power) if power.ndim == 0 else power


def voa(optical_field, *, attenuation_db=0.0):
    """理想可变光衰减器。非负标量损耗 A（dB）将场幅缩小至 10**(-A/20)。

    光场可为标量或非空一、二维数组。返回同形复场，保持非零场的相位。
    """
    field = _as_finite_array(optical_field, "光场", dtype=complex, dimensions=(0, 1, 2))
    loss = _as_finite_scalar(attenuation_db, "衰减量", nonnegative=True)
    with np.errstate(under="ignore"):
        output = field * 10.0 ** (-loss / 20.0)
    if np.any((output == 0) & (field != 0)):
        raise ValueError("衰减后的非零光场超出双精度可表示的范围。")
    return complex(output) if output.ndim == 0 else output


def optical_combiner(field_a, field_b, *, power_ratio=0.5):
    """无损双端口光耦合器，按和端口、差端口返回复光场。

    两路同偏振输入须完全同形。仅 a 入射时和端口功率占比为 power_ratio。
    固定端口相位约定，默认分别输出 (a+b)/√2 与 (a-b)/√2。
    """
    a, b = (_as_finite_array(x, "光场", dtype=complex, dimensions=(0, 1, 2))
            for x in (field_a, field_b))
    if a.shape != b.shape:
        raise ValueError("两个输入端口的场必须同形。")
    r = _as_finite_scalar(power_ratio, "功率分配比例", nonnegative=True)
    if r > 1:
        raise ValueError("功率分配比例不能超过 1。")
    with np.errstate(over="ignore", invalid="ignore"):
        if r == .5:
            plus, minus = (a + b) / np.sqrt(2), (a - b) / np.sqrt(2)
        else:
            x, y = np.sqrt(r), np.sqrt(1-r)
            plus, minus = x*a + y*b, y*a - x*b
    if not np.all(np.isfinite(plus)) or not np.all(np.isfinite(minus)):
        raise ValueError("合束后的光场超出双精度可表示的范围。")
    if a.ndim == 0:
        return complex(plus), complex(minus)
    return plus, minus


def optical_hybrid(signal_field, lo_field):
    """90° 2×4 混频器，返回 (时间, 端口)。本振可为标量或与信号同形。"""
    s = _as_finite_array(signal_field, "信号光", dtype=complex, dimensions=(1,))
    lo = _as_finite_array(lo_field, "本振", dtype=complex, dimensions=(0, 1))
    if lo.ndim and s.shape != lo.shape:
        raise ValueError("本振波形与信号光长度必须一致。")
    return np.column_stack((s-lo, 1j*(s+lo), 1j*s-lo, -s+1j*lo)) / 2


def laser_phase(count, sample_rate, *, linewidth_hz=0., offset_hz=0., initial=0., seed=None):
    """固定频移与 Wiener 相位噪声。第一个样本含初相，不含随机增量。"""
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("激光采样长度须为正整数。")
    fs = _as_finite_scalar(sample_rate, "采样率", positive=True)
    lw = _as_finite_scalar(linewidth_hz, "线宽", nonnegative=True)
    f = _as_finite_scalar(offset_hz, "频率偏差")
    phase = _as_finite_scalar(initial, "初相") + 2*np.pi*f/fs*np.arange(count)
    if lw and count > 1:
        sigma = np.sqrt(2*np.pi*lw/fs)
        phase[1:] += np.random.default_rng(seed).normal(0., sigma, count-1).cumsum()
    return phase
