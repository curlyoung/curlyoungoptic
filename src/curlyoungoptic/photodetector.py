"""直接检测器件。时间轴为 0，电流取光生电流的正方向，跨阻为正。"""

import numpy as np
from scipy import constants, signal
from scipy.optimize import brentq

from ._validation import _as_finite_array, _as_finite_scalar
from .field import field_to_power

__all__ = ["photodiode", "tia", "receiver_filter", "direct_detection"]


def _result(x):
    if not np.all(np.isfinite(x)):
        raise ValueError("器件输出超出有限数值范围。")
    return np.asarray(x).item() if np.ndim(x) == 0 else x


def receiver_filter(sample_rate, bandwidth, *, response, taps=255):
    """返回因果低通 (b, a)。两频率单位 Hz，带宽指首个半功率点。

    first_order 为一阶 IIR，rect / gauss 为奇数长度、直流增益 1 的 FIR。
    """
    fs = _as_finite_scalar(sample_rate, "sample_rate", positive=True)
    f = _as_finite_scalar(bandwidth, "bandwidth", positive=True) / fs
    if not 0 < f < 0.5:
        raise ValueError("带宽必须小于采样率的一半。")
    if response == "first_order":
        return signal.butter(1, 2 * f)
    if response not in ("rect", "gauss"):
        raise ValueError("FIR 响应应为 rect 或 gauss。")
    if not isinstance(taps, (int, np.integer)) or taps < 3 or taps % 2 == 0:
        raise ValueError("FIR 抽头数必须为不小于 3 的奇数。")

    # width 按奈奎斯特频率归一化。在目标频率上求对称 FIR 去掉线性延迟后的增益。
    cosine = np.cos(2 * np.pi * f * (np.arange(taps) - taps // 2))

    def design(width):
        if response == "rect":
            return signal.firwin(taps, width, window="boxcar")
        h = signal.windows.gaussian(taps, std=np.sqrt(np.log(2)) / (np.pi * width))
        return h / h.sum()

    def residual(width):
        return design(width) @ cosine - np.sqrt(.5)

    eps = np.finfo(float).eps  # firwin 的截止频率必须在开区间 (0, 1)。
    if residual(eps) > 0:
        raise ValueError("带宽过窄，请增加 FIR 抽头数。")
    width = brentq(residual, eps, 1 - eps)
    return design(width), np.ones(1)


def _filter(x, sample_rate, bandwidth, response, taps):
    if bandwidth is None:
        return x
    b, a = receiver_filter(sample_rate, bandwidth, response=response, taps=taps)
    return signal.lfilter(b, a, x, axis=0)


def _thermal_psd(temperature_c, resistance):
    """单边电流功率谱密度 A²/Hz。"""
    kelvin = _as_finite_scalar(temperature_c, "temperature_c") + constants.zero_Celsius
    if kelvin < 0:
        raise ValueError("温度低于绝对零度。")
    return 4 * constants.k * kelvin / _as_finite_scalar(resistance, "电阻", positive=True)


def _rng(seed, device):
    # 即便两级使用同一整数种子，也不复制同一条噪声序列。
    if isinstance(seed, (int, np.integer)):
        seed = np.random.SeedSequence(seed, spawn_key=(device,))
    return np.random.default_rng(seed)


def _power(field, mode):
    power = field_to_power(field)
    if np.ndim(power) == 2 and power.shape[1] > 1:
        if mode == "orthogonal":
            return power.sum(axis=1)
        if mode != "independent":
            raise ValueError("多列光场须显式指定 mode='independent' 或 'orthogonal'。")
    elif mode not in (None, "independent", "orthogonal"):
        raise ValueError("未知的探测模式。")
    return power


def photodiode(optical_field, *, responsivity=1.0, mode=None, ideal=True,
               sample_rate=None, dark_current=5e-9, subtract_dark=False,
               shot_noise="gaussian", shunt_resistance=None, load_resistance=None,
               temperature_c=25.0, saturation="off", saturation_current=5e-3,
               bandwidth=None, response="rect", taps=255, seed=None):
    """光场（√W）→ 实电流（A）。理想模式只做平方律探测，允许标量。

    (N,C) 多列必须选 independent（逐列）或 orthogonal（合成一路）。
    非理想模式用 Hz、A、Ω、℃。shot_noise 可选 gaussian、poisson、off。
    仅指定电阻才加入相应热噪声。bandwidth=None 关闭限带。
    saturation 可选 off、hard、soft。seed 可传独立 Generator 或整数。
    """
    power = _power(optical_field, mode)
    current = _as_finite_scalar(responsivity, "responsivity", positive=True) * power
    if ideal:
        return _result(current)
    if np.ndim(current) == 0:
        raise ValueError("非理想探测需要时间序列。")
    if response not in ("rect", "gauss"):
        raise ValueError("PD 响应应为 rect 或 gauss。")
    if saturation != "off":
        limit = _as_finite_scalar(saturation_current, "saturation_current", positive=True)
        if saturation == "hard":
            current = np.minimum(current, limit)
        elif saturation == "soft":
            current = limit * np.tanh(current / limit)
        else:
            raise ValueError("未知的电流饱和模式。")

    dark = _as_finite_scalar(dark_current, "dark_current", nonnegative=True)
    current += dark
    psd = sum(_thermal_psd(temperature_c, r)
              for r in (shunt_resistance, load_resistance) if r is not None)
    if shot_noise != "off" or psd:
        rng = _rng(seed, 0)
        fs = _as_finite_scalar(sample_rate, "sample_rate", positive=True)
    if shot_noise != "off":
        step = constants.e * fs
        if shot_noise == "gaussian":
            current += rng.normal(scale=np.sqrt(step * current))
        elif shot_noise == "poisson":
            current = step * rng.poisson(current / step)
        else:
            raise ValueError("未知的散粒噪声模式。")
    if subtract_dark:
        current -= dark
    if psd:
        current += rng.normal(scale=np.sqrt(psd * fs / 2), size=current.shape)
    return _result(_filter(current, sample_rate, bandwidth, response, taps))


def _output_voltage(signal_v, offset, saturation, lower, upper):
    if saturation == "off":
        return signal_v + offset
    lo = _as_finite_scalar(lower, "voltage_min")
    hi = _as_finite_scalar(upper, "voltage_max")
    if lo >= hi:
        raise ValueError("输出下限必须小于上限。")
    if saturation == "hard":
        return np.clip(signal_v + offset, lo, hi)
    if saturation != "soft" or not lo < offset < hi:
        raise ValueError("渐进饱和要求偏置严格位于上下限之间，模式为 soft。")
    headroom = np.where(signal_v >= 0, hi - offset, offset - lo)
    return offset + headroom * np.tanh(signal_v / headroom)


def tia(current, *, transimpedance=1000.0, ideal=True, sample_rate=None,
        noise_mode="total", total_noise=None, amplifier_noise=None,
        feedback_resistance=None, temperature_c=25.0, bandwidth=None,
        response="first_order", taps=255, offset=0.0, saturation="off",
        voltage_min=None, voltage_max=None, seed=None):
    """实电流（A）→ 同形实电压（V）。理想模式只乘跨阻（V/A）。

    非理想模式逐列处理。单边输入噪声密度单位 A/√Hz，total 模式默认
    零附加噪声。components 模式须提供放大器密度与反馈电阻（Ω）。
    bandwidth=None 关闭限带。hard/soft 限幅均需给出两个电压界限。
    """
    x = _as_finite_array(current, "电流", dimensions=(0, 1, 2))
    gain = _as_finite_scalar(transimpedance, "transimpedance", positive=True)
    if ideal:
        return _result(gain * x)
    if x.ndim == 0:
        raise ValueError("非理想 TIA 需要时间序列。")
    if response not in ("first_order", "gauss"):
        raise ValueError("TIA 响应应为 first_order 或 gauss。")
    if noise_mode == "total":
        if amplifier_noise is not None or feedback_resistance is not None:
            raise ValueError("总量模式不能指定分项参数。")
        psd = 0 if total_noise is None else _as_finite_scalar(total_noise, "total_noise", nonnegative=True)**2
    elif noise_mode == "components" and total_noise is None:
        psd = (_as_finite_scalar(amplifier_noise, "amplifier_noise", nonnegative=True)**2
               + _thermal_psd(temperature_c, feedback_resistance))
    else:
        raise ValueError("选择 total 或 components，不能混用。")
    if psd:
        rng = _rng(seed, 1)
        fs = _as_finite_scalar(sample_rate, "sample_rate", positive=True)
        x = x + rng.normal(scale=np.sqrt(psd * fs / 2), size=x.shape)
    volts = gain * _filter(x, sample_rate, bandwidth, response, taps)
    return _result(_output_voltage(volts, _as_finite_scalar(offset, "offset"), saturation,
                                   voltage_min, voltage_max))


def direct_detection(optical_field, *, sample_rate, bandwidth=None, taps=255,
                     responsivity=.8, transimpedance=1000., shot_noise="off",
                     load_resistance=None, temperature_c=25., seed=None, stages=None,
                     pd=None, amplifier=None, response="gauss"):
    """单路光场 → PD → TIA → 可选 FIR，返回电压（V）和末级 FIR 群时延（s）。

    pd 和 amplifier 传入各自器件的参数，覆盖对应的标量设置。默认零暗电流、
    无附加噪声、理想跨阻。若另开器件内部限带，返回时延不包含内部滤波器。
    末级 FIR 可选 gauss 或 rect，完整卷积保留尾部。
    """
    if np.ndim(optical_field) != 1:
        raise ValueError("直接检测前端需要一维光场。")
    sample_rate = _as_finite_scalar(sample_rate, "采样率", positive=True)
    front = np.ones(1)
    if bandwidth is not None:
        if response not in ("gauss", "rect"):
            raise ValueError("末级限带仅支持线性相位 FIR。")
        front, _ = receiver_filter(sample_rate, bandwidth, response=response, taps=taps)
    diode = dict(responsivity=responsivity, ideal=False, dark_current=0., shot_noise=shot_noise,
                 load_resistance=load_resistance, temperature_c=temperature_c, seed=seed)
    amp = dict(transimpedance=transimpedance, seed=seed)
    current = photodiode(optical_field, sample_rate=sample_rate, **(diode | (pd or {})))
    voltage = tia(current, sample_rate=sample_rate, **(amp | (amplifier or {})))
    filtered = signal.convolve(voltage, front, mode="full") if bandwidth is not None else voltage
    if stages is not None:
        stages.update(current=current, voltage=voltage, front=front, filtered=filtered)
    return filtered, (front.size - 1) / (2 * sample_rate)
