from numbers import Integral

import numpy as np
from scipy import signal

__all__ = ["filter_coefficients", "shape_rrc", "matched_filter"]


def _positive_integer(value, name):
    """共享正整数检查，不参与任何脉冲公式。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} 必须为正整数，不接受布尔或浮点值。")
    if value <= 0:
        raise ValueError(f"{name} 必须大于零。")
    return int(value)


def _rc_pulse(t, alpha):
    """生成升余弦脉冲。"""
    # cos(pi*z)/(1-4*z**2) 的稳定形式，在 z=1/2 也连续。
    z = alpha * np.abs(t)
    return np.sinc(t) * (np.pi / 2) * np.sinc(z - 0.5) / (1 + 2 * z)


def _rrc_pulse(t, alpha):
    """对 RRC 的平坦频带和两侧余弦过渡带分别作傅里叶反变换。"""
    # 频率以符号率为单位。平坦段宽 1-α，正频过渡段中心为 1/2。
    # 过渡段的余弦拆成两个复指数，与负频段合并后得到以下两项。
    # np.sinc(0)=1，因此 t=0 和 αt=±1/4 都可直接计算。
    flat = (1 - alpha) * np.sinc((1 - alpha) * t)
    lower = np.cos(np.pi * (t - 0.25)) * np.sinc(alpha * t - 0.25)
    upper = np.cos(np.pi * (t + 0.25)) * np.sinc(alpha * t + 0.25)
    return flat + alpha * (lower + upper)


def _duobinary_pulse(t):
    """将 sinc 脉冲与其延迟一个符号的副本相加。"""
    return np.sinc(t) + np.sinc(t - 1)


def filter_coefficients(mode="rrc", sps=2, span=16, rolloff=0.1, normalize="sum"):
    """生成通信脉冲的有限冲击响应系数；返回独立数组。

    mode 可选 rc/rrc/duobinary，默认为 rrc，系数为实数 float64。
    sps 为正整数，span 为正偶数。rolloff 在 [0,1]，rolloff 仅影响 rc/rrc。
    时间网格 t=(n-span*sps/2)/sps，长度 span*sps+1。
    duobinary 为 sinc(t)+sinc(t-1)，有限窗截取不作循环移位。
    normalize='sum' 为单位直流增益，'energy' 为单位离散能量，'none' 不归一化；三者都不代表自动调整输出波形的平均功率。
    匹配系数由调用方直接使用 h[::-1].conj()，不重新归一化。
    """
    if not isinstance(mode, str):
        raise TypeError("脉冲类型必须为字符串。")
    if mode not in ("rc", "rrc", "duobinary"):
        raise ValueError("脉冲类型只能为 rc/rrc/duobinary。")
    if not isinstance(normalize, str):
        raise TypeError("归一化方式必须为字符串。")
    if normalize not in ("sum", "energy", "none"):
        raise ValueError("归一化方式只能为 sum/energy/none。")
    sps = _positive_integer(sps, "每符号采样点数")
    span = _positive_integer(span, "脉冲跨度")
    if span % 2:
        raise ValueError("脉冲跨度必须为正偶数个符号。")
    rolloff_value = np.asarray(rolloff)
    if rolloff_value.ndim != 0 or rolloff_value.dtype.kind not in "iuf":
        raise TypeError("滚降系数必须为实数标量。")
    rolloff = float(rolloff_value)
    if not np.isfinite(rolloff) or not 0 <= rolloff <= 1:
        raise ValueError("滚降系数必须为 [0,1] 内的有限值。")

    # 先按物理公式设计原始系数，最后统一归一化；不调整发送符号。
    half = span * sps // 2
    t = np.arange(-half, half + 1, dtype=np.float64) / sps
    if mode == "duobinary":
        pulse = _duobinary_pulse(t)
    elif rolloff == 0:
        pulse = np.sinc(t)
    elif mode == "rc":
        pulse = _rc_pulse(t, rolloff)
    else:
        pulse = _rrc_pulse(t, rolloff)

    if normalize != "none":
        scale = pulse.sum() if normalize == "sum" else np.linalg.norm(pulse)
        if abs(scale) <= np.finfo(float).eps * np.sum(np.abs(pulse)):
            raise ValueError("归一化尺度接近零。")
        pulse /= scale
    return pulse


def shape_rrc(symbols, sps=8, span=16, rolloff=.25, *, return_taps=False, pad_tail=True):
    """沿时间轴 0 作能量归一的 RRC 成形。可选是否补足末符号的插零尾部。"""
    taps = filter_coefficients("rrc", sps, span, rolloff, normalize="energy")
    # upfirdn 终止在最后一个非零输入的响应末尾，再补齐本符号的其余插零点。
    waveform = signal.upfirdn(taps, symbols, up=sps, axis=0)
    if pad_tail:
        waveform = np.pad(waveform, [(0, sps-1)]+[(0, 0)]*(waveform.ndim-1))
    return (waveform, taps) if return_taps else waveform


def matched_filter(samples, sps, span, rolloff):
    """完整卷积，保留 RRC 的首尾及匹配滤波群时延。"""
    x = np.asarray(samples)
    taps = filter_coefficients("rrc", sps, span, rolloff, normalize="energy")
    taps = taps[::-1].conj()
    return signal.oaconvolve(x, taps if x.ndim == 1 else taps[:, None], axes=0)
