import numpy as np
from scipy.linalg import norm

from ._validation import _as_finite_array, _as_finite_scalar

__all__ = [
    "average_power", "power_normalize", "db_to_linear", "linear_to_db",
    "add_awgn", "add_noise_density", "dbm_to_watts", "watts_to_dbm",
]


def power_normalize(signal):
    """x/√mean(|x|²)：单位平均功率，不去均值，不自动表示 1 W。"""
    power = average_power(signal)
    if power == 0:
        raise ValueError("零信号或功率下溢的信号不能归一化。")
    samples = np.asarray(signal)
    dtype = np.complex128 if np.iscomplexobj(samples) else np.float64
    return np.divide(samples, np.sqrt(power), dtype=dtype)


def average_power(signal):
    """非空一维有限实/复数信号的 mean(|x|²)，返回 float。

    使用 SciPy 的欧氏范数计算均方尺度。整数也按双精度计算，输入不变；功率溢出时报错，下溢可能返回零。单位由信号定义决定。
    """
    samples = _as_finite_array(signal, "信号", dtype=None, dimensions=(1,))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        power = (norm(samples, check_finite=False) / np.sqrt(samples.size)) ** 2
    if not np.isfinite(power):
        raise ValueError("平均功率超出双精度可表示的范围。")
    return float(power)


def db_to_linear(ratio_db):
    """对数功率比（dB）→ 正线性功率比：10**(dB/10)，不用于幅度比。

    接受任意形状有限实数（含空数组）；标量/零维返回 float，其他返回
    同形状 float64。指数溢出或下溢为零时报错，不修改输入。
    """
    ratio_db = _as_finite_array(ratio_db, "dB 功率比", nonempty=False)
    with np.errstate(over="ignore", under="ignore"):
        ratio = np.power(10.0, ratio_db / 10.0)
    if not np.all(np.isfinite(ratio)) or np.any(ratio <= 0):
        raise ValueError("线性功率比超出双精度可表示的正数范围。")
    return float(ratio) if ratio.ndim == 0 else ratio


def linear_to_db(ratio_linear):
    """正线性功率比 → 对数功率比（dB）：10*log10(r)；形状约定同 db_to_linear。"""
    ratio = _as_finite_array(ratio_linear, "线性功率比", nonempty=False)
    if np.any(ratio <= 0):
        raise ValueError("线性功率比必须大于零。")
    result = 10.0 * np.log10(ratio)
    return float(result) if result.ndim == 0 else result


def add_awgn(signal, snr_db=20.0, seed=None, complex_noise=True, *,
             sample_rate=1.0, signal_bandwidth=1.0):
    """一维信号加 AWGN：σ²=(Fs/B)*mean(|x|²)/10**(snr_db/10)。"""
    if not isinstance(complex_noise, (bool, np.bool_)):
        raise TypeError("复噪声开关必须为布尔值。")
    sample_rate = _as_finite_scalar(sample_rate, "采样率", positive=True)
    signal_bandwidth = _as_finite_scalar(signal_bandwidth, "参考带宽", positive=True)
    samples = np.asarray(signal)
    snr = db_to_linear(_as_finite_scalar(snr_db, "信噪比"))
    power = average_power(samples)
    if power == 0 and np.any(samples != 0):
        raise ValueError("非零信号的平均功率发生下溢，无法标定噪声。")

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        bandwidth_ratio = np.float64(sample_rate) / signal_bandwidth
        noise_power = np.float64(power) / snr * bandwidth_ratio
    if not np.isfinite(bandwidth_ratio) or bandwidth_ratio <= 0:
        raise ValueError("Fs/B 超出双精度可表示的正数范围。")
    if power > 0 and (not np.isfinite(noise_power) or noise_power <= 0):
        raise ValueError("目标噪声功率超出双精度可表示的正数范围。")

    return _add_noise(samples, noise_power, complex_noise, seed)


def add_noise_density(samples, n0, sample_rate, *, seed=None):
    """复基带双边噪声谱密度，单位为幅度平方/Hz。静默区与有效区有相同的底噪。"""
    x = _as_finite_array(samples, "复基带", dtype=complex, dimensions=(1,))
    power = _as_finite_scalar(n0, "噪声谱密度", nonnegative=True) * _as_finite_scalar(
        sample_rate, "采样率", positive=True)
    if not np.isfinite(power):
        raise ValueError("样本噪声功率超出范围。")
    return _add_noise(x, power, True, seed)


def _add_noise(samples, noise_power, complex_noise, seed):
    rng = np.random.RandomState(seed)
    deviation = np.sqrt(noise_power / 2 if complex_noise else noise_power)
    real_noise = deviation * rng.standard_normal(samples.size)
    imag_noise = deviation * rng.standard_normal(samples.size)
    noise = real_noise + 1j * imag_noise if complex_noise else real_noise
    return np.add(samples, noise, dtype=complex)


def dbm_to_watts(power_dbm):
    """dBm → W：10**((dBm-30)/10)；输入/输出约定同 db_to_linear。"""
    power_dbm = _as_finite_array(power_dbm, "dBm 功率", nonempty=False)
    return db_to_linear(power_dbm - 30.0)


def watts_to_dbm(power_watts):
    """正功率 W → dBm：10*log10(W)+30；零功率不使用 -inf 表示。"""
    return linear_to_db(power_watts) + 30.0
