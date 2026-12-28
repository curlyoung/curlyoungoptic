"""线性光纤传播与接收端色散补偿。"""

import numpy as np
from scipy import fft
from scipy.constants import c as SPEED_OF_LIGHT

from ._validation import _as_finite_array, _as_finite_scalar


def _fiber_response(count, sample_rate, length_km, loss_db_per_km,
                    dispersion_ps_per_nm_km, carrier_frequency, center_hz):
    """以群速度随动的时间坐标。无色散时只返回场增益，省去两次 FFT。"""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gain = np.power(10., -loss_db_per_km * length_km / 20.)
        if not np.isfinite(gain) or gain == 0:
            raise ValueError("场幅度因子超出双精度可表示范围。")
        if length_km == 0 or dispersion_ps_per_nm_km == 0:
            return gain

        # 1 ps/(nm·km) = 10⁻⁶ s/m²，β₂ 的单位为 s²/m。
        wavelength = np.float64(SPEED_OF_LIGHT) / carrier_frequency
        beta2 = -dispersion_ps_per_nm_km * 1e-6 * wavelength**2 / (2 * np.pi * SPEED_OF_LIGHT)
        omega = 2 * np.pi * (sample_rate * fft.fftfreq(count) + center_hz)
        phase = .5 * beta2 * omega**2 * (length_km * 1000)
        if not np.all(np.isfinite(phase)):
            raise ValueError("色散相位超出双精度可表示范围。")
    return gain * np.exp(1j * phase)


def propagate_linear_fiber(optical_field, sample_rate, length_km=50.0,
                           loss_db_per_km=0.2, dispersion_ps_per_nm_km=17.0,
                           carrier_frequency=193.1e12, return_parameters=False, *, center_hz=0.):
    """线性光纤：H(ω)=10**(-loss*L/20)*exp(j*β₂*ω²*L_m/2)。

    β₂=-D_si*λ²/(2πc)。Fs、Fc 单位 Hz 且为正；L 为 km，loss 为 dB/km，
    D 为 ps/(nm·km)。允许带符号 L/loss/D；普通无源光纤取非负 L/loss。
    center_hz 是下变频前的支路中心相对于光载波的偏移，单位 Hz。
    在支路局部网格上用 Ω=2π(f+center_hz)。整带复包络默认取 0。
    输入非空有限 (N,) 或 (N,C)，时间轴为 0，各列独立，返回同形新
    complex128 场（√W）。等长 FFT 为周期边界，不补零或混合通道。
    使用随动时间轴，不引入绝对飞行时间。仅补偿色散时置损耗为零并反转 D。
    零长度/零色散直接缩放；无非线性或噪声。return_parameters=True
    时返回 (场, 有效参数字典)。幅度因子、相位或输出超范围时报错。
    """
    field = _as_finite_array(optical_field, "光场", dtype=complex,
                            dimensions=(1, 2))
    sample_rate = _as_finite_scalar(sample_rate, "采样率", positive=True)
    length_km = _as_finite_scalar(length_km, "光纤长度")
    loss_db_per_km = _as_finite_scalar(loss_db_per_km, "损耗系数")
    dispersion_ps_per_nm_km = _as_finite_scalar(dispersion_ps_per_nm_km, "色散参数")
    carrier_frequency = _as_finite_scalar(carrier_frequency, "载波频率", positive=True)
    if not isinstance(return_parameters, (bool, np.bool_)):
        raise TypeError("return_parameters 必须为布尔值。")
    center_hz = _as_finite_scalar(center_hz, "支路中心频率")
    response = _fiber_response(len(field), sample_rate, length_km, loss_db_per_km,
                               dispersion_ps_per_nm_km, carrier_frequency, center_hz)
    with np.errstate(over="ignore", invalid="ignore"):
        if np.isscalar(response):
            output = field * response
        else:
            spectrum = fft.fft(field, axis=0)
            spectrum *= response[:, None] if field.ndim == 2 else response
            output = fft.ifft(spectrum, axis=0, overwrite_x=True)
    if not np.all(np.isfinite(output)):
        raise ValueError("传播结果超出双精度可表示范围。")
    if return_parameters:
        return output, {
            "sample_rate": sample_rate,
            "length_km": length_km,
            "loss_db_per_km": loss_db_per_km,
            "dispersion_ps_per_nm_km": dispersion_ps_per_nm_km,
            "carrier_frequency": carrier_frequency,
            "center_hz": center_hz,
            "return_parameters": bool(return_parameters),
        }
    return output


def compensate_dispersion(samples, sample_rate, length_km, *, dispersion_ps_per_nm_km=17.,
                          carrier_frequency=193.1e12, taps=None, nfft=512, center_hz=0.):
    """只补偿色散。taps=None 时采用与光纤相同的整段周期边界。

    分路后传入原中心偏移 center_hz，保留常相位和群延迟项的逆变换。
    指定奇数 taps 时返回重叠保留法线性卷积的居中 N 点。块步长 nfft-taps+1，
    坐标对齐不抵消实际等待，每块首个有效输出最多等待步长−1+半滤长个采样。
    """
    args = (sample_rate, length_km, 0., -dispersion_ps_per_nm_km, carrier_frequency)
    if taps is None:
        return propagate_linear_fiber(samples, *args, center_hz=center_hz)
    if (not isinstance(taps, (int, np.integer)) or not isinstance(nfft, (int, np.integer))
            or taps < 3 or taps % 2 == 0 or nfft < taps):
        raise ValueError("须提供 ≥3 的奇数抽头和不小于抽头数的 FFT 长度。")
    x = _as_finite_array(samples, "采样", dtype=complex, dimensions=(1, 2))
    # 周期逆相位的中心移到 h 的中点。两列复用同一频响。
    h = fft.fftshift(propagate_linear_fiber(np.eye(1, taps)[0], *args, center_hz=center_hz))
    step, delay = nfft-taps+1, taps//2
    padded = np.pad(x.reshape(len(x), -1), ((taps-1, 0), (0, 0)))
    out = np.empty((len(x)+delay, padded.shape[1]), complex)
    H = fft.fft(h, nfft)[:, None]
    for i in range(0, len(out), step):
        block = fft.fft(padded[i:i+nfft], nfft, axis=0)
        valid = fft.ifft(block*H, axis=0)[taps-1:]
        out[i:i+step] = valid[:len(out)-i]
    return out[delay:].reshape(x.shape)
