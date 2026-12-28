"""电基带收发、已知符号时刻的插值、眼图和时序评价。时间沿第 0 轴。"""

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

from .filter import shape_rrc


def matched_waveform(symbols, *, link, sps, span, rolloff, origin=0.,
                     offset=0, ppm=0, dac_options=None, adc_options=None,
                     snr_db=None, noise_seed=None, stages=None):
    """link 提供采样率与转换器配置。名义起点 origin 用秒，offset 用符号周期。

    偏差和 ppm 只作用于 ADC。返回匹配滤波波形、名义首符号位置（ADC 点）
    和两端限幅比例。名义位置按整数倍网格计算，不读实际时钟。
    """
    fs = link.sample_rate
    digital, taps = shape_rrc(symbols, sps, span, rolloff, return_taps=True)
    symbol_rate = fs/sps
    rx = link.transmit(digital, start=(origin+offset/symbol_rate)*fs, ppm=ppm,
                       dac_options=dac_options, adc_options=adc_options, snr_db=snr_db,
                       seed=noise_seed, reference_bandwidth=(1+rolloff)*symbol_rate, stages=stages)
    if stages is not None:
        stages["shaped"] = digital

    # RRC 匹配滤波，只补偿收发滤波器在符号中心的增益。
    matched = signal.convolve(rx["samples"], taps[::-1].conj())
    matched /= np.vdot(taps, taps).real

    # 用 ADC 的记录起点和采样周期表示首符号的名义位置。
    nominal = taps.size - 1 + (rx["delay_seconds"] - origin) * fs
    return matched, nominal, rx["clipping"]


def symbol_voltages(record, sps, indices, *, use_adc_times=False):
    """在已知的符号位置插值。越过记录边界时报错，不循环补点。

    默认按名义周期取样。仅在已知时序诊断中用 use_adc_times=True，
    将理想符号时刻反查到实际 ADC 网格，再加数字匹配滤波的群时延。
    """
    wave = record["matched"]
    offsets = np.asarray(indices) * sps
    if use_adc_times:
        times = record["adc_times"]
        seconds = (record["adc_start"] + offsets) / record["sample_rate"]
        at = np.interp(seconds, times, np.arange(times.size), left=np.nan, right=np.nan)
        at += record["start"] - record["adc_start"]
    else:
        at = record["start"] + offsets
    if not np.all((0 <= at) & (at <= len(wave) - 1)):
        raise ValueError("判决位置超出记录。")
    return CubicSpline(np.arange(len(wave)), wave, extrapolate=False)(at)


def eye_samples(record, sps, indices, traces, *, steps):
    """已知连续符号序号，返回全部中心电压及前 traces 个符号的两周期眼图。

    每周期 steps 个间隔。相邻轨迹重叠一个周期。多列输入返回偏移 × 轨迹 × 通道。
    """
    k = np.asarray(indices)
    if (k.ndim != 1 or not isinstance(traces, (int, np.integer))
            or not 0 < traces <= k.size or np.any(np.diff(k) != 1)):
        raise ValueError("眼图需要连续符号，且轨迹数不能超过符号数。")
    if not isinstance(steps, (int, np.integer)) or isinstance(steps, bool) or steps < 1:
        raise ValueError("眼图每周期间隔数须为正整数。")
    grid = np.arange(-steps, steps * traces + 1) / steps
    volts = symbol_voltages(record, sps, np.r_[k, k[0] + grid])
    width = 2 * steps + 1
    windows = np.lib.stride_tricks.sliding_window_view(volts[k.size:], width, axis=0)
    return volts[:k.size], grid[:width], np.moveaxis(windows[::steps], -1, 0)


def symbol_coordinates(record, sps, positions):
    """仅作仿真评价。将匹配滤波记录的浮点索引换算为发送端符号坐标。

    先扣除数字匹配滤波的群时延，再按真实 ADC 时刻插值。时钟阶跃前后
    共用同一时间原点，禁止向 ADC 记录外推。此结果不参与环路反馈。
    """
    times = record["adc_times"]
    at = np.asarray(positions) - (record["start"] - record["adc_start"])
    if not np.all((0 <= at) & (at <= times.size - 1)):
        raise ValueError("评价位置超出 ADC 记录。")
    seconds = np.interp(at, np.arange(times.size), times)
    return (seconds * record["sample_rate"] - record["adc_start"]) / sps
