"""第 105–111 课的器件工作点、4-PAM 实验和第 111 课起共用的单载波测试帧。"""

import numpy as np

from curlyoungoptic.baseband import matched_waveform
from curlyoungoptic.electrical import ElectricalLink
from curlyoungoptic.modulation import modulate_gray, qpsk, gray_mapping, random_symbols
from curlyoungoptic.framing import Frame
from curlyoungoptic.source import generate_bits
from curlyoungoptic.timing import recover_clock


# 第 107、108 课共用的 4-PAM 器件链路参数。
PAM_LOOP = dict(kp=1e-3, ki=1e-6, max_ppm=500)
PAM_DEVICE = dict(
    symbol_rate=1000, sps=8, span=16, rolloff=0.25,
    offset=0.2, ppm=100, settling_count=16384, evaluation_count=32768, seed=25,
)


def device_link(symbol_rate=1000, sps=8, simulation_sps=64, volts_per_unit=.25):
    """第 105 课的工作点。模拟低通跨度为两个符号周期，带宽为符号率的 1.5 倍。"""
    if sps < 2 or simulation_sps < sps or simulation_sps % sps:
        raise ValueError("模拟网格每符号点数须为数字网格的正整数倍。")
    return ElectricalLink(symbol_rate*sps, simulation_sps//sps, 1.5*symbol_rate,
                          2*sps, volts_per_unit)


def pam_settings():
    """与第 107、108 课运行条件相同的配置快照。"""
    link = device_link(PAM_DEVICE["symbol_rate"], PAM_DEVICE["sps"])
    return dict(**PAM_DEVICE, link=link, loop=PAM_LOOP, origin_ui=.5)


def device_waveform(symbols, *, symbol_rate=1000, sps=8, simulation_sps=64,
                    span=16, rolloff=.25, volts_per_unit=.25, **options):
    """沿用第 105 课器件带宽和滤波时长，名义起点为半个符号。"""
    link = device_link(symbol_rate, sps, simulation_sps, volts_per_unit)
    return matched_waveform(symbols, link=link, sps=sps, span=span, rolloff=rolloff,
                            origin=.5/symbol_rate, **options)


def reference_coordinates(positions, first, *, sps, span, offset, ppm):
    """按恒定 ADC 频偏核对发送序号。仅供仿真评价，忽略逐点抖动。

    first 是相同名义记录起点下的第一个匹配滤波中心。offset 用符号周期，
    positions 和 first 用 ADC 间隔。先扣除接收数字群时延，再按真实时钟换算。
    """
    delay = span * sps / 2
    return offset + ((np.asarray(positions) - delay) / (1 + ppm * 1e-6) - (first - delay)) / sps


def pam_observations(*, settling_count, evaluation_count, offset, ppm,
                     symbol_rate=1000, sps=8, span=16, rolloff=0.25, seed=25,
                     dac_options=None, adc_options=None):
    """已知收发序号对应的 4-PAM 实验。发送参考和实际时钟只用于事后核对。"""
    if settling_count < 0 or evaluation_count < 1:
        raise ValueError("暂态长度不能为负，评价段至少需要一个符号。")
    stop = settling_count + evaluation_count
    bits = generate_bits(2 * stop, seed=seed)
    sent = modulate_gray(bits, 4, "pam")
    wave, start, clipping = device_waveform(
        sent, symbol_rate=symbol_rate, sps=sps, span=span, rolloff=rolloff,
        offset=offset, ppm=ppm, dac_options=dac_options, adc_options=adc_options)
    result = recover_clock(wave, sps, start=start, **PAM_LOOP)
    window = slice(settling_count, stop)
    positions = result["symbol_positions"][window]
    observed = result["symbols"][window]
    q = reference_coordinates(positions, start, sps=sps, span=span, offset=offset, ppm=ppm)
    expected = np.arange(settling_count, stop)
    if positions.size != evaluation_count or not np.all(abs(q - expected) < 0.5):
        raise RuntimeError("评价段取样位置不足或符号错位，无法逐符号比较。")
    return dict(transmitted=sent[window], received=observed, bits=bits[2 * settling_count:],
                positions=positions, wave=wave, clipping=clipping)


def packet(seed, *, prefix=4096, training=512, count=4096, guard=64, fault=None, order=4, mode="psk"):
    """前缀、训练、载荷和保护段独立派生。训练故障不改变正式数据。"""
    keys = np.random.SeedSequence(seed).spawn(4)
    lead, _ = qpsk(prefix, keys[0])
    h, _ = qpsk(training, keys[1])
    payload, bits = random_symbols(count, keys[2], order, mode)
    tail, _ = qpsk(guard, keys[3])
    form = Frame(h, count, constellation=gray_mapping(order, mode, normalize=True))
    if fault is None:
        return np.concatenate((lead, form.encode(payload), tail)), form, bits
    if fault == "missing":
        h = np.zeros_like(h)
    elif fault == "duplicate":
        h = np.tile(h, 2)
    elif fault == "truncated":
        return np.r_[lead, h[:training//2]], form, bits
    else:
        raise ValueError("未知训练故障。")
    return np.concatenate((lead, h, payload, tail)), form, bits
