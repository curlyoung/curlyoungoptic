"""第 204、301、312 课共用的单载波实验条件和稳态电压标定。"""

from dataclasses import dataclass
from math import fsum

import numpy as np

from curlyoungoptic._validation import _as_finite_array, _as_finite_scalar, _symbol_rates
from curlyoungoptic.field import power_to_field
from curlyoungoptic.filter import shape_rrc


@dataclass(frozen=True)
class DriveConfig:
    """sps 为 DAC 每符号更新次数。各实验另设外档稳态驱动的绝对值 amplitude（V）。"""
    symbol_rate: float = 10e9
    sps: int = 8
    simulation_sps: int = 64
    span: int = 16
    rolloff: float = .25
    dac_range: tuple = (-5., 5.)
    dac_bits: int | None = 12
    dac_hz: float | None = 15e9
    dac_span: int = 2
    power_w: float = .001


def drive_per_unit(points, amplitude):
    """完整星座的轴向外档对应设定电压，当前记录缺少外档也保持增益。"""
    outer = max(np.max(abs(points.real)), np.max(abs(points.imag)))
    return _as_finite_scalar(amplitude, "外档驱动幅度", positive=True) / outer


def launch(symbols, cfg, points, transmitter, *, dual=False, stages=None, **options):
    """课程先做 RRC 成形和固定标定，再将 DAC 更新序列交给光发射机。"""
    iq = np.iscomplexobj(points)
    values = _as_finite_array(symbols, "发送符号", dtype=complex if iq else float,
                              dimensions=(2,) if dual else (1,))
    if dual and values.shape[1] != 2:
        raise ValueError("双偏振符号必须恰有两列。")
    if not np.isin(values, points).all():
        raise ValueError(f"请传入未归一化的 {points.size}-{'QAM' if iq else 'PAM'} 符号。")
    fs, fa = _symbol_rates(cfg.symbol_rate, cfg.sps, cfg.simulation_sps)
    ratio, remainder = divmod(cfg.simulation_sps, cfg.sps)
    if remainder:
        raise ValueError("零阶保持的模拟网格须为 DAC 网格的整数倍。")
    shaped, taps = shape_rrc(values, cfg.sps, cfg.span, cfg.rolloff,
                             return_taps=True, pad_tail=False)
    dc = taps.sum()
    gain = drive_per_unit(points, cfg.amplitude)*cfg.sps/dc
    target = shaped*gain
    converter = dict(sample_rate=fs, bits=cfg.dac_bits, voltage_range=cfg.dac_range,
                     bandwidth=cfg.dac_hz, filter_taps=cfg.dac_span*cfg.simulation_sps+1)
    if not dual:
        options.update(dac_options=converter)
    else:
        options.update(dac_x=converter, dac_y=converter)
    tx = transmitter(target, simulation_rate=fa, optical_field=power_to_field(cfg.power_w),
                     stages=stages, **options)
    delay = dict(tx_rrc=(taps.size-1)/(2*fs), hold=(ratio-1)/(2*fa),
                 dac=tx["dac_delay_seconds"] if not dual else tx["dac_delay_seconds"][0])
    tx.update(gain=gain, dc_gain=dc, delay_seconds=delay,
              timebase=dict(symbol_rate=cfg.symbol_rate, simulation_sps=cfg.simulation_sps,
                            first_symbol_seconds=fsum(delay.values())))
    if stages is not None:
        stages.update(shaped=shaped, target=target)
    return tx
