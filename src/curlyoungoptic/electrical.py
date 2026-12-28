"""数字样本 → DAC → 电信道 → ADC。输入不附加成形，输出不作匹配或同步。"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .carrier import derotate
from .channel import add_awgn, add_noise_density
from .converter import adc, dac


@dataclass(frozen=True)
class ElectricalLink:
    """带宽为模拟低通设计截止频率（Hz），span 为滤波器时长所跨的 DAC 间隔。"""
    sample_rate: float = 32e9
    grid: int = 4
    bandwidth: float | None = 13e9
    span: int = 40
    volts_per_unit: float = .25
    dac_bits: int | None = 12
    adc_bits: int | None = 12
    dac_limit: float = 1.
    adc_limit: float = 1.

    @property
    def hold_delay_seconds(self):
        """整数倍模拟网格中首个名义保持区间的离散中心，独立于两端 FIR。"""
        return (self.grid-1)/(2*self.sample_rate*self.grid)

    def converter_options(self):
        """两条新建的 DAC、ADC 参数字典，允许同一波形切换电路和光路。"""
        if not isinstance(self.grid, Integral) or self.grid < 1:
            raise ValueError("模拟网格须为正整数倍。")
        fs, fa = self.sample_rate, self.sample_rate*self.grid
        shared = dict(sample_rate=fs, simulation_rate=fa, volts_per_unit=self.volts_per_unit,
                      bandwidth=self.bandwidth, filter_taps=self.span*self.grid+1)
        tx_settings = dict(shared, bits=self.dac_bits, voltage_range=(-self.dac_limit, self.dac_limit))
        rx_settings = dict(shared, bits=self.adc_bits, voltage_range=(-self.adc_limit, self.adc_limit))
        return tx_settings, rx_settings

    def transmit(self, samples, *, ppm=0., start=0., gain=1., echo=0., echo_delay=4,
                 frequency_hz=0., n0=0., seed=None, stages=None, snr_db=None,
                 reference_bandwidth=None, dac_options=None, adc_options=None):
        """start 和 echo_delay 以标称 ADC 间隔计。正 ppm 表示 ADC 快。

        n0 在 ADC 抗混叠前注入，单位 V²/Hz。第一阶段的带内信噪比路径可另选
        snr_db 与 reference_bandwidth。记录真实时刻只供事后评分。
        """
        tx_settings, rx_settings = self.converter_options()
        fs, fa = self.sample_rate, tx_settings["simulation_rate"]
        tx = dac(samples, **(tx_settings | (dac_options or {})))
        x = tx["samples"]
        if gain != 1:
            x = x*gain
        if echo:
            if not isinstance(echo_delay, Integral) or echo_delay < 1:
                raise ValueError("回波时延须为正整数个数字间隔。")
            d = echo_delay*self.grid
            x = np.pad(x, (0, d)) + echo*np.pad(x, (d, 0))
        if frequency_hz:
            x = derotate(x, -frequency_hz, fa)
        if snr_db is not None:
            if n0:
                raise ValueError("带内信噪比和固定谱密度只能选一种。")
            x = add_awgn(x, snr_db, seed=seed, complex_noise=np.iscomplexobj(x),
                         sample_rate=fa, signal_bandwidth=reference_bandwidth)
        elif n0:
            x = add_noise_density(x, n0, fa, seed=seed)

        # 末端保留至少一个模拟点，非零抖动时为极端时差留出支撑。
        options = rx_settings | (adc_options or {})
        tail = options["filter_taps"]-1 if options["bandwidth"] is not None else 0
        guard = max(1/fa, 10*options.get("jitter_rms", 0))
        stop = (x.size+tail-1)/fa-guard
        count = int(np.floor((stop-start/fs)*fs*(1+ppm*1e-6)))+1
        rx = adc(x, sample_count=count, start_time=start/fs, clock_ppm=ppm, **options)
        if stages is not None:
            stages.update(dac=tx, channel=x, adc=rx)
        # 名义延迟不减去注入的初始采样偏差。只有评价端需要它。
        delay = self.hold_delay_seconds+tx["filter_delay_seconds"]+rx["filter_delay_seconds"]
        return dict(samples=rx["samples"], sample_rate=fs, delay_seconds=delay,
                    dac_clip=tx["clipped_by_axis"], adc_clip=rx["clipped_by_axis"],
                    clipping=(tx["clipped_fraction"], rx["clipped_fraction"]))
