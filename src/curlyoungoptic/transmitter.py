"""光发射机。输入为实驱动，时间沿第 0 轴，光场单位 √W。

指定 simulation_rate（Hz）和该网格上的光源（标量或等长复场）。
dac_options=None 表示已给出电压 (V)。传入含 sample_rate 的 DAC 参数时，
输入是 DAC 更新序列，幅度到电压的换算只由 DAC 执行一次。
"""

import numpy as np

from ._validation import _as_finite_array, _as_finite_scalar
from .converter import dac
from .optical_modulator import mzm

__all__ = ["intensity_transmitter"]


def _drive(samples, rate, options, stages):
    values = _as_finite_array(samples, "驱动波形", dtype=float, dimensions=(1,))
    rate = _as_finite_scalar(rate, "模拟采样率", positive=True)
    record = dict(simulation_rate=rate, dac_clip=None, dac_clip_by_axis=None, dac_delay_seconds=0.)
    if options is not None:
        tx = dac(values, simulation_rate=rate, **options)
        values = tx["samples"]
        record.update(dac_clip=tx["clipped_fraction"], dac_clip_by_axis=tx["clipped_by_axis"],
                      dac_delay_seconds=tx["filter_delay_seconds"])
        if stages is not None:
            stages["dac"] = tx
    if stages is not None:
        stages["drive"] = values
    record["drive_peak"] = max(np.max(np.abs(values.real)), np.max(np.abs(values.imag)))
    return values, record


def intensity_transmitter(samples, *, optical_field, simulation_rate, dac_options=None,
                          stages=None, **mzm_options):
    """实波形经可选 DAC 和推挽 MZM。偏置、半波电压和消光比透传给器件。"""
    drive, record = _drive(samples, simulation_rate, dac_options, stages)
    record["field"] = mzm(optical_field, drive, **mzm_options)
    if stages is not None:
        stages["field"] = record["field"]
    return record
