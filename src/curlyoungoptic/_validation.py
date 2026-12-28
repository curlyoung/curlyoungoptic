"""信道、调制和光器件共用的双精度数值检查。"""

import numpy as np


def _as_finite_array(value, name, *, dtype=float, dimensions=None, nonempty=True):
    """电压等实量用 float，光场用 complex，数字序列用 None 保留实/复类型。

    同精度时可能共享输入内存，调用方不得原地修改。
    """
    array = np.asarray(value)
    if dimensions is not None and array.ndim not in dimensions:
        raise ValueError(f"{name}的维度必须为 {dimensions}。")
    if nonempty and array.size == 0:
        raise ValueError(f"{name}不能为空。")
    if array.dtype.kind not in ("iuf" if dtype is float else "iufc"):
        raise TypeError(f"{name}必须为{'实数' if dtype is float else '实/复数'}，不接受布尔或非数值类型。")
    if dtype is None:
        dtype = complex if np.iscomplexobj(array) else float
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray_chkfinite(array, dtype=dtype)


def _as_finite_scalar(value, name, *, positive=False, nonnegative=False):
    """实数标量，按物理参数的取值范围检查正值或非负值。"""
    value = float(_as_finite_array(value, name, dimensions=(0,)))
    if positive and value <= 0:
        raise ValueError(f"{name}必须大于零。")
    if nonnegative and value < 0:
        raise ValueError(f"{name}不能为负数。")
    return value


def _symbol_rates(symbol_rate, sps, simulation_sps):
    """由共同的符号周期确定数字端与模拟网格的采样率（Hz）。"""
    rate = _as_finite_scalar(symbol_rate, "符号率", positive=True)
    for n in (sps, simulation_sps):
        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("每符号采样点数须为不小于 2 的整数。")
    if simulation_sps < sps:
        raise ValueError("模拟网格不能比数字采样网格稀疏。")
    return rate * sps, rate * simulation_sps


def _two_columns(x):
    y = _as_finite_array(x, "双列信号", dtype=complex, dimensions=(2,))
    if y.shape[1] != 2:
        raise ValueError("输入须恰有两列。")
    return y


def _constellation(points):
    """已标定的复星座，按标签排序。无须从训练块或正式数据推断幅度。"""
    z = _as_finite_array(points, "参考星座", dtype=complex, dimensions=(1,))
    if z.size < 2 or np.unique(z).size != z.size:
        raise ValueError("参考星座须至少有两个互异的点且不能重复。")
    return z
