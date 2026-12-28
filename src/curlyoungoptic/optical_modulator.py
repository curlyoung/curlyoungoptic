"""相位调制器、马赫曾德尔调制器和嵌套 IQ 调制器。输入为复光场和驱动电压。"""

import numpy as np

from ._validation import _as_finite_array, _as_finite_scalar
from .field import optical_combiner, voa


def _modulator_inputs(optical_field, drive, *, iq=False, constant_drive=False):
    field = _as_finite_array(optical_field, "光场", dtype=complex, dimensions=(0, 1, 2))
    voltage = _as_finite_array(drive, "驱动电压", dtype=complex if iq else float,
                               dimensions=(0, 1, 2))
    if field.ndim and field.shape != voltage.shape and not (constant_drive and not voltage.ndim):
        raise ValueError("光场须为标量或与驱动电压同形。")
    return field, voltage


def pm(optical_field, drive, *, v_pi=2.0):
    """相位调制，实驱动 u (V) 使场旋转 πu/Vπ。标量偏置可作用于整段光场。"""
    field, voltage = _modulator_inputs(optical_field, drive, constant_drive=True)
    v_pi = _as_finite_scalar(v_pi, "半波电压", positive=True)
    return field * np.exp(1j * np.pi * (voltage / v_pi))


def mzm(optical_field, drive, *, v_pi=2.0, bias=-1.0, extinction_db=np.inf):
    """推挽 MZM 的和端口复光场。场单位为 √W，驱动、偏置和半波电压单位为 V。

    令 θ = π(drive + bias)/(2 v_pi)，理想场传输系数为 cos(θ)。
    有限消光比使用 OptiCommPy 的双臂不平衡约定，保留正交残余场。

    光场可为常数或与驱动同形，驱动可为标量、一维或二维。正无穷代表
    理想平衡器件。有限消光比用非负 dB 表示，不额外归一化最大透射率。
    """
    field, voltage = _modulator_inputs(optical_field, drive)
    v_pi = _as_finite_scalar(v_pi, "半波电压", positive=True)
    bias = _as_finite_scalar(bias, "偏置电压")
    er = np.asarray(extinction_db)
    if er.ndim or er.dtype.kind not in "iuf" or np.isnan(er) or er < 0:
        raise ValueError("消光比须为非负实数标量或正无穷。")

    theta = (voltage + bias) / v_pi * (np.pi / 2)
    if np.isposinf(er):
        return field * np.cos(theta)
    # 对 ER >= 0，双臂合成系数满足 cQ/cI = 10^(-ER/20)，cI²+cQ² = 1。
    # 用倒数幅度比避免大 ER 时两项相减丢失精度。
    ratio = 10.0 ** (-float(er) / 20)
    return field * (np.cos(theta) + 1j * ratio * np.sin(theta)) / np.hypot(1, ratio)


def mzm_drive(power_w, incident_w, *, v_pi=2., bias=-1.):
    """理想平衡 MZM 在 −Vπ ≤ u+bias ≤ 0 上的功率反解，返回实电压 V。

    只反解单调支路。超出可实现功率的削波策略由波形设计者决定。
    """
    p = _as_finite_array(power_w, "目标功率", dimensions=(0, 1, 2))
    source = _as_finite_scalar(incident_w, "入射功率", positive=True)
    half = _as_finite_scalar(v_pi, "半波电压", positive=True)
    bias = _as_finite_scalar(bias, "偏置电压")
    if np.any((p < 0) | (p > source)):
        raise ValueError("目标功率必须在零和入射功率之间。")
    return -bias-2*half/np.pi*np.arccos(np.sqrt(p/source))


def iqm(optical_field, drive, *, v_pi_i=2., v_pi_q=2., v_pi_pm=2.,
        bias_i=None, bias_q=None, bias_pm=None, extinction_i_db=np.inf,
        extinction_q_db=np.inf, split_ratio=.5, combine_ratio=.5,
        loss_i_db=0., loss_q_db=0., insertion_loss_db=0., stages=None):
    """嵌套 IQ 调制器。复驱动的实、虚部为两路电压 (V)，返回和端口场 (√W)。

    允许标量光源或与驱动同形的场。半波电压分别决定默认消光点与正交移相。
    损耗均为额外功率损耗，两个输出共用末级损耗。可选 stages 保存 11 处场。
    """
    incident, u = _modulator_inputs(optical_field, drive, iq=True)
    vi, vq, vp = (_as_finite_scalar(v, "半波电压", positive=True)
                  for v in (v_pi_i, v_pi_q, v_pi_pm))
    si, sq = optical_combiner(incident, np.zeros_like(incident), power_ratio=split_ratio)
    mi = mzm(si, u.real, v_pi=vi, bias=-vi if bias_i is None else bias_i,
             extinction_db=extinction_i_db)
    mq = mzm(sq, u.imag, v_pi=vq, bias=-vq if bias_q is None else bias_q,
             extinction_db=extinction_q_db)
    rotated = pm(mq, vp / 2 if bias_pm is None else bias_pm, v_pi=vp)
    i = voa(mi, attenuation_db=loss_i_db)
    q = voa(rotated, attenuation_db=loss_q_db)
    plus, minus = optical_combiner(i, q, power_ratio=combine_ratio)
    output = voa(plus, attenuation_db=insertion_loss_db)
    if stages is not None:
        stages.update(split_i=si, split_q=sq, mzm_i=mi, mzm_q=mq, pm_q=rotated,
                      arm_i=i, arm_q=q, plus_raw=plus, minus_raw=minus, field=output,
                      field_minus=voa(minus, attenuation_db=insertion_loss_db))
    return output
