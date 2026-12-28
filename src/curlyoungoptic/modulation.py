from math import isqrt
from numbers import Integral

import numpy as np
from scipy.spatial.distance import cdist

from ._validation import _as_finite_array
from .source import bits_to_ints, ints_to_bits

__all__ = ["pam_constellation", "qam_constellation", "psk_constellation",
           "apsk_constellation", "gray_code", "gray_mapping",
           "modulate_gray", "random_symbols", "qpsk", "calibrate_levels", "detect_symbols", "demodulate_gray"]

APSK_DEFAULT_RING_BITS = {16: 1, 32: 2, 64: 2, 128: 3, 256: 3, 512: 4, 1024: 4}


def gray_code(bit_count):
    """返回 Gray 码字符串列表，第 i 项为 i XOR (i >> 1)。"""
    if isinstance(bit_count, (bool, np.bool_)) or not isinstance(bit_count, Integral):
        raise TypeError("Gray 码位数必须为整数。")
    if bit_count < 1:
        raise ValueError("Gray 码位数必须为正整数。")
    return [format(index ^ (index >> 1), f"0{bit_count}b") for index in range(1 << int(bit_count))]


def _order_bits(order):
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral):
        raise TypeError("调制阶数必须为整数，不接受布尔值。")
    order = int(order)
    if order < 2 or order & (order - 1):
        raise ValueError("调制阶数必须是不小于 2 的二次幂。")
    return order.bit_length() - 1


def pam_constellation(order):
    """返回 float64 电平 −(M−1), …, −1, +1, …, M−1，尚未按标签排序。"""
    _order_bits(order)
    return np.arange(-(order - 1), order, 2, dtype=np.float64)


def qam_constellation(order):
    """返回参考项目蛇形排列的二维 complex128 方形 QAM 星座。"""
    bit_count = _order_bits(order)
    if bit_count % 2:
        raise ValueError("QAM 阶数必须是二次幂的完全平方数，如 4、16、64。")
    side = 1 << (bit_count // 2)
    levels = pam_constellation(side)
    grid = levels[None, :] + 1j * levels[::-1, None]
    grid[1::2] = grid[1::2, ::-1]
    return grid


def psk_constellation(order):
    """按逆时针相位顺序返回 complex128 单位圆星座，从 +1 开始。"""
    _order_bits(order)
    if order == 2:
        return np.array([1, -1], dtype=np.complex128)
    if order == 4:
        return np.array([1, 1j, -1, -1j], dtype=np.complex128)
    return np.exp(2j * np.pi * np.arange(order) / order)


def apsk_constellation(order, *, ring_bits=None, phase_offset_rad=None):
    """返回参考 apskConst 的多环星座，输出 complex128。"""
    bit_count = _order_bits(order)
    if ring_bits is None:
        if order not in APSK_DEFAULT_RING_BITS:
            raise ValueError("该 APSK 阶数没有默认环参数，请显式指定 ring_bits。")
        ring_bits = APSK_DEFAULT_RING_BITS[order]
    if isinstance(ring_bits, (bool, np.bool_)) or not isinstance(ring_bits, Integral):
        raise TypeError("ring_bits 必须为整数。")
    if not 0 <= ring_bits < bit_count:
        raise ValueError("ring_bits 必须满足 0 <= ring_bits < log2(M)。")
    ring_count = 1 << int(ring_bits)
    points_per_ring = int(order) // ring_count
    if phase_offset_rad is None:
        phase_offset_rad = np.pi / points_per_ring
    offset = np.asarray(phase_offset_rad)
    if offset.ndim != 0:
        raise ValueError("相位偏移必须为标量。")
    if offset.dtype.kind not in "iuf":
        raise TypeError("相位偏移必须为实数，不接受布尔值。")
    with np.errstate(over="ignore", invalid="ignore"):
        offset = float(offset)
    if not np.isfinite(offset):
        raise ValueError("相位偏移必须在双精度范围内有限。")
    radii = np.sqrt(-np.log1p(-(np.arange(ring_count) + 0.5) / ring_count))
    rings = radii[:, None] * psk_constellation(points_per_ring)
    rings[::2] = rings[::2, ::-1]
    return rings.reshape(-1) * np.exp(1j * offset)


def gray_mapping(order, mode, *, normalize=False, ring_bits=None, phase_offset_rad=None):
    """返回按二进制标签 0..M−1 排序的一维星座。

    类别仅为小写 pam/qam/psk/apsk。APSK 专属参数不能用于其他类别。
    归一化固定除以等概率星座平均能量的平方根，不按实际样本块计算。
    PAM 返回 float64，其他类别返回 complex128；数值均无物理单位。
    """
    _order_bits(order)
    if not isinstance(mode, str):
        raise TypeError("星座类型必须为字符串。")
    if mode not in ("pam", "qam", "psk", "apsk"):
        raise ValueError("星座类型仅支持 pam、qam、psk、apsk。")
    if not isinstance(normalize, (bool, np.bool_)):
        raise TypeError("星座归一化选项必须是布尔值。")
    if mode != "apsk" and (ring_bits is not None or phase_offset_rad is not None):
        raise ValueError("环位数与相位偏移参数只用于 APSK。")
    if mode == "apsk":
        raw = apsk_constellation(order, ring_bits=ring_bits, phase_offset_rad=phase_offset_rad)
    else:
        generators = {"pam": pam_constellation, "qam": qam_constellation, "psk": psk_constellation}
        raw = generators[mode](order)
    # 物理位置 i 对应 Gray 标签 i^(i>>1)，直接写入标签索引，无需字符串或排序。
    positions = np.arange(order, dtype=np.intp)
    labels = positions ^ (positions >> 1)
    points = np.empty(order, dtype=raw.dtype)
    points[labels] = raw.reshape(-1)
    if normalize:
        points = points / np.sqrt(np.mean(np.abs(points) ** 2))
    return points


def modulate_gray(bits, order, mode, *, normalize=False, ring_bits=None, phase_offset_rad=None):
    """将一维整数/布尔 0/1 比特按高位在前映射为新符号数组。

    每 log2(M) 位产生一个符号；不补零，不修改输入。
    允许具有明确整数/布尔 dtype 的空流，发送/接收必须使用相同星座参数。
    """
    points = gray_mapping(
        order, mode,
        normalize=normalize, ring_bits=ring_bits, phase_offset_rad=phase_offset_rad
    )
    bits = np.asarray(bits)
    if bits.ndim != 1:
        raise ValueError("比特流必须是一维数组。")
    width = _order_bits(order)
    if bits.size % width:
        raise ValueError("比特流长度必须能被 log2(M) 整除，不自动补零。")
    labels = bits_to_ints(bits.reshape(-1, width))
    return points[labels]


def _map_penalty(size, variance, priors):
    """扣除共同代价，均匀先验沿用 ML，零概率点代价为无穷大。"""
    variance = np.asarray(variance)
    if variance.ndim != 0 or variance.dtype.kind not in "iuf":
        raise TypeError("MAP 每实维噪声方差必须为实数标量。")
    variance = float(variance)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("MAP 每实维噪声方差必须为有限正数。")
    if priors is None:
        return None

    priors = np.asarray(priors)
    if priors.shape != (size,):
        raise ValueError("先验概率形状必须为 (M,)，与星座逐项对应。")
    if priors.dtype.kind not in "iuf":
        raise TypeError("先验概率必须使用实数数值类型。")
    with np.errstate(over="ignore", invalid="ignore"):
        priors = priors.astype(np.float64, copy=False)
        total = priors.sum()
    if np.any(priors < 0) or not np.isclose(total, 1.0, rtol=0, atol=1e-12):
        raise ValueError("先验概率必须非负、有限且总和为 1。")

    active = priors > 0
    logs = np.log(priors[active])
    penalty = np.full(size, np.inf)
    with np.errstate(over="ignore"):
        penalty[active] = variance * (2 * (logs.max() - logs))
    if not np.all(np.isfinite(penalty[active])):
        raise ValueError("MAP 先验代价超出有限数值范围。")
    return penalty


def _nearest_labels(received, points, penalty):
    """实电压按一列计算，复数才分 I/Q。分块限制距离矩阵的大小。"""
    # 方形 gray QAM 的高位只选 Q，低位只选 I。先核对标签排列再分轴，
    # 每个样本只比较 2√M 个实距离。任意点集与非均匀先验继续做联合判决。
    side = isqrt(points.size)
    if penalty is None and side >= 8 and side**2 == points.size and np.iscomplexobj(points):
        square = points.reshape(side, side)
        if (square.real == square[0].real).all() and (square.imag == square[:, :1].imag).all():
            i = _nearest_labels(received.real, square[0].real, None)
            q = _nearest_labels(received.imag, square[:, 0].imag, None)
            return q*side+i

    if np.iscomplexobj(points) or np.iscomplexobj(received):
        grid = np.ascontiguousarray(points, dtype=complex).view(float).reshape(-1, 2)
        data = np.ascontiguousarray(received, dtype=complex).view(float).reshape(-1, 2)
    else:
        grid, data = points[:, None], received[:, None]
    labels = np.empty(received.size, dtype=np.intp)
    block_size = 4096
    for start in range(0, received.size, block_size):
        block = slice(start, start + block_size)
        costs = cdist(data[block], grid, metric="sqeuclidean")
        if not np.all(np.isfinite(costs)):
            raise ValueError("接收信号超出距离计算的有限数值范围。")
        if penalty is not None:
            try:
                with np.errstate(over="raise"):
                    costs += penalty
            except FloatingPointError as exc:
                raise ValueError("判决代价超出有限数值范围。") from exc
        labels[block] = np.argmin(costs, axis=1)
    return labels


def random_symbols(count, seed, order=4, mode="psk"):
    """等概率 gray 数据。前导和载荷可分别选择调制格式及独立随机流。"""
    width = _order_bits(order)
    bits = np.random.default_rng(seed).integers(0, 2, size=width*count, dtype=np.uint8)
    return modulate_gray(bits, order, mode, normalize=True), bits


def qpsk(count, seed):
    """局部随机流的单位能量 QPSK 符号及对应 gray 比特。"""
    return random_symbols(count, seed)


def calibrate_levels(voltages, labels, *, order):
    """用完整的独立训练段标定任意阶实电平。按标签返回均值，按电压升序返回门限。"""
    values = _as_finite_array(voltages, "标定电压", dimensions=(1,))
    labels = np.asarray(labels)
    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("标定至少需要两档电平。")
    if (labels.shape != values.shape or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= order)):
        raise ValueError("标定标签须为从 0 到阶数减一的整数，与电压一一对应。")
    labels = labels.astype(np.intp, copy=False)
    counts = np.bincount(labels, minlength=order) if order <= labels.size else None
    if counts is None or not counts.all():
        raise ValueError(f"标定段须覆盖全部 {order} 档电平。")
    levels = np.bincount(labels, weights=values) / counts
    ordered = np.sort(levels)
    if np.any(np.diff(ordered) <= 32 * np.finfo(float).eps * np.max(np.abs(levels))):
        raise ValueError("标定电平重合，无法判决。")
    return levels, (ordered[:-1] + ordered[1:]) / 2


def detect_symbols(received, points, *, rule="ml", noise_variance=None, probabilities=None):
    """对一维实/复观测做硬判决，返回 symbols 和 labels，等代价选最小标签。

    points 按标签排序，允许任意非空、有限、互异的点集。ML 取最近点。
    MAP 最小化 |y-c|² - 2*noise_variance*log(p)，方差按每个实维给出。
    probabilities 按标签排列，默认均匀，零概率点不参与判决。
    """
    if not isinstance(rule, str) or rule not in ("ml", "map"):
        raise ValueError("判决规则仅支持小写 ml 或 map。")
    points = _as_finite_array(points, "星座", dtype=None, dimensions=(1,))
    if np.unique(points).size != points.size:
        raise ValueError("星座必须非空且各点互不重复。")
    received = _as_finite_array(received, "接收符号", dtype=None, dimensions=(1,), nonempty=False)

    penalty = None
    if rule == "map":
        penalty = _map_penalty(points.size, noise_variance, probabilities)
    elif noise_variance is not None or probabilities is not None:
        raise ValueError("noise_variance 和 probabilities 仅供 map 使用。")

    labels = _nearest_labels(received, points, penalty)
    return {"symbols": points[labels], "labels": labels}


def demodulate_gray(received, order, mode, *,
                    normalize=False, ring_bits=None, phase_offset_rad=None,
                    rule="ml", noise_variance=None, probabilities=None):
    """复用 detect_symbols 硬判决并恢复展平 uint8 Gray 比特流。

    默认 ml，保留原最近点结果和精确等距时最小标签的约定。
    map 的 noise_variance 是每实维噪声方差，probabilities 按二进制标签排序；
    星座尺度仍由 gray_mapping 参数决定，不改成先验加权归一化。
    对自定义尺度/点集先调用 detect_symbols，再用 ints_to_bits 反映射。
    不估计或校正增益、相位、定时，不输出软信息。
    """
    points = gray_mapping(
        order, mode,
        normalize=normalize,
        ring_bits=ring_bits, phase_offset_rad=phase_offset_rad
    )
    detected = detect_symbols(
        received, points, rule=rule, noise_variance=noise_variance, probabilities=probabilities
    )
    return ints_to_bits(detected["labels"], _order_bits(order)).ravel()
