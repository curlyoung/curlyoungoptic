from numbers import Integral

import numpy as np
from scipy.special import softmax
from scipy.stats import entropy

from ._validation import _as_finite_array, _as_finite_scalar

__all__ = ["int_to_bits", "bits_to_int", "ints_to_bits", "bits_to_ints", "generate_bits", "generate_symbols"]


def _validate_bit_width(bit_width):
    """内部共享检查：将正整数宽度转换为 Python int。"""
    if isinstance(bit_width, (bool, np.bool_)) or not isinstance(bit_width, Integral):
        raise TypeError("比特宽度必须为整数，不接受布尔值或浮点数。")
    bit_width = int(bit_width)
    if bit_width <= 0:
        raise ValueError("比特宽度必须大于零。")
    return bit_width


def _nonnegative_integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("数量必须是整数，不接受布尔或浮点数。")
    value = int(value)
    if value < 0:
        raise ValueError("数量不能为负。")
    return value


def _integer_to_bytes(integer_value, bit_width):
    """检查非负整数是否满足指定比特宽度，并转换为固定字节长度的字节序列。"""
    if isinstance(integer_value, (bool, np.bool_)) or not isinstance(integer_value, Integral):
        raise TypeError("整数值必须为整数，不接受布尔值或浮点数。")
    integer_value = int(integer_value)
    # 按指定比特宽度检查溢出，防止展开后丢弃超宽的有效高位。
    if integer_value < 0 or integer_value.bit_length() > bit_width:
        raise ValueError("整数值必须非负且能由指定比特宽度完整表示。")
    return integer_value.to_bytes((bit_width + 7) // 8, "big")


def int_to_bits(integer_value, bit_width):
    """将非负整数转换为固定宽度、高位在前的 uint8 数组。

    超出指定宽度时抛出 ValueError。字节转换使用 Python int，支持超过 64 位的整数。
    """
    bit_width = _validate_bit_width(bit_width)
    packed = np.frombuffer(_integer_to_bytes(integer_value, bit_width), dtype=np.uint8)
    # 按字节展开，避免逐位移位。切片去掉凑整字节时补在高位的零。
    return np.unpackbits(packed, bitorder="big")[-bit_width:]


def bits_to_int(bit_values):
    """高位在前的一维非空整数/布尔比特 → Python int，不修改输入。"""
    bit_values = np.asarray(bit_values)
    if bit_values.ndim != 1 or bit_values.size == 0:
        raise ValueError("比特必须是一维非空序列。")
    return bits_to_ints(bit_values[None, :])[0]


def ints_to_bits(integer_values, bit_width):
    """逐行转换一维整数序列，沿用单值转换的位宽检查和高位在前约定。

    返回 uint8 比特组，空输入返回 (0, bit_width)，保留指定列宽。
    """
    bit_width = _validate_bit_width(bit_width)
    # 普通星座的整数标签可由 NumPy 一次展开，宽整数仍走任意精度路径。
    if (isinstance(integer_values, np.ndarray) and integer_values.ndim == 1
            and integer_values.dtype.kind in "iu" and bit_width <= 8):
        if np.any(integer_values < 0) or np.any(integer_values >= 1 << bit_width):
            raise ValueError("整数必须非负且能由指定位宽完整表示。")
        return np.unpackbits(integer_values.astype(np.uint8)[:, None], axis=1)[:, -bit_width:]
    # object 保留超过 64 位的 Python 整数及原始元素类型。
    integer_values = np.asarray(integer_values, dtype=object)
    if integer_values.ndim != 1:
        raise ValueError("批量整数必须是一维序列。")
    byte_count = (bit_width + 7) // 8
    packed = b"".join(_integer_to_bytes(value, bit_width) for value in integer_values)
    byte_groups = np.frombuffer(packed, dtype=np.uint8).reshape(-1, byte_count)
    return np.unpackbits(byte_groups, axis=1, bitorder="big")[:, -bit_width:]


def bits_to_ints(bit_groups):
    """将二维整数或布尔比特组逐行转为 Python int，零行返回空列表。"""
    bit_groups = np.asarray(bit_groups)
    if bit_groups.ndim != 2 or bit_groups.shape[1] == 0:
        raise ValueError("比特组必须是列数大于零的二维数组。")
    if bit_groups.dtype.kind not in "biu":
        raise TypeError("比特组必须使用整数或布尔类型。")
    if not np.all((bit_groups == 0) | (bit_groups == 1)):
        raise ValueError("比特值只能为 0 或 1。")
    # packbits 在低位补零，右移相同位数恢复原始标签。
    packed = np.packbits(bit_groups, axis=1, bitorder="big")
    padding = (-bit_groups.shape[1]) % 8
    if packed.shape[1] == 1:
        return (packed[:, 0] >> padding).tolist()
    return [int.from_bytes(row, "big") >> padding for row in packed]


def generate_bits(count=1000, seed=None):
    """生成一维等概率 uint8 随机比特，默认 1000 位，数量可为零。

    指定 seed 会重置 np.random 模块级函数共享的随机状态。
    seed 为 None 时从当前状态继续抽样。
    """
    count = _nonnegative_integer(count)
    if seed is not None:
        np.random.seed(seed)
    return np.random.randint(0, 2, size=count).astype(np.uint8)


def _prepare_symbol_distribution(constellation, mode, distribution, factor):
    """检查星座与分布参数，返回星座点、逐点能量和抽样概率。"""
    points = _as_finite_array(constellation, "星座", dtype=None, dimensions=(1,))
    if np.unique(points).size != points.size:
        raise ValueError("星座点必须互不重复。")
    with np.errstate(over="ignore", under="ignore"):
        energies = np.abs(points) ** 2
    if not np.all(np.isfinite(energies)):
        raise ValueError("星座能量超出双精度范围。")
    if mode == "uniform":
        probabilities = np.full(points.size, 1 / points.size)
    elif mode == "custom":
        if distribution is None:
            raise ValueError("custom 模式须通过 distribution 提供逐点概率。")
        probabilities = np.asarray(distribution)
        if probabilities.shape not in ((points.size,), (points.size, 1)):
            raise ValueError("概率形状必须为 (M,) 或 (M,1)，并与星座逐点对应。")
        probabilities = _as_finite_array(probabilities, "概率").reshape(-1)
        if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, rtol=0, atol=1e-12):
            raise ValueError("概率须非负且和为 1。")
    else:
        if factor is None:
            raise ValueError("maxwell-boltzmann 模式须显式提供 factor。")
        factor = np.asarray(factor)
        if factor.ndim != 0:
            raise TypeError("整形因子必须为实数标量。")
        factor = _as_finite_scalar(factor, "整形因子", nonnegative=True)
        # 减去最小能量，避免强整形时全部权重下溢；概率比不变。
        with np.errstate(over="ignore", under="ignore"):
            probabilities = softmax(-factor * (energies - energies.min()))
    probabilities = probabilities / probabilities.sum()
    return points, energies, probabilities


def _normalize_symbol_energy(points, energies, probabilities):
    """按理论概率将平均符号能量归一化为 1，返回星座与缩放尺度。"""
    weighted_energy = float(np.dot(probabilities, energies))
    if not np.isfinite(weighted_energy) or weighted_energy <= 0:
        raise ValueError("加权星座能量必须为有限正数。")
    scale = float(np.sqrt(weighted_energy))
    actual_constellation = points / scale
    if not np.all(np.isfinite(actual_constellation)):
        raise ValueError("归一化星座超出双精度范围。")
    return actual_constellation, scale


def generate_symbols(count=1000, seed=None, constellation=None, *,
                     mode="uniform", distribution=None, factor=None):
    """从给定的一维非空星座抽样，默认对各点使用均匀概率。

    mode="custom" 通过 distribution 指定逐点概率，接受 (M,) 或 (M,1)，须有限、非负且和为 1。
    mode="maxwell-boltzmann" 须显式提供非负有限的 factor，根据原始点的能量计算概率。
    按概率加权单位能量缩放星座；标签为输入索引，保留实/复数类型，不修改输入。
    返回符号、标签、实际星座、概率、归一化尺度和熵；seed 遵循全局 np.random 规则。
    """
    count = _nonnegative_integer(count)
    points, energies, probabilities = _prepare_symbol_distribution(constellation, mode, distribution, factor)
    actual_constellation, scale = _normalize_symbol_energy(points, energies, probabilities)
    if seed is not None:
        np.random.seed(seed)
    labels = np.random.choice(points.size, size=count, p=probabilities)
    return {"symbols": actual_constellation[labels], "labels": labels,
            "constellation": actual_constellation, "probabilities": probabilities,
            "normalization_scale": scale,
            "entropy_bits": float(entropy(probabilities, base=2))}
