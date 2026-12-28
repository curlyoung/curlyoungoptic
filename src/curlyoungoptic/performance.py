"""已对齐数据的 BER/SER、接收灵敏度、多电平眼高、RMS EVM 与 AWGN 理论。"""

from numbers import Integral

import numpy as np
from scipy.linalg import norm
from scipy.stats import norm as gaussian

from curlyoungoptic._validation import _as_finite_array, _as_finite_scalar
from curlyoungoptic.source import ints_to_bits
from .modulation import gray_mapping

__all__ = ["error_rates", "ber_threshold", "receiver_sensitivity", "eye_heights", "evm_rms",
           "theoretical_error_rates"]


def error_rates(transmitted_bits, received_bits, *, bits_per_symbol=1):
    """统计已对齐硬比特的错误数、BER/SER 与各比特位置的错误数。

    接受一维、非空、等长的整数/布尔 0/1 数组；长度须能被正整数
    bits_per_symbol 整除。按高位在前的连续比特组定义符号；某组至少
    一位出错即计为一个符号错误。bit_errors_by_position 长度为每符号
    比特数，用于保留各位置统计，不假定同一符号内各比特错误独立。
    不同步、不解调、不截断、不补零，不修改输入；本函数不估计置信区间。
    """
    if isinstance(bits_per_symbol, (bool, np.bool_)) or not isinstance(bits_per_symbol, Integral):
        raise TypeError("每符号比特数必须为整数，不接受布尔值。")
    bits_per_symbol = int(bits_per_symbol)
    if bits_per_symbol <= 0:
        raise ValueError("每符号比特数必须为正。")
    transmitted, received = np.asarray(transmitted_bits), np.asarray(received_bits)
    for name, bits in (("发送", transmitted), ("接收", received)):
        if bits.ndim != 1 or bits.size == 0:
            raise ValueError(f"{name}比特必须为一维非空数组。")
        if bits.dtype.kind not in "biu":
            raise TypeError(f"{name}比特必须使用整数或布尔类型。")
        if not np.all((bits == 0) | (bits == 1)):
            raise ValueError(f"{name}比特只能为 0 或 1。")
    if transmitted.shape != received.shape:
        raise ValueError("发送与接收比特必须等长且已对齐。")
    if transmitted.size % bits_per_symbol:
        raise ValueError("比特数量必须能被每符号比特数整除。")
    mismatches = (transmitted != received).reshape(-1, bits_per_symbol)
    bit_errors = int(np.count_nonzero(mismatches))
    symbol_errors = int(np.count_nonzero(np.any(mismatches, axis=1)))
    bit_count, symbol_count = transmitted.size, mismatches.shape[0]
    return {"bit_count": bit_count, "bit_errors": bit_errors, "ber": bit_errors/bit_count,
            "symbol_count": symbol_count, "symbol_errors": symbol_errors,
            "ser": symbol_errors/symbol_count,
            "bit_errors_by_position": np.count_nonzero(mismatches, axis=0)}


def ber_threshold(level_db, ber, *, target_ber):
    """在严格递增的 dB 坐标上寻找唯一目标交点。缺测和零误码只给区间。"""
    power = _as_finite_array(level_db, "扫描量", dimensions=(1,))
    target = _as_finite_scalar(target_ber, "目标 BER", positive=True)
    if target >= 1 or np.any(np.diff(power) <= 0):
        raise ValueError("目标 BER 须小于 1，扫描量须严格递增。")
    rates = np.asarray(ber, dtype=object)
    if rates.shape != power.shape:
        raise ValueError("每个扫描量须对应一个 BER 或缺测标记。")
    valid = np.flatnonzero([r is not None for r in rates])
    rates = _as_finite_array(rates[valid].tolist(), "BER", nonempty=False)
    if np.any((rates < 0) | (rates > 1)):
        raise ValueError("BER 须在 [0, 1] 内。")
    result = dict(status="no_data", threshold_db=None, bracket_db=None,
                  range_db=None, ber_range=None)
    if not valid.size:
        return result
    result.update(range_db=power[valid[[0, -1]]].tolist(),
                  ber_range=[float(rates.min()), float(rates.max())])
    meets = rates <= target
    if np.any(meets[:-1] & ~meets[1:]):
        return result | dict(status="ambiguous")
    if not meets.any():
        return result | dict(status="above_range")
    k = np.argmax(meets)
    hi = valid[k]
    if rates[k] == target:
        return result | dict(status="measured", threshold_db=float(power[hi]))
    if k == 0:
        return result | dict(status="below_range")
    lo = valid[k-1]
    result["bracket_db"] = power[[lo, hi]].tolist()
    if hi != lo + 1 or rates[k] == 0:
        return result | dict(status="gap" if hi != lo + 1 else "zero_errors")
    crossing = np.interp(np.log10(target), np.log10(rates[[k, k-1]]), power[[hi, lo]])
    return result | dict(status="interpolated", threshold_db=float(crossing))


def receiver_sensitivity(power_dbm, ber, *, target_ber):
    """从接收功率严格递增的扫描估计目标 BER 处的功率（dBm）。

    只在唯一的下降交点处插值，横轴为 dBm，纵轴为 log10(BER)。
    None 表示该点没有有效判决。跳过失败点或遇到零错误时只给区间，
    不跨空缺插值、不代填 BER、不外推。达标后又超标视为交点不明确。
    """
    r = ber_threshold(power_dbm, ber, target_ber=target_ber)
    return dict(status=r["status"], sensitivity_dbm=r["threshold_db"], bracket_dbm=r["bracket_db"],
                power_range_dbm=r["range_db"], ber_range=r["ber_range"])


def eye_heights(symbols, voltages, *, points):
    """按完整实星座升序分组，返回相邻电平的有符号开口（V）。

    用相邻两组的上档最小值减下档最大值。适用于电压随符号递增的链路，
    负值表示样本范围交叠。发送真值仅用于离线评价。
    """
    sent = _as_finite_array(symbols, "发送符号", dimensions=(1,))
    volts = _as_finite_array(voltages, "判决电压", dimensions=(1,))
    levels = np.sort(_as_finite_array(points, "星座电平", dimensions=(1,)))
    observed, group = np.unique(sent, return_inverse=True)
    if len(levels) < 2 or sent.shape != volts.shape or not np.array_equal(observed, levels):
        raise ValueError("符号与电压须等长并完整覆盖互异的星座电平。")
    lo = np.full(levels.size, np.inf)
    hi = np.full(levels.size, -np.inf)
    np.minimum.at(lo, group, volts)
    np.maximum.at(hi, group, volts)
    return lo[1:] - hi[:-1]


def evm_rms(transmitted_symbols, received_symbols):
    """返回参考辅助 RMS EVM：norm(rx-tx)/norm(tx)，无量纲，不是百分数。

    接受已对齐、一维非空等长的有限实/复数；参考总能量必须非零。
    不去均值，不分别归一化，不拟合增益/相位，不使用判决符号代替真值。
    相同输入返回 0；正常双精度数值范围之外的非有限误差/范数/比值报错。
    百分数为 100*EVM，dB 为 20*log10(EVM)，零值对应 -inf dB。
    """
    transmitted = _as_finite_array(transmitted_symbols, "发送符号", dtype=None, dimensions=(1,))
    received = _as_finite_array(received_symbols, "接收符号", dtype=None, dimensions=(1,))
    if transmitted.shape != received.shape:
        raise ValueError("发送与接收符号必须等长且已对齐。")
    reference_norm = norm(transmitted, check_finite=False)
    if not np.isfinite(reference_norm) or reference_norm <= 0:
        raise ValueError("参考符号的范数必须为可表示的有限正数。")
    with np.errstate(over="ignore", invalid="ignore"):
        error = received-transmitted
        ratio = norm(error) / reference_norm
    if not np.isfinite(ratio):
        raise ValueError("EVM 超出双精度范围。")
    return float(ratio)


def _pam_transitions(levels, deviation):
    """等间隔实电平的 ML 区域转移概率，行是发送电平，列是判决电平。"""
    edges = np.r_[-np.inf, (levels[:-1]+levels[1:])/2, np.inf]
    lower = (edges[:-1]-levels[:, None])/deviation
    upper = (edges[1:]-levels[:, None])/deviation
    # 正尾用 sf 的差，避免两个接近 1 的 cdf 相减丢失小概率。
    return np.where(lower >= 0, gaussian.sf(lower)-gaussian.sf(upper),
                    gaussian.cdf(upper)-gaussian.cdf(lower))


def theoretical_error_rates(ebn0_db, order, mode):
    """等概率、已知时序、正确尺度、逐符号 ML、AWGN 下的精确 BER/SER。

    返回 {ber, ser}；ebn0_db 为有限实标量或数组，输出保持其形状，
    标量返回 float。每符号 k=log2(M) 位，N0=Es/(k*EbN0)，每实维
    噪声方差为 N0/2；实模型总噪声功率 N0/2，复模型为 N0。

    支持二次幂 PAM、二次幂方形 QAM、2/4-PSK。Gray 标签严格复用
    gray_mapping；PAM/QAM 按高斯 ML 区域转移概率和标签 Hamming 距离
    求和，不使用 BER≈SER/k。2/4-PSK 使用精确式，避免把高阶 PSK
    近似用于 BPSK。高阶 PSK、APSK、非均匀 MAP 或有残余 ISI 时不适用。
    理论尾概率可能小至浮点下溢为零；有限但不可表示为正 EbN0 的输入报错。
    """
    if not isinstance(mode, str) or mode not in ("pam", "qam", "psk"):
        raise ValueError("理论接口仅支持 pam、方形 qam 和 2/4-psk。")
    points = gray_mapping(order, mode, normalize=True)
    if mode == "psk" and order not in (2, 4):
        raise ValueError("PSK 精确理论仅支持 2/4 阶，不提供高阶近似。")
    ebn0_db = np.asarray(ebn0_db)
    if ebn0_db.dtype.kind not in "iuf":
        raise TypeError("Eb/N0 必须使用实数数值类型。")
    with np.errstate(over="ignore", invalid="ignore"):
        ebn0_db = ebn0_db.astype(np.float64)
        gamma = np.power(10., ebn0_db/10)
    if not np.all(np.isfinite(ebn0_db)) or not np.all(np.isfinite(gamma) & (gamma > 0)):
        raise ValueError("Eb/N0 必须有限且能转换为正的有限线性值。")
    if mode == "psk":
        ber = gaussian.sf(np.sqrt(2.)*np.sqrt(gamma))
        ser = ber if order == 2 else 2*ber-ber**2
    else:
        width = int(order).bit_length()-1
        # 蛇形方形 QAM 的 Gray 标签可分为两组独立的轴标签。
        # 每轴能量和比特数都减半，归一化为 PAM 后 Eb/N0 不变。
        if mode == "qam":
            width //= 2
            order = 1 << width
            points = gray_mapping(order, "pam", normalize=True)
        permutation = np.argsort(points)
        levels = points[permutation]
        labels = ints_to_bits(permutation, width)
        hamming = np.count_nonzero(labels[:, None, :] != labels[None, :, :], axis=2)
        ber, ser = np.empty(gamma.shape), np.empty(gamma.shape)
        energy = np.mean(levels ** 2)
        for index in np.ndindex(gamma.shape):
            deviation = np.sqrt(energy / (2 * width)) / np.sqrt(gamma[index])
            transitions = _pam_transitions(levels, deviation)
            # 直接累加错误区域，避免极低误码下 1-P(correct) 的消减误差。
            np.fill_diagonal(transitions, 0.)
            ber[index] = np.sum(transitions * hamming) / (order * width)
            axis_ser = np.sum(transitions) / order
            ser[index] = axis_ser if mode == "pam" else axis_ser * (2 - axis_ser)
    if ebn0_db.ndim == 0:
        return {"ber": float(ber), "ser": float(ser)}
    return {"ber": ber, "ser": ser}
