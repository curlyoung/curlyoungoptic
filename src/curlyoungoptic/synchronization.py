"""独立训练块定位、复增益估计与真实重叠区对齐；不判决、不恢复载波、不重复数据。"""

from numbers import Integral

import numpy as np
from scipy import signal

from ._validation import _as_finite_array

__all__ = ["synchronize_sequences", "align_sequences", "fit_gain"]


def _integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("索引和整数延迟不能使用布尔或浮点值。")
    return int(value)


def _bounds(bounds, size):
    if bounds is None:
        return 0, size
    if len(bounds) != 2:
        raise ValueError("有效范围必须是两个整数构成的半开区间。")
    start, stop = map(_integer, bounds)
    if not 0 <= start <= stop <= size:
        raise ValueError("有效范围超出记录。")
    return start, stop


def synchronize_sequences(received, reference, *, reference_start=0,
                          search_range=None, min_correlation=0.8, min_peak_ratio=1.2,
                          remove_dc=False, segment_length=None):
    """在 received 的半开 search_range 内寻找完整的已知训练块。

    score=|sum(rx*conj(ref))|/sqrt(sum(|rx|²)*sum(|ref|²))。默认不去均值。
    remove_dc=True 时训练块与每个候选窗分别去均值，恒定窗口得分为零。
    仅接受一个训练块及其发送帧设计位置，不读取正式数据的发送真值。
    delay=接收索引-发送索引，即 rx[k+delay] 与 tx[k] 对应。
    比较最高峰和所有其他候选位置中的次高峰，不对重复训练块强行选点。
    不足/低峰/多峰返回 success=False、delay/received_start=None；
    reason 区分记录不足、峰值太低与峰值不唯一。lags 和 scores 保留用于诊断。
    segment_length 指定分段长度时先逐段相关再加幅度，用整窗能量归一化。
    允许恒定复增益，不校正它或载波频偏。
    """
    rx = _as_finite_array(received, "接收序列", dtype=None, dimensions=(1,), nonempty=False)
    ref = _as_finite_array(reference, "训练块", dtype=None, dimensions=(1,))
    origin = _integer(reference_start)
    if origin < 0 or not np.any(ref):
        raise ValueError("训练块须非空、有能量，发送起始索引不能为负。")
    settings = np.asarray([min_correlation, min_peak_ratio])
    if (settings.dtype.kind not in "iuf" or not np.all(np.isfinite(settings))
            or not 0 <= min_correlation <= 1 or min_peak_ratio <= 1):
        raise ValueError("相关门槛须在 [0,1]，峰值比门槛须大于 1。")
    start, stop = _bounds(search_range, rx.size)
    result = {"success": False, "reason": "insufficient_samples",
              "delay": None, "received_start": None,
              "peak_correlation": 0.0, "peak_ratio": 0.0,
              "lags": np.empty(0, dtype=np.intp), "scores": np.empty(0)}
    ref = ref / np.max(np.abs(ref))
    if remove_dc:
        if np.all(ref == ref[0]):
            raise ValueError("去直流后训练块须有能量。")
        ref = ref - ref.mean()
    if stop - start < ref.size:
        return result
    # 分别缩放两条序列，避免功率求和提前溢出。
    window = rx[start:stop]
    scale = np.max(np.abs(window))
    window = window / scale if scale else window
    if remove_dc:
        # 先减公共偏置，降低强直流下局部能量相减的舍入误差。
        window = window - window.mean()
    if segment_length is None:
        correlation = signal.correlate(window, ref, mode="valid")
    else:
        step = _integer(segment_length)
        if step < 2 or remove_dc:
            raise ValueError("分段至少两个符号，不能再做整窗去直流。")
        candidates = window.size-ref.size+1
        correlation = np.zeros(candidates)
        for i in range(0, ref.size, step):
            part = ref[i:i+step]
            block = window[i:i+candidates+len(part)-1]
            correlation += abs(signal.correlate(block, part, mode="valid"))
    ones = np.ones(ref.size)
    energy = signal.convolve(np.abs(window) ** 2, ones, mode="valid")
    if remove_dc:
        # 参考已零均值，分子不变。分母逐窗扣除 N |均值|²。
        sums = signal.convolve(window, ones, mode="valid")
        floor = 32 * np.finfo(float).eps * energy.max()
        energy -= np.abs(sums) ** 2 / ref.size
        energy[energy <= floor] = 0.
    denominator = np.sqrt(np.maximum(energy, 0) * np.vdot(ref, ref).real)
    scores = np.divide(np.abs(correlation), denominator, out=np.zeros_like(energy),
                       where=denominator > 0)
    scores = np.clip(scores, 0, 1)
    lags = signal.correlation_lags(window.size, ref.size, mode="valid") + start - origin
    peak_index = int(np.argmax(scores))
    peak = float(scores[peak_index])
    second = float(np.partition(scores, -2)[-2]) if scores.size > 1 else 0.0
    ratio = peak / second if second else (np.inf if peak else 0.0)
    result.update(peak_correlation=peak, peak_ratio=ratio, lags=lags, scores=scores)
    if peak <= 0 or peak < min_correlation:
        result["reason"] = "low_correlation"
    elif ratio < min_peak_ratio:
        result["reason"] = "ambiguous_peak"
    else:
        result.update(success=True, reason=None, delay=int(lags[peak_index]),
                      received_start=int(lags[peak_index] + origin))
    return result


def align_sequences(transmitted, received, delay, *, transmitted_range=None,
                    received_range=None):
    """按已知或已估计的整数延迟求两个半开有效范围的真实交集。

    用于数据配对与评价。返回新数组，不循环、补零或重复。
    transmitted_range 可只指定独立数据区，received_range 排除捕获/滤波边缘。
    无交集时报错；不会挑选低残差片段或再次估计延迟。
    """
    tx = _as_finite_array(transmitted, "发送序列", dtype=None, dimensions=(1,))
    rx = _as_finite_array(received, "接收序列", dtype=None, dimensions=(1,))
    delay = _integer(delay)
    ta, tb = _bounds(transmitted_range, tx.size)
    ra, rb = _bounds(received_range, rx.size)
    first = max(ta, ra - delay)
    last = min(tb, rb - delay)
    if first >= last:
        raise ValueError("给定延迟和有效范围没有真实重叠数据。")
    return {"transmitted": tx[first:last].copy(), "received": rx[first + delay:last + delay].copy(),
            "transmitted_start": first, "received_start": first + delay, "count": last - first}


def fit_gain(received, training):
    """已对齐的已知训练段，拟合 received ≈ gain × training。"""
    y, d = np.asarray(received), np.asarray(training)
    if y.shape != d.shape or d.ndim != 1 or not np.any(d):
        raise ValueError("需要两个等长序列，训练符号不能全为零。")
    return np.vdot(d, y) / np.vdot(d, d)


def identify_channel(target_id, results):
    """从公开训练确认结果选择唯一来源。结果中不应含正式数据。

    results 为编号到捕获状态的映射。未命中时保留目标的具体失败原因。
    """
    hits = tuple(key for key, state in results.items() if state["success"])
    identified = hits[0] if len(hits) == 1 else None
    result = dict(results[target_id], target_id=target_id, identified_id=identified, matches=hits)
    if len(hits) > 1:
        result.update(success=False, reason="ambiguous_channel")
    elif hits and identified != target_id:
        result.update(success=False, reason="wrong_channel")
    return result
