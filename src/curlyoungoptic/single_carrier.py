"""单载波复基带帧。整机接收只读训练、载荷长度、名义速率和观测。"""

import numpy as np

from .filter import matched_filter
from .framing import Frame
from .modulation import qpsk
from .synchronization import fit_gain, synchronize_sequences
from .timing import track_clock


Burst = Frame


def decode_burst(clock, form, sample_rate, *, correct_frequency=False, candidates=(0.,),
                 return_search=False):
    """从未去载波的定时输出定位。频率斜率用实际恢复的分数位置作自变量。"""
    z, p = clock["symbols"], clock["symbol_positions"]
    h = form.training
    state = dict(success=False, clock=clock)
    if len(z) < len(h):
        return dict(state, reason="insufficient_samples")
    if correct_frequency:
        # 短相关只给出候选。较大偏差时在预先约定的频率网格上搜索。
        short = h[:128]
        estimates = []
        for hz in candidates:
            trial = z if hz == 0 else z*np.exp(-2j*np.pi*hz*p/sample_rate)
            peak = synchronize_sequences(trial, short)
            estimates.append((peak["peak_correlation"], hz, peak))
        if not estimates:
            raise ValueError("频率搜索网格不能为空。")
        _, coarse, loc = max(estimates, key=lambda q: q[0])
    else:
        loc = synchronize_sequences(z, h)
    state["peak"] = loc["peak_correlation"]
    if return_search:
        # 保存实际用于第一次定位的完整或短训练搜索，避免诊断时重新跑一遍。
        state["search"] = loc
    if not loc["success"]:
        return dict(state, reason=loc["reason"])
    first = loc["received_start"]
    end = first+len(h)
    if first+form.size > len(z):
        return dict(state, reason="short_frame")
    frequency = 0.
    if correct_frequency:
        t = (p-p[first])/sample_rate
        stripped = z[first:end]*h.conj()*np.exp(-2j*np.pi*coarse*t[first:end])
        slope = np.polyfit(t[first:end], np.unwrap(np.angle(stripped)), 1)[0]
        frequency = coarse+slope/(2*np.pi)
        z = z*np.exp(-2j*np.pi*frequency*t)
        confirm = synchronize_sequences(z, h)
        if not confirm["success"] or confirm["received_start"] != first:
            return dict(state, reason=confirm["reason"] or "training_moved")
        state["peak"] = confirm["peak_correlation"]
    gain = fit_gain(z[first:end], h)
    if abs(gain) < 1e-12:
        return dict(state, reason="weak_training")
    data = z[first+form.data]/gain
    return dict(state, success=True, reason=None, first=first, gain=gain, frequency_hz=frequency,
                symbols=data, bits=form.decide(data),
                positions=p[first+form.data])


def receive(samples, form, sample_rate, *, sps=8, span=16, rolloff=.25,
            scale=1., controller=None, correct_frequency=False, candidates=(0.,), return_search=False):
    """输入为已选频的基带，时钟环不知道前缀长度、增益或实际时刻。"""
    y = matched_filter(samples, sps, span, rolloff)
    clock = track_clock(y, sps, scale=scale, controller=controller)
    return decode_burst(clock, form, sample_rate, correct_frequency=correct_frequency,
                        candidates=candidates, return_search=return_search)


receive_qpsk = receive
