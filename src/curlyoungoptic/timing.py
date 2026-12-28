from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .channel import average_power

__all__ = ["timing_error", "recover_clock", "PIController", "track_clock", "clock_drift",
           "lagrange4", "timing_metrics", "track_dual_clock", "CLOCK_STRATEGIES"]

CLOCK_STRATEGIES = ("single", "independent", "equal", "adaptive")


def _observations(values, *, ndim):
    """允许二进制观测，单个检测区间与整段波形使用相同的实/复精度。"""
    x = np.asarray(values)
    if x.ndim not in ndim or x.dtype.kind not in "biufc":
        raise ValueError("定时观测的形状或类型无效。")
    return np.asarray_chkfinite(x, dtype=complex if np.iscomplexobj(x) else float)


def _ted(previous, midpoint, following, method):
    if method == "standard":
        return (midpoint.conjugate() * (following - previous)).real
    return abs(midpoint) ** 2 * (abs(previous) ** 2 - abs(following) ** 2)


def _check_method(method):
    if method not in ("standard", "modified"):
        raise ValueError("method must be 'standard' or 'modified'")


def timing_error(samples, method="standard"):
    """返回 [前符号点, 半符号中点, 后符号点] 对应的实数 TED 值。
    输入形状 (3,) 返回标量，(3, N) 按列计算并返回 N 个值。

    standard: Re(conj(midpoint) * (following-previous))。
    modified: |midpoint|² * (|previous|²-|following|²)。不作功率归一化。
    """
    _check_method(method)
    values = _observations(samples, ndim=(1, 2))
    if values.shape[0] != 3:
        raise ValueError("samples must contain exactly three observations")
    result = _ted(*values, method)
    return float(result) if values.ndim == 1 else result


def recover_clock(signal_samples, sps=2, *, method="standard", kp=1e-3,
                  ki=1e-6, start=2.0, max_ppm=500.0, remove_dc=False, normalize=False):
    """通过 Gardner TED 和 PI 环路恢复时钟，始终输出每符号两个点。

    sps 是输入的名义采样点数/符号，至少为 2。start 是首个符号点的输入
    坐标，至少为 1；不足一个完整插值区间时返回空结果。采样位置不回绕。
    每条输入构造一次 not-a-knot 三次样条，禁止外推。保留首尾实验保护区，
    查询坐标满足 1 <= p < N-2；不使用真实数据标签，也不补零。

    remove_dc 和 normalize 只作用于 TED，依次用整段输入均值去直流、
    按处理后的均方根归一化。默认均关闭。输出样本始终保持原电压或复幅度，
    symbols、symbol_positions 和 midpoints 是交织输出的视图。

    对第 k 个完整区间，T_k=sps+rate_k，先在 p_k、p_k+T_k/2、p_k+T_k
    取样并计算 e_k，再更新 rate_{k+1}=clip(rate_k-ki*e_k)，
    p_{k+1}=p_k+sps+rate_{k+1}-kp*e_k。只有 rate 被 max_ppm 限幅。

    返回 samples/sample_positions 为长度 2K 的数组：偶数位置是符号点，
    奇数位置是其后的中点。timing_error/sps_estimate 长度 K；后者记录
    该区间实际用于 TED 插值的 T_k。下一符号输出位置还包含 PI 修正，
    因而最终相邻输出的跨度不必严格等于 T_k。
    """
    _check_method(method)
    values = _observations(signal_samples, ndim=(1,))
    parameters = np.asarray([sps, kp, ki, start, max_ppm])
    if parameters.dtype.kind not in "biuf" or not np.all(np.isfinite(parameters)):
        raise ValueError("loop parameters must be finite real numbers")
    sps, kp, ki, position, max_ppm = parameters.astype(float)
    if sps < 2 or kp < 0 or ki < 0 or position < 1 or not 0 <= max_ppm < 1e6:
        raise ValueError("require sps>=2, kp/ki>=0, start>=1 and 0<=max_ppm<1e6")
    dc = values.mean() if remove_dc and values.size else 0.
    rms = np.sqrt(average_power(values - dc)) if normalize and values.size else 1.
    if rms == 0:
        raise ValueError("定时检测输入没有交流能量，无法归一化。")
    rate = 0.0
    rate_limit = sps * max_ppm * 1e-6
    outputs, positions, errors, periods = [], [], [], []
    spline = (CubicSpline(np.arange(values.size), values, bc_type="not-a-knot",
                          extrapolate=False) if values.size >= 4 else None)
    while position + sps + rate < values.size - 2:
        period = sps + rate
        triple = spline([position, position + period / 2, position + period])
        detector = (triple - dc) / rms if remove_dc or normalize else triple
        error = _ted(*detector, method)
        next_rate = min(rate_limit, max(-rate_limit, rate - ki * error))
        next_position = position + sps + next_rate - kp * error
        if not np.isfinite(error) or not np.isfinite(next_position):
            raise ValueError("non-finite timing loop; check signal scale and gains")
        if next_position <= position + period / 2:
            raise ValueError("timing loop is not monotonic; reduce gains or signal scale")
        outputs.extend(triple[:2])
        positions.extend((position, position + period / 2))
        errors.append(error)
        periods.append(period)
        rate, position = next_rate, next_position
    samples = np.asarray(outputs, dtype=values.dtype)
    positions = np.asarray(positions, dtype=float)
    return {
        "samples": samples, "sample_positions": positions,
        "symbols": samples[::2], "midpoints": samples[1::2],
        "symbol_positions": positions[::2],
        "timing_error": np.asarray(errors, dtype=float),
        "sps_estimate": np.asarray(periods, dtype=float),
    }


def _interpolate(a, b, c, d, t):
    # 相对于右端点 i+1 的分数位置为 t。只访问 i-1 到 i+2。
    return (a*((1-t*t)*t/6) + b*(((t+1)*t/2-1)*t)
            + c*((.5-t-.5*t*t)*t+1) + d*((t+1)*(t+2)*t/6))


def _cubic(x, p, i=None):
    if i is None:
        i = int(p)
    if x.ndim == 2:
        # 共享时钟每次只处理 4×2 个点。对两列用同一公式，避免逐项创建小数组。
        return np.array([_interpolate(*col, p-i-1) for col in zip(*x[i-1:i+3].tolist())])
    return _interpolate(x[i-1], x[i], x[i+1], x[i+2], p-i-1)


def _shift_window(x, fraction):
    """接收机已校验的 N+3 点支撑区。N 个连续点共用一次四点权重计算。"""
    if not fraction:
        return x[1:-2]
    return _interpolate(x[:-3], x[1:-2], x[2:-1], x[3:], fraction-1)


def lagrange4(samples, position):
    """对一维时间序列逐点做四点 Lagrange 插值，禁止外推。"""
    x = _observations(samples, ndim=(1,))
    p = np.asarray_chkfinite(position, dtype=float)
    if np.any((p < 1) | (p >= len(x)-2)):
        raise ValueError("插值位置缺少四点支撑。")
    y = _cubic(x, p, p.astype(np.intp))
    return y.item() if not p.ndim else y


@dataclass
class PIController:
    """误差到下一步的修正。单位为 ADC 采样间隔，积分与总修正分别限幅。"""
    kp: float = .035
    ki: float = .00008
    max_ppm: float = 1200.
    max_step: float = .22

    def reset(self, sps):
        args = np.asarray_chkfinite([self.kp, self.ki, self.max_ppm, self.max_step], float)
        if np.any(args < 0) or self.max_step >= sps/2 or self.max_ppm >= 5e5:
            raise ValueError("PI 参数须非负，修正量小于半个符号。")
        self.rate = 0.
        self.limit = self.max_ppm*sps*1e-6
        self.sps = sps

    def step(self, error):
        """只接收当前误差，返回下次检测周期和本次相对名义步长的总修正。"""
        self.rate = min(self.limit, max(-self.limit, self.rate-self.ki*error))
        correction = self.rate-self.kp*error
        return self.sps+self.rate, min(self.max_step, max(-self.max_step, correction))


def track_clock(samples, sps, *, start=2., method="standard", controller=None,
                scale=1., detector_gain=1.):
    """有限窗口 Gardner。控制器只能看到截至 ready_index 的观测所产生的误差。

    start 是本地振荡器的初相（采样点），与真实帧位置无关。scale、detector_gain
    在独立记录标定。samples 交织符号与中点，输出保留输入的物理尺度。
    """
    x = _observations(samples, ndim=(1,))
    return _track(x, sps, start, method, controller, scale, detector_gain)


def _track(x, sps, start, method, controller, scale, detector_gain, strategy=None, driver=0):
    _check_method(method)
    sps, p, scale, gain = np.asarray_chkfinite([sps, start, scale, detector_gain], float).tolist()
    if sps < 2 or p < 1 or scale <= 0 or gain <= 0:
        raise ValueError("每符号至少 2 点，起点至少为 1，标定值须为正。")
    loop = PIController() if controller is None else controller
    loop.reset(sps)
    period = sps
    output, positions, trace = [], [], []
    errors, weights = [], []
    if strategy:
        weight = np.eye(2)[driver] if strategy == "single" else np.full(2, .5)
        power = np.zeros(2)
    while p+period < len(x)-2:
        mid, end = p+period/2, p+period
        a, m, b = _cubic(x, p), _cubic(x, mid), _cubic(x, end)
        e = _ted(a/scale, m/scale, b/scale, method)/gain
        if strategy:
            errors.append(e)
            if strategy == "adaptive":
                # 近 64 个符号的可用功率，深衰落时降低该路贡献。全暗时等权。
                power += ((abs(a)**2+abs(m)**2)/(2*scale**2)-power)/64
                total = power.sum()
                weight = power/total if total > 1e-8 else np.full(2, .5)
            weights.append(weight)
            e = weight @ e
        next_period, step = loop.step(float(e))
        if not (sps/2 < next_period < 1.5*sps and abs(step) < sps/2):
            raise ValueError("控制器输出超过半个符号。")
        output.extend((a, m))
        positions.extend((p, mid))
        trace.append((e, period, step, int(end)+2))
        p, period = p+sps+step, next_period
    y = np.asarray(output, dtype=x.dtype).reshape((-1,)+x.shape[1:])
    t = np.asarray(positions)
    err, periods, steps, ready = np.asarray(trace, float).reshape(-1, 4).T
    result = dict(samples=y, sample_positions=t, symbols=y[::2], midpoints=y[1::2],
                  symbol_positions=t[::2], timing_error=err, sps_estimate=periods,
                  correction=steps, ready_index=ready.astype(int))
    if strategy:
        result.update(timing_error=np.asarray(errors).reshape(-1, 2),
                      weights=np.asarray(weights).reshape(-1, 2), combined_error=err,
                      relative_slips=0, relative_crossings=0, overlap=len(err))
    return result


def track_dual_clock(samples, sps, *, strategy="equal", driver=0, start=2.,
                     method="standard", controller=None, scale=1., detector_gain=1.):
    """双偏振 Gardner。共享时钟返回一列位置，两套时钟返回两列。

    独立时钟按同一 ADC 原点启动，以半符号为配对界限。首次相对滑移后
    停止给 MIMO 交付数据，保留两路完整诊断，重新配对需要再次同步。
    """
    x = _observations(samples, ndim=(2,))
    if x.shape[1] != 2 or strategy not in CLOCK_STRATEGIES or driver not in (0, 1):
        raise ValueError("需要两列样本、有效环路结构和驱动列 0 或 1。")
    if strategy != "independent":
        return _track(x, sps, start, method, controller, scale, detector_gain, strategy, driver)

    paths = [_track(col, sps, start, method, deepcopy(controller), scale, detector_gain)
             for col in x.T]
    n = min(len(path["symbols"]) for path in paths)
    dx = paths[1]["symbol_positions"][:n]-paths[0]["symbol_positions"][:n]
    offset = np.floor(dx/sps+.5).astype(int)
    # 只在进入相邻整数编号的 ±1/4 符号后确认滑移，避免在边界上反复计数。
    confirmed = offset[abs(dx/sps-offset) <= .25]
    bad = np.flatnonzero(abs(dx) >= sps/2)
    overlap = int(bad[0]) if bad.size else n
    result = {}
    for key in paths[0]:
        stop = 2*overlap if key in ("samples", "sample_positions") else overlap
        result[key] = np.column_stack([path[key][:stop] for path in paths])
    result.update(paths=paths, overlap=overlap, relative_slips=int(abs(np.diff(confirmed)).sum()),
                  relative_crossings=int(abs(np.diff(offset)).sum()),
                  combined_error=result["timing_error"], weights=None)
    return result


def clock_drift(symbol_positions, sps):
    """按未回绕取样坐标拟合平均 ADC 频率偏差 (ppm)。"""
    p = _observations(symbol_positions, ndim=(1,))
    if len(p) < 2 or sps <= 0 or np.iscomplexobj(p):
        raise ValueError("拟合需要至少两个实位置和正名义周期。")
    k = np.arange(len(p))-(len(p)-1)/2
    return (np.dot(k, p-p.mean())/np.dot(k, k)/sps-1)*1e6


def timing_metrics(error_ui, *, tolerance=.06, hold=64, timeout=None):
    """离线评价未折叠的符号相位误差。区分首次连续捕获与最后越界后的稳定。"""
    e = _observations(error_ui, ndim=(1,))
    if not e.size or hold < 1 or tolerance <= 0 or np.iscomplexobj(e):
        raise ValueError("传入实误差、正容限与保持长度。")
    good = abs(e) <= tolerance
    counts = np.r_[0, np.cumsum(good)]
    hits = np.flatnonzero(counts[hold:]-counts[:-hold] == hold)
    confirmation = int(hits[0]+hold-1) if hits.size else None
    if timeout is not None and confirmation is not None and confirmation >= timeout:
        confirmation = None
    last = np.flatnonzero(~good)
    stable = int(last[-1]+1) if last.size else 0
    suffix = e[len(e)*3//4:]
    return dict(captured=confirmation is not None, capture=confirmation,
                stable=stable if stable+hold <= len(e) else None,
                rms_ui=float(np.sqrt(np.mean(suffix**2))),
                slips=int(np.abs(np.diff(np.floor(e+.5))).sum()),
                excursions=int(np.sum(good[:-1] & ~good[1:])))
