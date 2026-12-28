from numbers import Integral

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

from ._validation import _as_finite_scalar, _two_columns

__all__ = ["dac", "adc", "four_adc", "jitter_offsets", "JITTER_MODELS"]

JITTER_MODELS = ("common", "mixed", "iq")


def _samples(values):
    values = np.asarray(values)
    if values.ndim != 1 or not values.size or values.dtype.kind not in "iufc":
        raise ValueError("电压波形必须为非空一维实/复数数组。")
    return np.asarray_chkfinite(values, dtype=complex if np.iscomplexobj(values) else float)


def _real(value, name, *, positive=False):
    array = np.asarray(value)
    if array.ndim or array.dtype.kind not in "iuf":
        raise ValueError(f"{name}必须为有限实标量。")
    value = float(array)
    if not np.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name}超出有效范围。")
    return value


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name}必须为不小于 {minimum} 的整数。")
    return int(value)


def _clock(sample_rate, simulation_rate, clock_ppm, jitter_rms):
    rate = _real(sample_rate, "转换采样率", positive=True)
    fs = _real(simulation_rate, "模拟网格采样率", positive=True)
    rate *= 1 + _real(clock_ppm, "时钟偏差") * 1e-6
    if not 0 < rate <= fs:
        raise ValueError("实际转换速率须为正，且不能高于模拟网格采样率。")
    jitter = _real(jitter_rms, "时钟抖动")
    if jitter < 0:
        raise ValueError("时钟抖动不能为负。")
    return rate, fs, jitter


def _lowpass(values, fs, rate, bandwidth, filter_taps):
    if bandwidth is None:
        return values, 0.0
    cutoff = _real(bandwidth, "低通截止频率", positive=True)
    count = _integer(filter_taps, "低通系数长度", 3)
    if count % 2 == 0 or cutoff >= rate / 2:
        raise ValueError("低通须用奇数长度，截止频率须小于实际转换速率的一半。")
    taps = signal.firwin(count, cutoff, fs=fs, window=("kaiser", 8.6))
    return signal.convolve(values, taps, mode="full"), (count - 1) / (2 * fs)


class _Quantizer:
    """固定满量程的 mid-rise 量化器，DAC 在量化后加噪，ADC 在量化前加噪。"""

    def __init__(self, voltage_range, bits, enob):
        limits = np.asarray(voltage_range)
        if limits.shape != (2,) or limits.dtype.kind not in "iuf":
            raise ValueError("voltage_range 必须为两个有限实数。")
        self.low, self.high = limits.astype(float)
        span = self.high - self.low
        if not np.isfinite(span) or span <= 0:
            raise ValueError("电压满量程必须为有限、严格递增的区间。")

        self.levels = None
        if bits is not None:
            bits = _integer(bits, "量化位数", 1)
            if bits > 24:
                raise ValueError("本模型支持 1–24 位量化。")
            self.levels = 2 ** bits
            self.step = span / self.levels
            if self.step <= 0:
                raise ValueError("量化 LSB 不能用正的有限双精度数表示。")

        self.sigma = 0.0
        if enob is not None:
            enob = _real(enob, "ENOB")
            if bits is None or not 1 <= enob <= bits:
                raise ValueError("ENOB 要求 1 <= enob <= bits，且不能与 bits=None 同时使用。")
            variance = span ** 2 * (2 ** (-2 * enob) - 2 ** (-2 * bits)) / 12
            if not np.isfinite(variance):
                raise ValueError("ENOB 附加噪声方差超出有限范围。")
            self.sigma = np.sqrt(variance)

    def add_noise(self, values, rng):
        if not self.sigma:
            return values
        noise = rng.normal(0, self.sigma, values.size)
        if np.iscomplexobj(values):
            noise = noise + 1j * rng.normal(0, self.sigma, values.size)
        return values + noise

    def quantize(self, values):
        # 复数按交错的 I/Q 两列处理，实数保持一维。
        components = values
        if np.iscomplexobj(values):
            components = np.ascontiguousarray(values).view(float).reshape(-1, 2)
        # 限幅：先统计超出量程的比例，再将电压限制在两端之间。
        outside = (components < self.low) | (components >= self.high)
        clipped = float(outside.mean()) if outside.size else 0.0
        by_axis = (clipped,)
        if outside.ndim == 2:
            by_axis = tuple(map(float, outside.mean(axis=0))) if outside.size else (0., 0.)
        volts = np.clip(components, self.low, self.high)
        # 量化：确定数字码，再用对应格的中心电压表示该码。
        codes = None
        if self.levels is not None:
            # 限幅后格号非负，转整数即向下取整。上端点归入最后一格。
            indices = (volts - self.low) / self.step
            codes = np.minimum(indices, self.levels - 1).astype(np.uint32)
            volts = self.low + (codes + 0.5) * self.step
        if np.iscomplexobj(values):
            volts = volts.view(complex).ravel()
        return volts, codes, clipped, by_axis


def _hold(levels, edges, fs, rate, jitter):
    ratio = fs / rate
    if not jitter and ratio.is_integer():
        return np.repeat(levels, int(ratio))
    # 数出每个半开保持区间内的网格点，末边沿及之后补零。
    grid = np.arange(np.ceil(edges[-1] * fs)) / fs
    boundaries = np.searchsorted(grid, edges)
    return np.repeat(np.append(levels, 0), np.diff(boundaries, append=grid.size))


def dac(samples_volts, *, sample_rate, simulation_rate, volts_per_unit=1.0, bits=8, enob=None,
        voltage_range=(-1.0, 1.0), clock_ppm=0.0, jitter_rms=0.0,
        bandwidth=None, filter_taps=129, seed=None):
    """数字幅度 → 电压 → 限幅与量化 → 零阶保持 → 可选因果重构低通。

    输入乘以 volts_per_unit 得到目标电压。默认为 1，输入直接按伏特解释。
    voltage_range 和输出 samples 均以伏特为单位。
    sample_rate 为名义更新率，simulation_rate 为模拟网格采样率，单位均为 Hz。
    返回 samples/times 为均匀模拟网格，codes 对应原输入更新样本；
    update_times 长度 N+1，含关闭有限记录的末边沿。首边沿锚定 t=0，
    其余边沿独立加入 jitter_rms 秒抖动，I/Q 共用。正 ppm 表示更快时钟。
    末边沿后输入为零；完整 FIR 尾部保留，不作自动延迟或幅度补偿。
    filter_delay_seconds 只记录 FIR 群时延，不包含保持响应。
    ENOB 仅是每更新样本、每实维的附加噪声近似，不等于芯片 SINAD。
    """
    # 1. 幅度换算为目标电压。
    scale = _real(volts_per_unit, "每单位幅度对应的电压", positive=True)
    values = _samples(samples_volts)
    if scale != 1.0:
        values = values * scale
        if not np.isfinite(values).all():
            raise ValueError("DAC 目标电压超出有限范围。")
    rate, fs, jitter = _clock(sample_rate, simulation_rate, clock_ppm, jitter_rms)
    quantizer = _Quantizer(voltage_range, bits, enob)
    rng = np.random.default_rng(seed)

    # 计算每次更新及末次保持结束的时刻。
    edges = np.arange(values.size + 1) / rate
    if jitter:
        edges[1:] += rng.normal(0, jitter, values.size)
    if not np.isfinite(edges).all() or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("DAC 更新时刻必须有限且严格递增；减小时钟抖动。")

    # 2. 限幅、量化，再按有效位数加入可选的电压噪声。
    levels, codes, clipped, by_axis = quantizer.quantize(values)
    levels = quantizer.add_noise(levels, rng)

    # 3. 零阶保持：当前电平维持到下一次更新。
    held = _hold(levels, edges, fs, rate, jitter)

    # 4. 重构低通滤波。
    output, delay = _lowpass(held, fs, rate, bandwidth, filter_taps)
    if not np.isfinite(output).all():
        raise ValueError("DAC 输出超出有限数值范围。")
    return {"samples": output, "times": np.arange(output.size) / fs,
            "update_times": edges, "codes": codes, "clipped_fraction": clipped,
            "clipped_by_axis": by_axis, "filter_delay_seconds": delay}


def adc(waveform_volts, *, sample_rate, simulation_rate, sample_count=None, start_time=0.0,
        volts_per_unit=1.0, bits=8, enob=None, voltage_range=(-1.0, 1.0), clock_ppm=0.0,
        clock_step=None, jitter_rms=0.0, bandwidth=None, filter_taps=129, seed=None, stages=None,
        time_offsets=None):
    """模拟网格电压 → 可选抗混叠 FIR → 采样 → 限幅与量化 → 数字幅度。

    输入和 voltage_range 均以伏特为单位。samples 为量化电压除以 volts_per_unit
    后的幅度，默认比例为 1。该换算不改变数字码和限幅比例。
    sample_rate 为名义采样率，simulation_rate 为模拟网格采样率，单位均为 Hz。
    waveform_volts 第一个样本的物理时间是 0。times 为实际采样时刻，
    t[k]=start_time+k/(sample_rate*(1+ppm*1e-6))+jitter[k]；I/Q 共用。
    完整卷积后整点直接取样，非整数位置用 CubicSpline 求值（滤波后至少四点），禁止外推；调用方必须预留保护区。
    clock_step=(k, ppm) 令第 k 个采样时刻之后的间隔按新 ppm 计算，时间连续。
    time_offsets 可显式提供与采样数等长的逐点时差 (s)，不能叠加 jitter_rms。
    sample_count 可为零；无抖动时传 None 自动读取到滤波尾部，不增加 ADC 后平滑。
    ENOB 噪声在采样后、量化前加入，每实维独立；不修改全局随机流。
    返回 FIR 群时延，但不从输出中删除。传入 stages 字典可记录采样前波形。
    """
    values = _samples(waveform_volts)
    scale = _real(volts_per_unit, "每单位幅度对应的电压", positive=True)
    count = None if sample_count is None else _integer(sample_count, "ADC 采样数量", 0)
    start = _real(start_time, "ADC 起始时刻")
    rate, fs, jitter = _clock(sample_rate, simulation_rate, clock_ppm, jitter_rms)
    if count is None and jitter:
        raise ValueError("有采样抖动时须明确指定采样数量并预留保护区。")
    if time_offsets is not None:
        offsets = np.asarray(time_offsets)
        if (jitter or offsets.dtype.kind not in "iuf" or offsets.shape != (count,)
                or not np.isfinite(offsets).all()):
            raise ValueError("显式时差须为等长实序列，且不能再叠加随机抖动。")
        if not np.any(offsets):
            time_offsets = None
    next_rate = rate
    if clock_step is not None:
        index, ppm = clock_step
        index = _integer(index, "速率阶跃位置", 0)
        next_rate, _, _ = _clock(sample_rate, simulation_rate, ppm, 0.)
    quantizer = _Quantizer(voltage_range, bits, enob)
    rng = np.random.default_rng(seed)

    # 1. 抗混叠低通滤波。
    filtered, delay = _lowpass(values, fs, min(rate, next_rate), bandwidth, filter_taps)
    if stages is not None:
        stages["anti_alias"] = filtered

    # 2. 采样：按 ADC 时钟读取滤波后的电压。
    step = fs / rate
    end = (filtered.size - 1) / fs
    if count is None and not 0 <= start <= end:
        raise ValueError("ADC 起始时刻超出输入记录。")
    if count == 0:
        times = np.empty(0)
        sampled = filtered[:0]
    elif (time_offsets is None and not jitter and rate == next_rate
          and step.is_integer() and (start * fs).is_integer()):
        # 整点用整数下标检查末点，避免秒数相加的舍入误差误判越界。
        first, stride = int(start * fs), int(step)
        if count is None:
            count = (filtered.size - 1 - first) // stride + 1
        if start < 0 or first + (count - 1) * stride >= filtered.size:
            raise ValueError("ADC 采样位置超出输入记录，不可外推。")
        times = (first + np.arange(count) * stride) / fs
        if not np.isfinite(times[-1]):
            raise ValueError("ADC 采样时刻必须有限。")
        sampled = filtered[first::stride][:count]
    else:
        # 自动模式先按最快时钟给出长度上界，按真实时间截断。阶跃不重启滤波器。
        size = count if count is not None else int(np.ceil((end - start) * max(rate, next_rate))) + 1
        times = start + np.arange(size) / rate
        if rate != next_rate and index < size:
            times[index:] = times[index] + np.arange(size - index) / next_rate
        if count is None:
            times = times[:np.searchsorted(times, end, side="right")]
        if jitter:
            times += rng.normal(0, jitter, count)
        if time_offsets is not None:
            times += offsets
        if (not np.isfinite(times).all() or np.any(times[1:] <= times[:-1])
                or times[0] < 0 or times[-1] > end):
            raise ValueError("ADC 采样时刻须严格递增且位于输入记录内；预留保护区，不可外推。")
        if filtered.size < 4:
            raise ValueError("ADC 三次样条插值至少需要四个网格点。")
        grid = np.arange(filtered.size) / fs
        sampled = CubicSpline(grid, filtered, extrapolate=False)(times)

    # 3. 按有效位数加入可选的电压噪声，再限幅、量化。
    sampled = quantizer.add_noise(sampled, rng)
    if not np.isfinite(sampled).all():
        raise ValueError("ADC 采样值超出有限范围。")
    volts, codes, clipped, by_axis = quantizer.quantize(sampled)

    # 4. 从码字对应的电压换回数字幅度。
    output = volts
    if scale != 1.0:
        output = volts / scale
        if not np.isfinite(output).all():
            raise ValueError("ADC 输出幅度超出有限范围。")
    return {"samples": output, "times": times, "codes": codes,
            "clipped_fraction": clipped, "clipped_by_axis": by_axis, "filter_delay_seconds": delay}


def jitter_offsets(count, model, *, rms=0., common_fraction=None, seed=None):
    """同一通道总 RMS 固定。common_fraction 为公共 RMS 占比。无抖动自动取长时返回 None。"""
    sigma = _as_finite_scalar(rms, "抖动均方根", nonnegative=True)
    if model not in JITTER_MODELS:
        raise ValueError("未知抖动类型。")
    if model == "mixed" and common_fraction is None:
        raise ValueError("混合抖动须明确指定公共 RMS 占比。")
    if common_fraction is not None and not 0 <= common_fraction <= 1:
        raise ValueError("公共 RMS 占比须在 [0, 1] 内。")
    if count is None:
        if sigma:
            raise ValueError("有采样抖动时须明确指定采样数量并预留保护区。")
        return None
    count = _integer(count, "ADC 采样数量", 0)
    rng = np.random.default_rng(seed)
    if model == "iq":
        return np.tile(rng.normal(0., sigma, (count, 2)), (1, 2))
    shared = rng.normal(0., sigma, (count, 1))
    if model == "common":
        return np.repeat(shared, 4, axis=1)
    individual = rng.normal(0., sigma*np.sqrt(1-common_fraction**2), (count, 4))
    return shared*common_fraction+individual


def four_adc(voltage, *, model="common", rms=0., common_fraction=None,
             seed=None, sample_count=None, stages=None, **adc_options):
    """两列复电压按 XI、XQ、YI、YQ 独立量化。无抖动时可采到滤波尾部。"""
    x = _two_columns(voltage)
    seeds = np.random.SeedSequence(seed).generate_state(5)
    offsets = jitter_offsets(sample_count, model, rms=rms,
                             common_fraction=common_fraction, seed=seeds[0])
    channels = np.column_stack((x[:, 0].real, x[:, 0].imag, x[:, 1].real, x[:, 1].imag))
    rx = []
    for j, key in enumerate(("xi", "xq", "yi", "yq")):
        branch = {} if stages is not None else None
        rx.append(adc(channels[:, j], sample_count=sample_count, seed=seeds[j+1], stages=branch,
                      time_offsets=None if offsets is None else offsets[:, j], **adc_options))
        if stages is not None:
            stages[key] = branch
    values = np.column_stack([r["samples"] for r in rx])
    times = np.column_stack([r["times"] for r in rx])
    return dict(samples=values[:, ::2]+1j*values[:, 1::2], times=times,
                offsets=np.zeros_like(times) if offsets is None else offsets,
                codes=None if rx[0]["codes"] is None else np.column_stack([r["codes"] for r in rx]),
                clipped_fraction=[r["clipped_fraction"] for r in rx],
                filter_delay_seconds=rx[0]["filter_delay_seconds"])
