from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from _baseband import PAM_LOOP, device_link, device_waveform, reference_coordinates
from _lesson import BLUE, STYLE, figure, label, panels, report, start, table
from curlyoungoptic.modulation import modulate_gray
from curlyoungoptic.source import generate_bits
from curlyoungoptic.timing import clock_drift, recover_clock, timing_error


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数
SYMBOL_COUNT = 65536
SYMBOL_RATE = 1000
TAIL_COUNT = 16384
SPS = 8
SPAN = 16
ROLLOFF = 0.25
OFFSET = 0.2
PPM = 100
SNR_DB = 24
METHODS = ("standard", "modified")
CASES = [("Zero", 0, 0, None), ("Positive", OFFSET, PPM, None),
         ("Negative", -OFFSET, -PPM, None), ("Noisy", OFFSET, PPM, SNR_DB)]


# 1. 固定偏差与眼图
def fixed_grid(root, symbols):
    rate, sps, span, alpha = SYMBOL_RATE, SPS, SPAN, ROLLOFF
    count, offset, ppm = len(symbols), OFFSET, PPM
    print("\n1. 固定偏差与眼图")
    eye_rows = []
    fig, axes = panels(1, 3, width=11, height=3.7, sharey=True)
    eye = np.linspace(-1, 1, 65)
    for axis, shift in zip(axes, (-offset, 0, offset)):
        wave, nominal, _ = device_waveform(symbols[:4096], symbol_rate=rate, sps=sps,
                                           span=span, rolloff=alpha, offset=shift)
        spline = CubicSpline(np.arange(wave.size), wave, extrapolate=False)
        if shift == 0:
            # 小数位置不能直接作数组下标，先用相邻两个样本说明线性插值。
            i = int(nominal)
            fraction = nominal - i
            linear = wave[i] + fraction * (wave[i + 1] - wave[i])
            cubic = spline(nominal).item()
            print(f"位置 {nominal:.4f}，相邻样本 {wave[i]:.6f}、{wave[i+1]:.6f}，"
                  f"线性插值 {linear:.6f}，三次样条 {spline(nominal):.6f}")
        centers = nominal + np.arange(min(count, 4096)) * sps
        traces = spline(centers[128:192, None] + eye * sps)
        axis.plot(eye, traces.T, color=BLUE, alpha=0.17, lw=1.2)
        axis.axvline(0, color="black", linestyle="--")
        axis.set(title=label(f"起点偏差 {shift:+g} Ts", f"ADC offset {shift:+g} Ts"),
                 xlabel=label("相对时间 / 符号周期", "Time / Ts"))
        rms = np.sqrt(np.mean((spline(centers) - symbols[:centers.size]) ** 2))
        eye_rows.append((shift, nominal, rms))
        print(f"偏差 {shift:+g} Ts，固定网格幅度 RMS {rms:.6f}")
    axes[0].set_ylabel(label("幅度", "Amplitude"))
    figure(root, fig, "01_eyes")
    table(root, "eye", "offset_ui,nominal_index,amplitude_rms", eye_rows)

    # 2. 时钟漂移与插值
    print("\n2. 时钟漂移与插值")
    fig, axes = panels(width=11, height=4)
    drift_ui = []
    for drift in (-ppm, ppm):
        error = np.arange(count) * (1 / (1 + drift * 1e-6) - 1)
        axes[0].plot(error, label=f"{drift:+g} ppm")
        drift_ui.append(error[-1])
        print(f"{drift:+g} ppm，相对首点累积偏差 {error[-1]:+.5f} Ts")
    axes[0].set(xlabel=label("符号序号", "Symbol index"), ylabel=label("累积偏差 / 符号周期", "Accumulated error / Ts"))
    # 用上一幅图最右侧的正偏差记录观察插值位置。
    center = centers[128]
    grid = np.arange(int(center) - sps, int(center) + sps + 1)
    axes[1].plot((grid - center) / sps, wave[grid], "o", label=label("匹配输出", "Matched samples"))
    axes[1].plot(eye, spline(center + eye * sps), label=label("三次样条", "Cubic spline"))
    axes[1].plot(0, spline(center), "rx", label=label("名义位置", "Nominal position"))
    axes[1].set(xlabel=label("相对时间 / 符号周期", "Time / Ts"), ylabel=label("幅度", "Amplitude"))
    for ax in axes:
        ax.legend()
    figure(root, fig, "02_drift")
    table(root, "interpolation", "adc_index,relative_time_ui,sample",
          zip(grid, (grid-center)/sps, wave[grid]))
    return dict(first_sample=eye_rows[1][1], linear=linear, cubic=cubic,
                eye_rms=[r[2] for r in eye_rows], drift_ui=drift_ui)


# 3. Gardner 定时误差检测
def detector_curves(root, symbols):
    count, rate, sps, span, alpha = len(symbols), SYMBOL_RATE, SPS, SPAN, ROLLOFF
    print("\n3. Gardner 定时误差检测")
    detectors, slopes = [], []
    print("三点 [1, 0.1, -1] 的检测值", [timing_error([1, 0.1, -1], m) for m in METHODS])
    fig, axes = panels(width=11, height=4)
    shifts = np.linspace(-0.45, 0.45, 61)
    for rolloff in sorted({0.05, alpha, 0.5}):
        wave, nominal, _ = device_waveform(symbols[:8448], symbol_rate=rate, sps=sps,
                                           span=span, rolloff=rolloff)
        spline = CubicSpline(np.arange(wave.size), wave, extrapolate=False)
        positions = nominal + np.arange(128, min(count - 2, 8320)) * sps
        queries = positions + np.array([[0], [0.5], [1]]) * sps
        curves = []
        for shift in shifts:
            triples = spline(queries + shift * sps)
            curves.append([timing_error(triples, m).mean() for m in METHODS])
        detectors.extend((rolloff, offset_ui, *row) for offset_ui, row in zip(shifts, curves))
        mid = len(shifts)//2
        gain = np.asarray(curves[mid+1]) - curves[mid-1]
        slopes.append((rolloff, *(gain / (shifts[mid+1]-shifts[mid-1]))))
        for axis, curve in zip(axes, np.transpose(curves)):
            axis.plot(shifts, curve, label=rf"$\alpha = {rolloff:g}$")
    titles = (r"Standard Gardner   $m(b-a)$", r"Modified   $m^2(a^2-b^2)$")
    for axis, title in zip(axes, titles):
        axis.set(title=title, xlabel=label("取样偏差 / 符号周期", "Sampling offset / Ts"),
                 ylabel=label("平均检测值", "Mean detector output"), xticks=np.arange(-3, 4) * 0.15)
        axis.axhline(0, color="black", linewidth=0.7)
        axis.axvline(0, color="black", linewidth=0.7, linestyle="--")
        axis.legend(loc="upper left")
    figure(root, fig, "03_detector")
    table(root, "curves", "rolloff,offset_ui,standard,modified", detectors)
    table(root, "slopes", "rolloff,standard,modified", slopes)
    return slopes


# 4. PI 环路与时钟恢复
def track_cases(root, symbols):
    count, tail = len(symbols), TAIL_COUNT
    rate, sps, span, alpha = SYMBOL_RATE, SPS, SPAN, ROLLOFF
    print("\n4. PI 环路与时钟恢复")
    fig, axes = panels(3, 2, width=12, height=9)
    tracking, traces = [], []
    for case, shift, drift, snr in CASES:
        wave, nominal, _ = device_waveform(symbols, symbol_rate=rate, sps=sps, span=span, rolloff=alpha,
                                           offset=shift, ppm=drift, snr_db=snr, noise_seed=10)
        for column, method in enumerate(METHODS):
            result = recover_clock(wave, sps, method=method, start=nominal, **PAM_LOOP)
            positions = result["symbol_positions"]
            # 模拟器的真实偏差只传给评分步骤。
            q = reference_coordinates(positions, nominal, sps=sps, span=span, offset=shift, ppm=drift)
            error = q - np.arange(q.size)
            valid = np.flatnonzero((q >= 0) & (q <= count - 1))[-tail:]
            integer = int(np.rint(np.median(error[valid])))
            rms = np.sqrt(np.mean((error[valid] - integer) ** 2))
            estimate = clock_drift(positions[valid], sps)
            tracking.append((method, case, len(valid), integer, rms, estimate))
            print(f"{method:8s} {case:8s} 末段 {valid.size}，整数偏移 {integer}，"
                  f"相位 RMS {rms:.6f} Ts，估计 {estimate:+.4f} ppm")
            axes[0, column].plot(error, label=case)
            axes[1, column].plot((result["sps_estimate"] / sps - 1) * 1e6, label=case)
            if case == "Positive":
                ted = result["timing_error"][:1024]
                axes[2, column].plot(ted, color=BLUE, lw=.85)
                traces.extend((method, k, positions[k], error[k], result["sps_estimate"][k], e)
                              for k, e in enumerate(ted))
                if method == "standard":
                    print("正偏差实验末段前五个符号点的幅度:", result["symbols"][valid[:5]])
            axes[0, column].set(title=method, ylabel=label("时差 / 符号周期", "Timing error / Ts"))
            axes[1, column].set(ylabel=label("周期修正 / ppm", "Period estimate (ppm)"))
            axes[2, column].set(xlabel=label("符号间隔", "Symbol interval"),
                                ylabel=label("正偏差下的检测值", "TED (positive offset)"))
    for ax in axes[0]:
        ax.legend(ncols=2, loc="upper right")
    figure(root, fig, "04_loop")
    table(root, "tracking", "method,case,valid,integer_offset,phase_rms_ui,ppm", tracking)
    table(root, "feedback", "method,k,position,error_ui,sps,ted", traces)
    return tracking


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(symbol_count=SYMBOL_COUNT, tail_count=TAIL_COUNT, seed=25, noise_seed=10,
                     symbol_rate=SYMBOL_RATE, sps=SPS, span=SPAN, rolloff=ROLLOFF,
                     cases=CASES, loop=PAM_LOOP, methods=METHODS, offset=OFFSET, ppm=PPM,
                     eye_symbols=4096, eye_rows=[128, 192], eye_steps=32, ted_rows=[128, 8320],
                     ted_offsets=[-.45, .45, 61], rolloffs=sorted({.05, ROLLOFF, .5}),
                     link=device_link(SYMBOL_RATE, SPS), origin_ui=.5))
    count, tail = SYMBOL_COUNT, TAIL_COUNT
    if count < 192 or not 2 <= tail <= count:
        raise ValueError("眼图至少需要 192 个符号，拟合末段须在 2 到总符号数之间。")
    symbols = modulate_gray(generate_bits(2 * count, seed=25), 4, "pam")
    fixed = fixed_grid(root, symbols)
    slopes = detector_curves(root, symbols)
    tracking = track_cases(root, symbols)
    return report(root, **fixed, gains=slopes,
                  integer_offsets=[r[3] for r in tracking], runs=len(tracking))


if __name__ == "__main__":
    main()
    plt.show()
