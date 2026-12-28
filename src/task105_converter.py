from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from _baseband import device_link
from _lesson import STYLE, figure, label, panels, report, start, table
from curlyoungoptic.converter import adc, dac
from curlyoungoptic.baseband import matched_waveform
from curlyoungoptic.modulation import modulate_gray
from curlyoungoptic.source import generate_bits


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数
SYMBOL_COUNT = 4096
SYMBOL_RATE = 1000
SPS = 8
SIMULATION_SPS = 64
SPAN = 16
ROLLOFF = 0.25
VOLTS_PER_UNIT = 0.25


# 1. 电压范围与量化
def conversion(root, fs, fa):
    rate, sps = SYMBOL_RATE, SPS
    print("\n1. 电压范围与量化")
    ramp = np.linspace(-1.25, 1.25, 1001)
    quantized = adc(ramp, sample_rate=fa, simulation_rate=fa, sample_count=ramp.size, bits=3)
    print("输入电压、码字、输出电压")
    for i in (0, 100, 500, 620, 900):
        print(f'{ramp[i]:6.2f} {quantized["codes"][i]} {quantized["samples"][i]:7.3f}')
    print("限幅比例", quantized["clipped_fraction"])
    table(root, "quantization", "input_v,code,output_v", zip(ramp, quantized["codes"], quantized["samples"]))
    fig, axes = panels(width=11, height=4)
    axes[0].plot(ramp, ramp, "--", label=label("输入", "Input"))
    axes[0].step(ramp, quantized["samples"], where="post", label="3-bit ADC")
    axes[0].set(xlabel=label("输入 / V", "Input (V)"), ylabel=label("输出 / V", "Output (V)"))
    for limit in (-1, 1):
        axes[0].axvline(limit, color="gray", linestyle=":")

    # 2. 零阶保持与重构滤波
    print("\n2. 零阶保持与重构滤波")
    voltage = 0.75 * np.sin(2 * np.pi * 0.5 * rate * np.arange(6 * sps) / fs)
    held = dac(voltage, sample_rate=fs, simulation_rate=fa, bits=12)
    filtered = dac(voltage, sample_rate=fs, simulation_rate=fa, bits=12, bandwidth=1.5 * rate,
                   filter_taps=2 * SIMULATION_SPS + 1)
    delay = filtered["filter_delay_seconds"]
    print("数字采样率、模拟网格速率 (Hz)、重构滤波延迟 (s)", fs, fa, delay)
    axes[1].plot(np.arange(voltage.size) / fs * 1e3, voltage, "k.", label=label("更新时刻", "Updates"), zorder=3)
    axes[1].step(held["times"] * 1e3, held["samples"], where="post", label=label("零阶保持", "Zero-order hold"))
    axes[1].plot(filtered["times"] * 1e3, filtered["samples"], label=label("重构低通", "Low-pass output"))
    axes[1].set(xlim=(0, 4 / rate * 1e3),
                xlabel=label("时间 / ms", "Time (ms)"), ylabel=label("电压 / V", "Voltage (V)"))
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure(root, fig, "01_conversion")
    sine_peak_index = np.argmax(filtered["samples"][:int(2*fa/rate)])
    table(root, "reconstruction", "time_s,held_v,lowpass_v",
          zip(held["times"], held["samples"], filtered["samples"]))
    return quantized["clipped_fraction"], filtered["times"][sine_peak_index]*1e3


# 3. 信号采样与抗混叠滤波
def aliasing(root, fs, fa):
    rate, sps = SYMBOL_RATE, SPS
    print("\n3. 信号采样与抗混叠滤波")
    time = np.arange(40 * SIMULATION_SPS) / fa
    # 高频干扰在采样后会折叠到同一个低频，两个分量初相相同。
    tone = fs / 8
    wave = 0.4 * (np.cos(2 * np.pi * tone * time) + np.cos(2 * np.pi * (fs - tone) * time))
    # 两条支路均从零时刻开始，保留因果滤波延迟，选取同一段稳态数据测量。
    cutoff = 2 * tone
    raw = adc(wave, sample_rate=fs, simulation_rate=fa, sample_count=40 * sps, bits=None)
    pre_taps = signal.firwin(2 * SIMULATION_SPS + 1, cutoff, fs=fa, window=("kaiser", 8.6))
    post_taps = signal.firwin(2 * sps + 1, cutoff, fs=fs, window=("kaiser", 8.6))
    after = signal.lfilter(post_taps, [1], raw["samples"])
    before = signal.lfilter(pre_taps, [1], wave)
    protected = adc(before, sample_rate=fs, simulation_rate=fa, sample_count=40 * sps, bits=None)

    fig, axes = panels(2, 4, width=14, height=6)
    amplitudes = []
    stages = [
        (label("输入", "Input"), wave, fa, "C0"),
        (label("直接采样", "Direct ADC"), raw["samples"], fs, "C3"),
        (label("先采样再低通", "ADC then low-pass"), after, fs, "C1"),
        (label("先低通再采样", "Low-pass then ADC"), protected["samples"], fs, "C2"),
    ]
    for col, (stage_name, values, sample_rate, color) in enumerate(stages):
        top, bottom = axes[:, col]
        t = time if col == 0 else raw["times"]
        if col == 0:
            top.plot(time * 1e3, wave, color=color)
        else:
            if col == 3:
                top.plot(time * 1e3, before, color=color, alpha=0.6)
            top.plot(t * 1e3, values, "o" if col == 3 else "o-", ms=4, color=color)
        top.set(title=stage_name, xlim=(4e3 / rate, 6e3 / rate), ylim=(-0.9, 0.9),
                xlabel=label("时间 / ms", "Time (ms)"))

        # 取 32 个符号周期，单边幅度谱的直流和奈奎斯特频点不翻倍。
        n = SIMULATION_SPS if col == 0 else sps
        segment = values[4 * n:36 * n]
        freq = np.fft.rfftfreq(segment.size, 1 / sample_rate)
        amplitude = abs(np.fft.rfft(segment)) / segment.size
        amplitude[1:-1] *= 2
        peak = amplitude[np.argmin(abs(freq - tone))]
        amplitudes.append((stage_name, sample_rate, tone, peak))
        print(stage_name, "目标频率 (Hz)、幅度 (V)", tone, peak)
        bottom.vlines(freq / 1e3, 0, amplitude, color=color, linewidth=3)
        bottom.set(xlim=(0, (fs if col == 0 else fs / 2) / 1e3),
                   ylim=(0, 1.15), xlabel=label("频率 / kHz", "Frequency (kHz)"))
        if col < 2:
            taps = pre_taps if col == 0 else post_taps
            f, response = signal.freqz(taps, fs=sample_rate)
            bottom.plot(f / 1e3, abs(response), "k--", lw=1.3, label=label("低通增益", "LPF gain"))
            bottom.legend(loc="upper right", fontsize=8)
        bottom.annotate(f"{peak:.3f} V", (tone / 1e3, peak), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=9, color=color)
        for ax in (top, bottom):
            ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel(label("电压 / V", "Voltage (V)"))
    axes[1, 0].set_ylabel(label("幅度 (V) / 增益 (V/V)", "Amplitude (V) / Gain (V/V)"))

    figure(root, fig, "02_aliasing")
    table(root, "aliasing", "stage,sample_rate_hz,target_hz,amplitude_v", amplitudes)
    return [row[3] for row in amplitudes]


# 4. 完整的传输链路
def end_to_end(root, link):
    rate, sps = SYMBOL_RATE, SPS
    fs, fa = link.sample_rate, link.sample_rate*link.grid
    print("\n4. 完整的传输链路")
    bits = generate_bits(2 * SYMBOL_COUNT, seed=25)
    symbols = modulate_gray(bits, 4, "pam")
    # 起点取 0。保存各级记录用于读图，收发走后续课程共用的电基带路径。
    trace = {}
    matched, first_index, clip = matched_waveform(
        symbols, link=link, sps=sps, span=SPAN, rolloff=ROLLOFF, origin=0, stages=trace)
    shaped, tx, rx = trace["shaped"], trace["dac"], trace["adc"]

    # 对称脉冲的群时延和离散零阶保持的中心按各自网格换成秒。
    t_shaped = SPAN / (2*rate)
    t_held = t_shaped + link.hold_delay_seconds
    t_dac = t_held + tx["filter_delay_seconds"]
    t_adc = t_dac + rx["filter_delay_seconds"]
    t_matched = t_adc + t_shaped
    shown = min(8, symbols.size)
    print("发送符号", symbols[:shown])
    print("首符号脉冲中心的累计时延 (ms)")
    delays = (("成形滤波", t_shaped), ("零阶保持", t_held), ("重构低通", t_dac),
              ("抗混叠低通与采样", t_adc), ("匹配滤波", t_matched))
    for name, t in delays:
        print(f"{name} {t * 1e3:.7f}")
    print("首符号中心相对于记录起点的采样间隔数", first_index)

    end = t_matched + shown / rate
    fig, axes = panels(5, 1, width=11, height=9, sharex=True)
    n = min(symbols.size, int(end * rate) + 1)
    axes[0].stem(np.arange(n) / rate * 1e3, symbols[:n], basefmt="k-")
    axes[0].set(ylabel=label("发送符号", "4-PAM symbol\namplitude"), yticks=[-3, -1, 1, 3], ylim=(-3.6, 3.6))
    n = int(end * fs) + 1
    axes[1].plot(np.arange(shaped[:n].size) / fs * 1e3, shaped[:n], ".-")
    axes[1].set_ylabel(label("成形输出", "Tx RRC output\namplitude"))
    m = int(end * fa) + 1
    axes[2].plot(tx["times"][:m] * 1e3, tx["samples"][:m], color="C1")
    axes[2].set_ylabel(label("DAC 输出 / V", "DAC output\nvoltage (V)"))
    axes[3].plot(rx["times"][:n] * 1e3, rx["samples"][:n], ".-", color="C2")
    axes[3].set_ylabel(label("ADC 输出", "ADC output\namplitude"))
    axes[4].plot(np.arange(matched[:n].size) / fs * 1e3, matched[:n], ".-", color="C2")
    axes[4].set(ylabel=label("匹配输出", "Rx RRC output\namplitude"), yticks=[-3, -1, 1, 3])
    for axis, t in zip(axes, (0, t_shaped, t_dac, t_adc, t_matched)):
        axis.axvline(t * 1e3, color="C3", ls="--", lw=1.2)
        axis.annotate(f"{t * 1e3:g} ms",
                      xy=(t * 1e3, 0.95), xycoords=axis.get_xaxis_transform(),
                      xytext=(-5 if t else 5, 0), textcoords="offset points",
                      ha="right" if t else "left", va="top", color="C3")
        axis.set(xlim=(-1e3 / fs, end * 1e3))
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel(label("从发送起点算起的时间 / ms", "Time from transmission start (ms)"))
    # 浅色区域标出同一组符号经过整条链路前后的时间范围。
    for axis, first in ((axes[0], 0), (axes[4], t_matched)):
        axis.axvspan(first * 1e3, (first + (shown - 1) / rate) * 1e3, color="C0", alpha=0.10)



    figure(root, fig, "03_delays")
    table(root, "delays", "stage,seconds,digital_intervals",
          ((name, t, t*fs) for name, t in delays))
    return dict(clip=clip, first_sample=first_index, delay_ms=t_matched*1e3,
                center_error=abs(t_matched*fs-first_index),
                lengths=[len(shaped), len(tx["samples"]), len(rx["samples"]), len(matched)])


@plt.rc_context(STYLE)
def main(root=RESULT):
    link = device_link(SYMBOL_RATE, SPS, SIMULATION_SPS, VOLTS_PER_UNIT)
    start(root, dict(symbol_count=SYMBOL_COUNT, seed=25, rolloff=ROLLOFF, span=SPAN,
                     ramp=[-1.25, 1.25, 1001], ramp_bits=3, voltage_range=(-1, 1),
                     demo_hz=.5*SYMBOL_RATE, sine_peak=.75, tone_peak=.4, demo_periods=6,
                     alias_tones_hz=[SYMBOL_RATE*SPS/8, SYMBOL_RATE*SPS*7/8],
                     alias_cutoff_hz=SYMBOL_RATE*SPS/4, kaiser_beta=8.6,
                     spectrum_interval_symbols=[4, 36], symbol_rate=SYMBOL_RATE, sps=SPS,
                     simulation_sps=SIMULATION_SPS, bits=12, volts_per_unit=VOLTS_PER_UNIT,
                     bandwidth_hz=1.5*SYMBOL_RATE, filter_taps=2*SIMULATION_SPS+1,
                     link=link, origin=0., modulation="4-PAM", normalize=False))
    fs = link.sample_rate
    fa = fs*link.grid
    clipped, peak_ms = conversion(root, fs, fa)
    levels = aliasing(root, fs, fa)
    return report(root, clipped=clipped, sine_peak_ms=peak_ms, tone_volts=levels,
                  **end_to_end(root, link))


if __name__ == "__main__":
    main()
    plt.show()
