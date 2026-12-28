from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats

from _lesson import BLUE, RED, STYLE, figure, label, panels, report, start, table
from curlyoungoptic.channel import (
    power_normalize,
    average_power,
    db_to_linear,
    linear_to_db,
    add_awgn,
)
from curlyoungoptic.source import generate_symbols


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数：修改此处调整本课配置，运行过程在函数内执行。
SAMPLE_COUNT = 65536
NOISE_POWER = 0.2
NOISE_SEED = 10
DATA_SEED = 25
ANALYSIS_SAMPLE_RATE = 1.0
BLOCK_SIZE = 1024
SYMBOL_COUNT = 32768
SCATTER_COUNT = 2048
SNR_DB = (6., 18.)
FIXED_POWER = .1
MAX_LAG = 20


# 1. 幅度、能量与均方功率
def power_ratios():
    print("\n1. 幅度、能量与均方功率")
    demo = np.array([1.0, 3.0])
    normalized = power_normalize(demo)
    print("样本:", demo)
    print(f"均值、方差、平均功率: {demo.mean():.6f} {demo.var():.6f} {average_power(demo):.6f}")
    print(f"幅度翻倍后的平均功率: {average_power(2 * demo):.6f}")
    print("此处功率是数学上的均方尺度，不涉及电阻或阻抗概念，尚未指定单位。")
    print("单位功率归一化后的样本:", normalized)

    # 2. 对数与线性功率比
    print("\n2. 对数与线性功率比")
    ratios_db = np.array([0.0, 10.0, 20.0])
    ratios_linear = db_to_linear(ratios_db)
    print("对数功率比:", ratios_db, "-> 线性功率比:", ratios_linear)
    print("幅度翻倍后的功率变化:", linear_to_db(4.0), "dB")
    return demo, normalized, ratios_linear


# 3. 高斯实噪声与复噪声
def gaussian_noise(root):
    print("\n3. 高斯实噪声与复噪声")
    # 标准高斯样本方差为 1；乘标准差后才得到目标噪声功率。
    rng = np.random.RandomState(NOISE_SEED)
    real_sigma = np.sqrt(NOISE_POWER)
    real_noise = real_sigma * rng.standard_normal(SAMPLE_COUNT)
    rng = np.random.RandomState(NOISE_SEED)
    complex_sigma = np.sqrt(NOISE_POWER) / np.sqrt(2.0)
    complex_noise = complex_sigma * (rng.standard_normal(SAMPLE_COUNT) + 1j * rng.standard_normal(SAMPLE_COUNT))
    noises = {"Real Noise": real_noise, "Complex Noise": complex_noise}
    noise_figure, noise_axes = panels(2, 2, width=11, height=7)
    corr, powers = [], []
    density_x = np.linspace(-4 * real_sigma, 4 * real_sigma, 301)
    noise_axes[0, 0].hist(real_noise, bins=65, density=True, histtype="step",
                          color=BLUE, label=label("实噪声", "Real noise"))
    noise_axes[0, 0].plot(density_x, stats.norm.pdf(density_x, scale=real_sigma),
                          color=RED, label=label("理论密度", "Gaussian PDF"))
    for component, values in ((label("I 路", "I"), complex_noise.real), (label("Q 路", "Q"), complex_noise.imag)):
        noise_axes[0, 1].hist(values, bins=65, density=True, histtype="step", label=component)
    noise_axes[0, 1].plot(density_x, stats.norm.pdf(density_x, scale=complex_sigma),
                          label=label("单路理论密度", "Per-axis PDF"))
    cross = np.mean(complex_noise.real * complex_noise.imag)
    print("I/Q 方差、交叉均值:", complex_noise.real.var(), complex_noise.imag.var(), cross)
    lags = np.arange(MAX_LAG+1)
    corr_ax, psd_ax = noise_axes[1]
    corr_ax.set_xticks(lags[::2])
    for name, noise in noises.items():
        measured = average_power(noise)
        print(f"{name}：均值={noise.mean()}，目标功率={NOISE_POWER:g}，实测功率={measured:.6f}")
        raw_correlation = signal.correlate(noise, noise, mode="full")
        correlation = raw_correlation[SAMPLE_COUNT - 1 + lags].real / (SAMPLE_COUNT - lags) / measured
        trace = label("实噪声", "Real noise") if np.isrealobj(noise) else label("复噪声", "Complex noise")
        color = BLUE if np.isrealobj(noise) else RED
        corr.extend((name, k, v) for k, v in zip(lags, correlation))
        corr_ax.plot(lags, correlation, "o" if np.isrealobj(noise) else "x", label=trace,
                     color=color, ms=6, fillstyle="none")
        # 不重叠矩形分段，不去均值；PSD 在全频域上的积分等于样本均方功率。
        frequency, density = signal.welch(
            noise, fs=ANALYSIS_SAMPLE_RATE, window="boxcar", nperseg=BLOCK_SIZE,
            noverlap=0, detrend=False, return_onesided=False)
        psd_ax.plot(np.fft.fftshift(frequency), 10 * np.log10(np.fft.fftshift(density)),
                    lw=.75, color=color, label=trace)
        integrated = density.sum() * ANALYSIS_SAMPLE_RATE / BLOCK_SIZE
        powers.append((name, noise.real.var(), noise.imag.var(), measured, integrated))
        print("双边谱积分与样本功率", integrated, measured)
    psd_ax.axhline(10*np.log10(NOISE_POWER/ANALYSIS_SAMPLE_RATE), color="black", ls="--",
                   label=label("理论谱密度", "Expected PSD"))
    noise_axes[0, 0].set_title(label("实噪声", "Real noise"))
    noise_axes[0, 1].set_title(label("复噪声的两个分量", "Components of complex noise"))
    for axis in noise_axes[0]:
        axis.set(xlabel=label("幅度", "Amplitude"), ylabel=label("概率密度", "Density"))
    corr_ax.set(title=label("归一化自相关的实部", "Autocorrelation, real part"),
                xlabel=label("整数延迟 / 样本", "Lag / samples"), ylabel=label("相关系数", "Correlation"))
    psd_ax.set(title=label("双边平均功率谱", "Two-sided spectrum"),
               xlabel=label("归一化频率 / 周期每样本", "Frequency / cycles per sample"),
               ylabel=label("功率谱密度 / dB", "PSD / dB"))
    for axis in noise_axes.flat:
        axis.legend()
    figure(root, noise_figure, "01_noise")
    table(root, "noise", "kind,variance_i,variance_q,power,psd_integral", powers)
    table(root, "correlation", "kind,lag,normalized_real", corr)
    return cross


# 4. 符号级加性高斯白噪声
def noisy_symbols(root):
    print("\n4. 符号级加性高斯白噪声")
    levels = np.array([-3.0, -1.0, 1.0, 3.0])
    constellation = (levels[:, None] + 1j * levels[None, :]).reshape(-1)
    source = generate_symbols(SYMBOL_COUNT, DATA_SEED, constellation)
    symbols = source["symbols"]
    points = source["constellation"]
    print("点集理论平均能量:", np.mean(np.abs(points) ** 2))
    signal_power = average_power(symbols)
    snrs = []
    constellation_figure, constellation_axes = panels(height=4.5)
    constellation_limit = 0.0
    for axis, snr_db in zip(constellation_axes, SNR_DB):
        received = add_awgn(symbols, snr_db, seed=NOISE_SEED)
        noise = received - symbols
        measured_snr = linear_to_db(signal_power / average_power(noise))
        snrs.append((snr_db, signal_power, average_power(noise), measured_snr))
        print(f"目标 SNR={snr_db:g} dB，目标噪声功率={signal_power / db_to_linear(snr_db):.6f}，实测 SNR={measured_snr:.6f} dB")
        shown = received[:SCATTER_COUNT]
        axis.scatter(shown.real, shown.imag, s=3, alpha=0.35, label=label("接收样本", "Received"), color=BLUE)
        axis.scatter(points.real, points.imag, marker="x", c="black", label=label("理想点", "Reference"))
        constellation_limit = max(constellation_limit, abs(shown.real).max(), abs(shown.imag).max())
        axis.set(title=label("16 个信号点 · 目标 ", "16 points at ")+f"{snr_db:g} dB", xlabel="I", ylabel="Q")
        axis.set_aspect("equal", adjustable="box")
        axis.legend(ncols=2, loc="upper left")
    for axis in constellation_axes:
        axis.set_xlim(-1.05 * constellation_limit, 1.05 * constellation_limit)
        axis.set_ylim(-1.05 * constellation_limit, 1.05 * constellation_limit)
    figure(root, constellation_figure, "02_constellations")
    table(root, "snr", "target_db,signal_power,noise_power,measured_db", snrs)
    return symbols


# 5. 固定信噪比与固定噪声底
def fixed_noise_floor(symbols):
    signal_power = average_power(symbols)
    print("\n5. 固定信噪比与固定噪声底")
    rng = np.random.RandomState(NOISE_SEED)
    fixed_sigma = np.sqrt(FIXED_POWER) / np.sqrt(2.0)
    fixed_noise_real = fixed_sigma * rng.standard_normal(symbols.size)
    fixed_noise_imag = fixed_sigma * rng.standard_normal(symbols.size)
    fixed_noise = fixed_noise_real + 1j * fixed_noise_imag
    fixed_received = symbols + fixed_noise
    scaled_fixed_received = 2 * symbols + fixed_noise
    original_snr = linear_to_db(signal_power / average_power(fixed_received - symbols))
    scaled_snr = linear_to_db(average_power(2 * symbols) / average_power(scaled_fixed_received - 2 * symbols))
    print("固定噪声，幅度翻倍前后的信噪比:", original_snr, "dB", scaled_snr, "dB")
    return original_snr, scaled_snr


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(samples=SAMPLE_COUNT, noise_power=NOISE_POWER, noise_seed=NOISE_SEED,
                     data_seed=DATA_SEED, fs=ANALYSIS_SAMPLE_RATE, segment=BLOCK_SIZE, max_lag=MAX_LAG,
                     symbols=SYMBOL_COUNT, scatter=SCATTER_COUNT, snr_db=SNR_DB, fixed_power=FIXED_POWER,
                     sample_demo=[1, 3], ratios_db=[0, 10, 20], axis_levels=[-3, -1, 1, 3]))
    np.set_printoptions(precision=6, suppress=True)
    demo, normalized, ratios_linear = power_ratios()
    cross = gaussian_noise(root)
    symbols = noisy_symbols(root)
    original_snr, scaled_snr = fixed_noise_floor(symbols)
    return report(root, sample_power=average_power(demo), scaled_power=average_power(2*demo),
                  normalized_power=average_power(normalized), ratio=ratios_linear, iq_cross=cross,
                  fixed_floor_db=[original_snr, scaled_snr], change_db=scaled_snr-original_snr)


if __name__ == "__main__":
    main()
    plt.show()
