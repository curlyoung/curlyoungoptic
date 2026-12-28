from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from _lesson import BLUE, RED, STYLE, figure, label, panels, report, start, table
from curlyoungoptic.channel import add_awgn, average_power, linear_to_db
from curlyoungoptic.filter import filter_coefficients, shape_rrc
from curlyoungoptic.modulation import modulate_gray
from curlyoungoptic.source import generate_bits


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数：修改此处调整本课配置，运行过程在函数内执行。
BIT_VALUES = [1, 0, 0, 1, 1, 1, 0, 0]
SYMBOL_COUNT = 4096
DATA_SEED = 25
SYMBOL_RATE = 1000
SPS = 8
SPAN = 16
ROLLOFF = 0.25
SNR_DB = 18
NOISE_SEED = 10


# 1. 从符号到波形
def short_pulses(root):
    print("\n1. 从符号到波形")
    symbols = modulate_gray(BIT_VALUES, 4, "pam", normalize=True)
    sample_rate = SYMBOL_RATE * SPS
    print(f"符号率 {SYMBOL_RATE} Bd，采样率 {sample_rate} Hz")
    print("发送符号:", symbols)
    grid = np.zeros(symbols.size * SPS)
    grid[::SPS] = symbols
    print("插零后每行一个符号周期:\n", grid.reshape(-1, SPS))

    rc = filter_coefficients("rc", SPS, SPAN, ROLLOFF, normalize="energy")
    rrc = filter_coefficients("rrc", SPS, SPAN, ROLLOFF, normalize="energy")
    delay = (rrc.size - 1) // 2
    print(f"系数 {rrc.size} 点，单次滤波延迟 {delay} 点，合 {delay / sample_rate * 1000:g} ms")
    fig, axes = panels(3, 1, width=9, height=5.6, sharex=True)
    axes[0].stem(np.arange(grid.size) / SPS, grid, basefmt=" ", markerfmt=".")
    axes[0].set_ylabel(label("插零", "Zero insertion"))
    centers = np.arange(symbols.size) * SPS + delay
    rc_wave = signal.convolve(grid, rc, mode="full")
    rrc_wave = signal.convolve(grid, rrc, mode="full")
    for axis, name, taps, wave in ((axes[1], "RC", rc, rc_wave), (axes[2], "RRC", rrc, rrc_wave)):
        axis.plot((np.arange(wave.size) - delay) / SPS, wave, color=BLUE)
        axis.plot(np.arange(symbols.size), wave[centers], "o", color=RED)
        axis.set_ylabel(name)
        print(f"{name} 输出 {wave.size} 点，中心取样除以脉冲峰值:", wave[centers] / taps[delay])
    axes[-1].set(xlim=(-1, symbols.size), xlabel=label("相对时间 / 符号周期", "Relative time / T"))
    figure(root, fig, "01_shaping")
    implementation_error = np.max(abs(shape_rrc(symbols, SPS, SPAN, ROLLOFF) - rrc_wave))

    # 2. 脉冲重叠与带宽
    print("\n2. 脉冲重叠与带宽")
    fig, axes = panels()
    edges = []
    for alpha in sorted({0, ROLLOFF, 1}):
        pulse = filter_coefficients("rc", SPS, SPAN, alpha, normalize="sum")
        legend = f"α = {alpha:g}"
        edges.append((alpha, (1+alpha)*SYMBOL_RATE/2, (1+alpha)*SYMBOL_RATE))
        axes[0].plot((np.arange(pulse.size) - delay) / SPS, pulse / pulse[delay], ".-", label=legend)
        freq, response = signal.freqz(pulse, fs=sample_rate, worN=4096)
        axes[1].plot(freq, abs(response), label=legend)
        print(f"滚降系数 {alpha:g}，理想单边截止频率 {(1 + alpha) * SYMBOL_RATE / 2:g} Hz")
    axes[0].set(xlim=(-3, 3), xlabel=label("相对时间 / 符号周期", "Relative time / T"),
                ylabel=label("幅度 / 峰值", "Pulse / peak"), title=label("RC 脉冲", "RC pulse"))
    axes[1].set(xlim=(0, 1.2 * SYMBOL_RATE), xlabel=label("频率 / Hz", "Frequency / Hz"),
                ylabel=label("幅度 / 直流增益", "Magnitude / DC"), title=label("截短后的频率响应", "Finite filter"))
    for axis in axes:
        axis.legend()
    figure(root, fig, "02_rolloff")
    table(root, "bandwidth", "rolloff,edge_hz,width_hz", edges)

    # 3. 匹配滤波与码间干扰
    print("\n3. 匹配滤波与码间干扰")
    total_delay = 2 * delay
    # 发送脉冲已归一化，反转取共轭保留单位能量，收发主抽头为 1。
    matched = rrc[::-1].conj()
    pulse_energy = np.vdot(rrc, rrc).real
    print(f"RRC 脉冲能量 E_h = {pulse_energy:.5f}")
    recovered = signal.convolve(rrc_wave, matched, mode="full")
    print("RRC 配对后的取样值:", recovered[centers + delay])
    table(root, "centers", "k,sent,tx_index,rc_scaled,rrc_scaled,rx_index,matched",
          zip(np.arange(len(symbols)), symbols, centers, rc_wave[centers] / rc[delay],
              rrc_wave[centers] / rrc[delay], centers+delay, recovered[centers+delay]))
    fig, (axis, side) = panels(width=11)
    sidelobes, relative_isi = [], {}
    for name, taps, color in (("RC", rc, BLUE), ("RRC", rrc, RED)):
        combined = signal.convolve(taps, taps[::-1].conj(), mode="full")
        peak = combined[total_delay]
        relative = combined / peak
        # 组合响应对称，只需检查主峰右侧的符号间隔抽头。
        isi = np.max(abs(relative[total_delay + SPS::SPS]))
        print(f"{name} 配对，主抽头 {peak:.5f}，最大相对旁抽头 {isi:.6f}")
        time = (np.arange(combined.size) - total_delay) / SPS
        relative_isi[name] = isi
        offsets = np.arange(1, SPAN+1)
        values = relative[total_delay + SPS::SPS]
        sidelobes.extend((name, k, v) for k, v in zip(offsets, values))
        side.semilogy(offsets, np.ma.masked_less(abs(values), 1e-6), "o-", color=color, label=name, ms=4)
        line, = axis.plot(time, relative, label=f"{name} + {name}", color=color)
        axis.plot(time[::SPS], relative[::SPS], "o", color=line.get_color())
    axis.set(xlim=(-4, 4), xlabel=label("相对时间 / 符号周期", "Relative time / T"),
             ylabel=label("响应 / 主抽头", "Response / main tap"), title=label("收发组合脉冲", "Pulse pair"))
    side.set(xlabel=label("偏移 / 符号周期", "Offset / T"), xticks=offsets[1::2], ylim=(1e-6, .2),
             ylabel=label("相对幅度的绝对值", "Absolute ratio"), title=label("逐个检查右侧旁抽头", "Right-side taps"))
    axis.legend()
    side.legend()
    figure(root, fig, "03_matched")
    table(root, "taps", "pair,offset_symbols,relative_tap", sidelobes)
    return implementation_error, relative_isi


# 4. 已知取样时刻的符号观测
def noisy_observations(root):
    print("\n4. 已知取样时刻的符号观测")
    bits = generate_bits(2 * SYMBOL_COUNT, seed=DATA_SEED)
    sent = modulate_gray(bits, 4, "pam", normalize=True)
    tx, rrc = shape_rrc(sent, SPS, SPAN, ROLLOFF, return_taps=True)
    sample_rate = SYMBOL_RATE*SPS
    total_delay = len(rrc)-1
    delay = total_delay//2
    matched = rrc[::-1].conj()
    pulse_energy = np.vdot(rrc, rrc).real
    bandwidth = (1 + ROLLOFF) * SYMBOL_RATE
    rx = add_awgn(tx, SNR_DB, seed=NOISE_SEED, complex_noise=False,
                  sample_rate=sample_rate, signal_bandwidth=bandwidth).real
    noise_power = average_power(rx - tx)
    print(f"样本信噪比预测 {SNR_DB - linear_to_db(sample_rate / bandwidth):.2f} dB，"
          f"实测 {linear_to_db(average_power(tx) / noise_power):.2f} dB")

    clean = signal.convolve(tx, matched, mode="full")
    noisy = signal.convolve(rx, matched, mode="full")
    indices = total_delay + np.arange(sent.size) * SPS
    baseline = clean[indices]
    observed = noisy[indices]
    residual_isi = baseline - sent
    sampled_noise = observed - baseline
    print(f"收发总延迟 {total_delay} 点，前四个取样位置 {indices[:4]}")
    print(f"无噪声残余码间干扰均方值 {average_power(residual_isi):.3e}")
    print(f"取样噪声功率预测 {noise_power * pulse_energy:.5f}，实测 {average_power(sampled_noise):.5f}")
    print(f"单脉冲峰值取样 SNR {linear_to_db(rrc[delay] ** 2 / noise_power):.2f} dB，"
          f"匹配滤波 SNR {linear_to_db(pulse_energy / noise_power):.2f} dB")

    fig, axis = panels(1, 1, width=10, height=4)
    count = min(20, sent.size)
    time = (np.arange(noisy.size) - total_delay) / SPS
    axis.plot(time, noisy, label=label("匹配输出", "Matched output"), alpha=0.7, color=BLUE)
    axis.plot(np.arange(count), sent[:count], "ko", fillstyle="none", markersize=9, label=label("发送符号", "Sent"))
    axis.plot(np.arange(count), baseline[:count], "k+", label=label("无噪声", "Noiseless"))
    axis.plot(np.arange(count), observed[:count], "r.", label=label("含噪", "Noisy"))
    axis.set(xlim=(-0.5, count - 0.5), xlabel=label("符号序号", "Symbol index"), ylabel=label("幅度", "Amplitude"))
    axis.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1))
    figure(root, fig, "04_samples")
    table(root, "observations", "sample_index,sent,clean,noisy,isi,sampled_noise",
          zip(indices, sent, baseline, observed, residual_isi, sampled_noise))
    return dict(delay=delay, first_index=indices[0], pulse_energy=pulse_energy,
                  expected_db=SNR_DB-linear_to_db(sample_rate/bandwidth),
                  measured_db=linear_to_db(average_power(tx)/noise_power),
                  peak_snr_db=linear_to_db(rrc[delay]**2/noise_power),
                  matched_snr_db=linear_to_db(pulse_energy/noise_power),
                  predicted_power=noise_power*pulse_energy,
                  isi_power=average_power(residual_isi), noise_power=average_power(sampled_noise))


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(bits=BIT_VALUES, symbol_count=SYMBOL_COUNT, data_seed=DATA_SEED,
                     symbol_rate=SYMBOL_RATE, sps=SPS, span=SPAN, rolloff=ROLLOFF,
                     snr_db=SNR_DB, noise_seed=NOISE_SEED, complex_noise=False,
                     sweep=sorted({0, ROLLOFF, 1}), frequency_points=4096, modulation="4-PAM"))
    np.set_printoptions(precision=5, suppress=True)
    residual, sidelobes = short_pulses(root)
    return report(root, shaping_max_error=residual, max_relative_tap=sidelobes,
                  **noisy_observations(root))


if __name__ == "__main__":
    main()
    plt.show()
