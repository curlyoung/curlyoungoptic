from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
from scipy.stats import binomtest

from _baseband import PAM_DEVICE, pam_observations, pam_settings
from _lesson import BLUE, GREEN, RED, STYLE, figure, label, panels, report, start, table
from curlyoungoptic.modulation import demodulate_gray, gray_mapping, modulate_gray
from curlyoungoptic.performance import error_rates, evm_rms, theoretical_error_rates
from curlyoungoptic.source import generate_bits
from curlyoungoptic.synchronization import align_sequences


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数
EBN0_VALUES = np.array([-2, 0, 2, 4, 6, 8, 10, 12], dtype=float)
SYMBOL_COUNT = 262144
BLOCK_SIZE = 32768
CONFIDENCE = 0.95
COMPARISON_COUNT = 4096
TRIAL_SIZES = np.array([100, 1000, 10000, 100000, 1000000])
CASES = [(2, "psk", "BPSK"), (4, "psk", "QPSK"),
         (4, "pam", "4-PAM"), (16, "qam", "16-QAM")]


def device_conditions(rate):
    return [("Baseline", {}, {}), ("ADC 4 bit", {}, {"bits": 4}),
             ("ADC ENOB 6", {}, {"enob": 6, "seed": 10}),
             ("Narrow filter", {}, {"bandwidth": 0.45 * rate}),
             ("ADC jitter", {}, {"jitter_rms": 0.005 / rate, "seed": 11}),
             ("DAC 4 bit", {"bits": 4}, {}), ("DAC ENOB 6", {"enob": 6, "seed": 11}, {}),
             ("DAC jitter", {"jitter_rms": 0.005 / rate, "seed": 11}, {}),
             ("Clipping", {"voltage_range": (-0.3, 0.3)}, {})]


def awgn_trial(order, mode, ebn0_db, *, symbol_count=SYMBOL_COUNT, block_size=BLOCK_SIZE, seed=25):
    """本课的固定预算实验：按原始计数/能量合并分块，不平均各块的 BER/EVM。"""
    width = order.bit_length()-1
    points = gray_mapping(order, mode, normalize=True)
    energy = np.mean(abs(points)**2)  # 等概率配置能量，不测量本次随机块重标定噪声。
    gamma = 10**(ebn0_db/10)
    variance = energy/(2*width*gamma)
    complex_noise = mode != "pam"
    # 2-PSK 沿实轴，虚部不影响 ML；保留圆对称复模型便于核对因子二。
    noise_power = variance*(2 if complex_noise else 1)
    bit_errors = symbol_errors = 0
    errors_by_position = np.zeros(width, dtype=np.int64)
    reference_energy = error_energy = 0.
    noise_sigma = np.sqrt(variance)
    for start in range(0, symbol_count, block_size):
        count = min(block_size, symbol_count-start)
        # 只在记录首块重置随机流，其余块连续抽样。块大小也是实验配置。
        bits = generate_bits(count*width, seed=seed if start == 0 else None)
        sent = modulate_gray(bits, order, mode, normalize=True)
        noise = noise_sigma * np.random.standard_normal(count)
        if complex_noise:
            noise = noise + 1j * (noise_sigma * np.random.standard_normal(count))
        received = sent+noise
        decoded = demodulate_gray(received, order, mode, normalize=True)
        stats = error_rates(bits, decoded, bits_per_symbol=width)
        bit_errors += stats["bit_errors"]
        symbol_errors += stats["symbol_errors"]
        errors_by_position += stats["bit_errors_by_position"]
        reference_energy += np.sum(abs(sent) ** 2)
        error_energy += np.sum(abs(received - sent) ** 2)
    return {"bit_count": symbol_count*width, "bit_errors": bit_errors,
            "ber": bit_errors/(symbol_count*width), "symbol_count": symbol_count,
            "symbol_errors": symbol_errors, "ser": symbol_errors/symbol_count,
            "bit_errors_by_position": errors_by_position,
            "evm": np.sqrt(error_energy/reference_energy), "noise_variance": variance,
            "noise_power": noise_power, "reference_energy": reference_energy,
            "error_energy": error_energy}


def compare_devices(root, device, size):
    """每组仅改变一个器件条件，固定发送序列、定时算法与评价区间。"""
    options = dict(device, evaluation_count=size)
    sps = device["sps"]
    shown = min(8, size)
    cases = device_conditions(device["symbol_rate"])
    # 左边跟踪评价段开头的符号，右边比较整个评价段。
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(1.6, 1))
    baseline = fig.add_subplot(grid[0, 0])
    narrow = fig.add_subplot(grid[1, 0], sharey=baseline)
    errors = fig.add_subplot(grid[2, 0])
    summary = fig.add_subplot(grid[:, 1])
    results, metrics, readings = [], [], []
    for condition, dac_options, adc_options in cases:
        data = pam_observations(**options, dac_options=dac_options, adc_options=adc_options)
        target, observed = data["transmitted"], data["received"]
        positions, wave = data["positions"], data["wave"]
        decoded = demodulate_gray(observed, 4, "pam")
        counts = error_rates(data["bits"], decoded, bits_per_symbol=2)
        evm = evm_rms(target, observed)
        error = observed - target
        rms = np.sqrt(np.mean(abs(error) ** 2))
        print(f"{condition:14s} 恢复后幅度误差 RMS {rms:.6f}，DAC/ADC 限幅比例 {data['clipping']}")
        print(f"EVM {evm:.6%}，比特错误 {counts['bit_errors']}，BER {counts['ber']:.6g}，"
              f"符号错误 {counts['symbol_errors']}，SER {counts['ser']:.6g}")
        color = {"Baseline": "C0", "Narrow filter": "C1"}.get(condition, "0.65")
        results.append((condition, rms, color))
        metrics.append((condition, size, rms, evm, counts["bit_errors"], counts["ber"],
                        counts["symbol_errors"], counts["ser"], *data["clipping"]))
        if condition not in ("Baseline", "Narrow filter"):
            continue

        axis = baseline if condition == "Baseline" else narrow
        p = positions[:shown]
        print("取样位置、发送值、读数、误差")
        for i in range(shown):
            readings.append((condition, i+1, p[i], target[i], observed[i], error[i]))
            print(f"{p[i]:12.4f} {target[i]:4.0f} {observed[i]:8.4f} {error[i]:+8.4f}")
        indices = np.arange(int(p[0] - sps), int(p[-1] + sps) + 1)
        axis.plot(indices - p[0], wave[indices], ".-", color=color, label=label("匹配输出", "Matched output"))
        axis.plot(p - p[0], target[:shown], "ko", mfc="none", ms=10, label=label("发送", "Sent"))
        axis.plot(p - p[0], observed[:shown], "o", color=color, ms=5, label=label("读数", "Read"))
        axis.set(ylabel=label("幅度", "Amplitude"), yticks=[-3, -1, 1, 3], xlim=(-sps/2, p[-1]-p[0]+sps/2),
                 xlabel=label("相对首个评价符号的采样间隔数", "Samples from first evaluated symbol"))
        axis.set_title(condition, loc="left", pad=10)
        axis.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1), frameon=False, fontsize=9)
        axis.grid(alpha=0.3)
        errors.plot(np.arange(1, shown + 1), error[:shown], "o-", color=color, label=condition)
    errors.axhline(0, color="0.4", lw=0.8)
    errors.set(xticks=np.arange(1, shown + 1),
               xlabel=label("评价段内序号", "Symbol number in evaluation window"),
               ylabel=label("读数减发送值", "Read minus sent"))
    errors.set_title(label("幅度误差", "Amplitude error"), loc="left", pad=10)
    errors.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1), frameon=False, fontsize=9)
    errors.grid(alpha=0.3)
    for axis in (baseline, narrow, errors):
        axis.tick_params(axis="x", labelsize=8)
    labels, values, colors = zip(*results)
    bars = summary.barh(labels, values, color=colors)
    summary.bar_label(bars, fmt="%.5f", padding=4)
    summary.invert_yaxis()
    summary.set(title=label(f"恢复时钟后的 {size} 个符号", f"{size} symbols after clock recovery"),
                xlabel=label("幅度误差均方根", "RMS amplitude error"),
                xlim=(0, 1.25 * max(values)))
    summary.grid(axis="x", alpha=0.3)
    figure(root, fig, "06_devices")
    table(root, "devices", "case,symbols,rms,evm,bit_errors,ber,symbol_errors,ser,dac_clip,adc_clip", metrics)
    table(root, "readings", "case,number,position,sent,received,error", readings)
    return len(metrics)


def alignment(root):
    np.set_printoptions(precision=6, suppress=True)

    # 1. 通信系统的性能指标
    print("1. 通信系统的性能指标")
    print("数据正确性: BER/SER；观测失真: EVM；噪声条件: SNR、Es/N0 与 Eb/N0。")
    print("可信度: 错误数、有效样本数、置信区间；资源: 速率、带宽、开销。")
    print("后续 IM-DD 增加接收功率/灵敏度，相干增加 OSNR，OFDM/WDM 增加逐载波/信道观察。")

    # 2. 收发序列对齐与有效统计区间
    print("\n2. 收发序列对齐与有效统计区间")
    bits = generate_bits(128, seed=25)
    sent = modulate_gray(bits, 4, "pam")
    recorded = np.r_[-3., sent]
    wrong = error_rates(bits, demodulate_gray(recorded[:sent.size], 4, "pam"), bits_per_symbol=2)
    overlap = align_sequences(sent, recorded, 1)  # 已知 +1，只用于隔离观察统计区间。
    correct = error_rates(bits, demodulate_gray(overlap["received"], 4, "pam"), bits_per_symbol=2)
    print("未对齐/正确区间的错误数:", wrong["bit_errors"], correct["bit_errors"])
    print("前四组发送比特、错位读数、配对读数：")
    for values in (sent, recorded, overlap["received"]):
        print(demodulate_gray(values[:4], 4, "pam").reshape(-1, 2))
    windows = [(1, overlap["transmitted_start"], overlap["received_start"], overlap["count"])]
    for delay, rx in [(17, np.r_[np.full(17, -3.), sent]), (-13, sent[13:])]:
        pair = align_sequences(sent, rx, delay)
        windows.append((delay, pair["transmitted_start"], pair["received_start"], pair["count"]))
        print("已知延迟、发送起点、接收起点、配对数:", delay,
              pair["transmitted_start"], pair["received_start"], pair["count"])
    table(root, "alignment", "delay,tx_first,rx_first,count", windows)
    device = PAM_DEVICE
    first = device["settling_count"]
    print("跳过时钟恢复暂态，评价区间:", first, first + device["evaluation_count"])

    # 3. 错误数、BER 与 SER
    print("\n3. 错误数、BER 与 SER")
    for observed in ([0, 1, 0, 0], [1, 1, 0, 0]):
        stats = error_rates([0, 0, 0, 0], observed, bits_per_symbol=2)
        print("接收比特:", observed, "错误位/错误符号:", stats["bit_errors"], stats["symbol_errors"],
              "BER/SER:", stats["ber"], stats["ser"], "按位位置计数:", stats["bit_errors_by_position"])
    print("基础定义为错误数/有效总数，不能普遍使用 BER=SER/log2(M)。")

    # 4. SNR、Es/N0 与 Eb/N0
    print("\n4. SNR、Es/N0 与 Eb/N0")
    print("等概率无编码: Es=k*Eb；每实维方差=N0/2=Es/(2*k*EbN0)。")
    print("实模型总噪声功率=N0/2，圆对称复模型=N0；实符号 SNR 比 Es/N0 高 3.0103 dB。")
    print("波形级还须遵守第 102、104 课 Fs/B；add_awgn 的 snr_db 不能直接当成 Eb/N0。")
    print("每点符号数/分块大小/置信水平:", SYMBOL_COUNT, BLOCK_SIZE, CONFIDENCE)

    return wrong["bit_errors"], correct["bit_errors"]


# 5. 理论误码率与蒙特卡洛仿真
def error_curves(root):
    print("\n5. 理论误码率与蒙特卡洛仿真")
    rate_figure, rate_axes = panels(width=12, height=5)
    results, measurements, bit_positions = {}, [], []
    for case_index, (order, mode, name) in enumerate(CASES):
        style = "--" if case_index % 2 else "-"
        width = order.bit_length()-1
        theory = theoretical_error_rates(EBN0_VALUES, order, mode)
        rows = []
        for point_index, db in enumerate(EBN0_VALUES):
            seed = 1000+100*case_index+point_index
            row = awgn_trial(order, mode, db, symbol_count=SYMBOL_COUNT, block_size=BLOCK_SIZE, seed=seed)
            # 独立符号可作二项试验；同一符号内多比特可能相关，不能直接以所有比特作独立试验。
            ser_ci = binomtest(row["symbol_errors"], row["symbol_count"]).proportion_ci(
                confidence_level=CONFIDENCE, method="exact")
            position_cis = np.array([binomtest(int(errors), row["symbol_count"]).proportion_ci(
                confidence_level=1-(1-CONFIDENCE)/width, method="exact")
                for errors in row["bit_errors_by_position"]])
            # Bonferroni 同时覆盖各位置，不要求各位置彼此独立；均值给出保守 BER 区间。
            row["ber_ci"] = np.mean(position_cis, axis=0)
            row["ser_ci"] = np.array(ser_ci)
            rows.append(row)
            measurements.append((name, db, seed, row["bit_errors"], row["bit_count"], row["ber"],
                                 *row["ber_ci"], theory["ber"][point_index], row["symbol_errors"],
                                 row["symbol_count"], row["ser"], *row["ser_ci"], theory["ser"][point_index],
                                 row["evm"], row["error_energy"], row["reference_energy"],
                                 row["noise_variance"], row["noise_power"]))
            bit_positions.extend((name, db, i, n, *bounds) for i, (n, bounds) in
                                 enumerate(zip(row["bit_errors_by_position"], position_cis)))
            print(f"{name:6s} Eb/N0={db:4.1f} dB  "
                  f"bits={row['bit_errors']}/{row['bit_count']} BER={row['ber']:.6g}  "
                  f"symbols={row['symbol_errors']}/{row['symbol_count']} SER={row['ser']:.6g}  "
                  f"EVM={100*row['evm']:.3f}%")
        results[name] = rows
        for axis, metric in zip(rate_axes, ("ber", "ser")):
            line, = axis.semilogy(EBN0_VALUES, theory[metric], style, label=name)
            values = np.array([row[metric] for row in rows])
            positive = values > 0
            intervals = np.array([row[metric+"_ci"] for row in rows])
            axis.errorbar(EBN0_VALUES[positive], values[positive],
                          yerr=np.array([values[positive]-intervals[positive, 0],
                                         intervals[positive, 1]-values[positive]]),
                          fmt="o", color=line.get_color(), capsize=2, markersize=4 if case_index % 2 else 7,
                          mfc=line.get_color() if case_index % 2 else "none")
            if np.any(~positive):
                axis.scatter(EBN0_VALUES[~positive], intervals[~positive, 1], marker="v",
                             s=26 if case_index % 2 else 65,
                             color=line.get_color(), label=name+label(" 零错上限", " zero upper"))
            axis.set(title=metric.upper()+label(" 理论值与实测值", " theory and measurements"),
                     xlabel="Eb/N0 / dB", ylabel=metric.upper(), ylim=(1e-9, 1.))
    for ax in rate_axes:
        ax.legend(ncols=2, fontsize=8, loc="lower left")
    figure(root, rate_figure, "01_rates")
    table(root, "curves", "format,ebn0_db,seed,bit_errors,bits,ber,ber_lo,ber_hi,ber_theory,"
          "symbol_errors,symbols,ser,ser_lo,ser_hi,ser_theory,evm,error_energy,reference_energy,"
          "variance_per_axis,noise_power", measurements)
    table(root, "positions", "format,ebn0_db,position,errors,lower,upper", bit_positions)
    return results


# 6. 均方根误差矢量幅度
def error_vectors(root):
    print("\n6. 均方根误差矢量幅度")
    reference = np.tile(np.array([-1., 1.]), 512)
    truth_bits = demodulate_gray(reference, 2, "psk")
    evm_percent, compared = [], []
    for name, observation in (("Ideal", reference), ("Gain 0.8", .8*reference),
                               ("Sign reversal", -reference)):
        decoded = demodulate_gray(observation, 2, "psk")
        stats = error_rates(truth_bits, decoded)
        decided = modulate_gray(decoded, 2, "psk")
        evm_percent.append(100 * evm_rms(reference, observation))
        compared.append((name, stats["ber"], evm_percent[-1], 100*evm_rms(decided, observation)))
        print(name, "BER:", stats["ber"], "reference EVM(%):", evm_percent[-1],
              "decision reference EVM(%):", 100*evm_rms(decided, observation))
    points = gray_mapping(16, "qam", normalize=True)
    shown = points[:8]
    np.random.seed(41)
    shown_sigma = np.sqrt(.04)
    shown_noise = shown_sigma * np.random.standard_normal(shown.size)
    shown_noise = shown_noise + 1j * (shown_sigma * np.random.standard_normal(shown.size))
    observations = shown+shown_noise
    vector_figure, vector_axes = panels(width=10, height=4)
    vector_axes[0].scatter(shown.real, shown.imag, marker="x", color="black", label=label("发送参考", "Tx references"))
    vector_axes[0].scatter(observations.real, observations.imag, label=label("判决前观测", "Observations"))
    for tx, rx in zip(shown, observations):
        vector_axes[0].annotate("", (rx.real, rx.imag), (tx.real, tx.imag),
                                arrowprops={"arrowstyle": "->", "color": "tab:red"})
    vector_axes[0].set(title=label("判决前的误差向量", "Error vectors before hard decisions"),
                       xlabel="I", ylabel="Q", aspect="equal")
    bars = vector_axes[1].bar([label("无失真", "Ideal"), label("增益 0.8", "Gain 0.8"),
                               label("符号反转", "Sign reversal")], evm_percent,
                              color=[BLUE, GREEN, RED])
    vector_axes[1].bar_label(bars, labels=[f"{p:g}%" for p in evm_percent], padding=3)
    vector_axes[1].set_ylim(0, 230)
    vector_axes[1].set(title=label("以发送符号为参考的 EVM", "Zero BER does not imply zero EVM"),
                       ylabel=label("均方根 EVM / %", "Reference RMS EVM / %"))
    vector_axes[0].legend(loc="lower center", bbox_to_anchor=(.5, -.36), ncols=2)
    figure(root, vector_figure, "02_vectors")
    table(root, "references", "case,ber,evm_tx_percent,evm_decided_percent", compared)


# 7. 样本数、置信区间与零错误
def probability_bounds(root):
    print("\n7. 样本数、置信区间与零错误")
    sizes = TRIAL_SIZES
    rng = np.random.default_rng(42)
    errors = rng.binomial(sizes, .01)
    intervals = np.array([binomtest(int(e), int(n)).proportion_ci(confidence_level=CONFIDENCE, method="exact")
                          for e, n in zip(errors, sizes)])
    zero_two = np.array([binomtest(0, int(n)).proportion_ci(confidence_level=CONFIDENCE, method="exact").high for n in sizes])
    zero_one = np.array([binomtest(0, int(n), alternative="less").proportion_ci(confidence_level=CONFIDENCE, method="exact").high
                         for n in sizes])
    print(f"一百万独立比特零错误，{CONFIDENCE:.0%} 单侧/双侧上限:", zero_one[-1], zero_two[-1])
    print("高阶 BER 使用按位置 Bonferroni 保守区间；它不是把总比特当作独立试验。")
    print("当前符号级 AWGN 区间为逐工作点区间，不承诺整条曲线同时覆盖。")
    ci_figure, ci_axes = panels(width=11, height=4.5)
    estimates = errors/sizes
    ci_axes[0].errorbar(sizes, estimates, yerr=np.array([estimates-intervals[:, 0],
                       intervals[:, 1]-estimates]), fmt="o", capsize=4,
                       label=f"{CONFIDENCE:.0%} "+label("精确区间", "exact CI"))
    ci_axes[0].axhline(.01, linestyle="--", color="black", label=label("真实概率 0.01", "True probability = 0.01"))
    ci_axes[0].set(xscale="log", title=label("样本数与区间宽度", "Independent Bernoulli trials: sample size matters"),
                   xlabel=label("独立试验次数", "Number of independent trials"),
                   ylabel=label("估计错误率", "Estimated error probability"))
    ci_axes[1].loglog(sizes, zero_one, "o-", label=f"{CONFIDENCE:.0%} "+label("单侧上限", "one-sided upper"))
    ci_axes[1].loglog(sizes, zero_two, "s-", label=f"{CONFIDENCE:.0%} "+label("双侧区间上限", "two-sided upper"))
    ci_axes[1].loglog(sizes, -np.log1p(-CONFIDENCE)/sizes, "--", label=label("单侧近似值", "One-sided approximation"))
    ci_axes[1].set(title=label("零错误的两种上限", "Zero observed errors is a finite-sample result"),
                   xlabel=label("独立试验次数", "Number of independent trials"), ylabel=label("错误率上限", "Upper bound"))
    for ax in ci_axes:
        ax.legend(fontsize=8)
    figure(root, ci_figure, "03_confidence")
    table(root, "confidence", "trials,errors,estimate,lower,upper,zero_one,zero_two",
          zip(sizes, errors, estimates, *intervals.T, zero_one, zero_two))
    return zero_one[-1], zero_two[-1]


# 8. 不同性能指标的联合分析
def compare_metrics(root, results):
    print("\n8. 不同性能指标的联合分析")
    evm_figure, evm_axis = panels(1, 1, width=9, height=4)
    for order, mode, name in CASES:
        width = order.bit_length()-1
        measured = np.array([row["evm"] for row in results[name]])
        expected = np.sqrt((1 if mode == "pam" else 2)/(2*width*10**(EBN0_VALUES/10)))
        line, = evm_axis.semilogy(EBN0_VALUES, 100*expected, "--" if mode == "qam" else "-", label=name)
        evm_axis.plot(EBN0_VALUES, 100*measured, "o", color=line.get_color(),
                      markersize=7 if mode == "pam" else 4, mfc="none" if mode == "pam" else line.get_color())
        index = np.argmin(abs(EBN0_VALUES - 8))
        row = results[name][index]  # Eb/N0=8dB，完整打印一行可追溯的评价。
        signal_to_error_db = -20*np.log10(row["evm"])
        print(name, f"{EBN0_VALUES[index]:g} dB，BER/保守{CONFIDENCE:.0%}区间/EVM%/信号误差比dB:",
              row["ber"], row["ber_ci"], 100*row["evm"], signal_to_error_db)
    evm_axis.set(title=label("同一比特信噪比下的 EVM", "Same Eb/N0 does not imply the same symbol SNR or BER"),
                 xlabel="Eb/N0 / dB", ylabel=label("均方根 EVM / %", "Reference RMS EVM / %"))
    evm_axis.set_yticks([12, 20, 30, 50, 80, 100, 130])
    evm_axis.yaxis.set_major_formatter(ScalarFormatter())
    evm_axis.legend(ncols=2)
    figure(root, evm_figure, "04_evm")
    print("1/EVM² 是参考信号/误差功率比；仅当误差是加性噪声时解释为 SNR。")
    print("达到目标 BER 所需的 Eb/N0、接收功率或距离，应在相同格式/速率/带宽和统计条件下比较。")


# 9. 收发系统误差分析
def device_metrics(root, device):
    print("\n9. 收发系统误差分析")
    data = pam_observations(**device)
    expected_bits = data["bits"]
    decoded = demodulate_gray(data["received"], 4, "pam")
    hardware = error_rates(expected_bits, decoded, bits_per_symbol=2)
    hardware_evm = evm_rms(data["transmitted"], data["received"])
    print("器件链路 bits/errors/BER、symbols/errors/SER、EVM%:", hardware["bit_count"],
          hardware["bit_errors"], hardware["ber"], hardware["symbol_count"], hardware["symbol_errors"],
          hardware["ser"], 100*hardware_evm)
    print("DAC/ADC 限幅比例", data["clipping"])
    print("器件链路只报告描述性统计，不直接套用独立试验置信区间。")
    hardware_figure, hardware_axes = panels(2, 1, width=11, height=5.5)
    hardware_axes[0].plot(data["transmitted"][:96], "o-", label=label("发送参考（仅核对）", "Tx reference, evaluation only"))
    hardware_axes[0].plot(data["received"][:96], "x",
                          label=label("已对齐的判决前观测", "Aligned observations, before decisions"))
    hardware_axes[0].set(title=label("误码率和 EVM 使用相同的评价区间", "Same evaluation window for BER/SER and EVM"),
                         ylabel=label("幅度", "Amplitude"))
    hardware_axes[1].plot(abs(data["received"][:256]-data["transmitted"][:256]), ".-")
    hardware_axes[1].set(title=f"BER = {hardware['ber']:.3g}, RMS EVM = {100*hardware_evm:.3f}%",
                         xlabel=label("符号序号", "Symbol index"), ylabel=label("绝对幅度误差", "Absolute error"))
    hardware_axes[0].set_xlabel(label("符号序号", "Symbol index"))
    hardware_axes[0].legend(ncols=2, loc="upper center")
    hardware_axes[0].set_ylim(-3.8, 4.9)
    figure(root, hardware_figure, "05_chain")
    table(root, "chain", "k,position,sent,received,difference",
          ((i, data["positions"][i], tx, rx, rx-tx) for i, (tx, rx) in
           enumerate(zip(data["transmitted"], data["received"]))))
    return dict(**hardware, evm=hardware_evm, clip=data["clipping"])


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(symbols=SYMBOL_COUNT, block_size=BLOCK_SIZE, confidence=CONFIDENCE, formats=CASES,
                     ebn0_db=EBN0_VALUES, seeds=[[1000+100*i+j for j in range(len(EBN0_VALUES))]
                                              for i in range(len(CASES))],
                     alignment_bits=128, alignment_seed=25, delays=[1, 17, -13], device=pam_settings(),
                     comparisons=device_conditions(PAM_DEVICE["symbol_rate"]), comparison_symbols=COMPARISON_COUNT,
                     vector_seed=41, vector_variance=.04, probability=.01, probability_seed=42,
                     trial_sizes=TRIAL_SIZES))
    aligned = alignment(root)
    results = error_curves(root)
    error_vectors(root)
    zero_upper = probability_bounds(root)
    compare_metrics(root, results)
    hardware = device_metrics(root, PAM_DEVICE)
    cases = compare_devices(root, PAM_DEVICE, COMPARISON_COUNT)
    return report(root, alignment_errors=aligned, points=sum(map(len, results.values())),
                  zero_upper=zero_upper, hardware=hardware, device_cases=cases)


if __name__ == "__main__":
    main()
    plt.show()
