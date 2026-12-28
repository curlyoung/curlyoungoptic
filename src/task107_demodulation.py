from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from _baseband import PAM_DEVICE, pam_observations, pam_settings
from _lesson import STYLE, figure, label, panels, report, start, table
from curlyoungoptic.modulation import (
    demodulate_gray, detect_symbols, gray_mapping, modulate_gray,
)
from curlyoungoptic.source import bits_to_ints, generate_bits, generate_symbols, ints_to_bits


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数
SYMBOL_COUNT = 65536
PAM_VARIANCE = 0.08
QAM_VARIANCE = 0.04
MB_VARIANCE = 0.16


# 1. 从映射到接收判决
def uniform_decisions(root):
    pam_points = gray_mapping(4, "pam", normalize=True)
    qam_points = gray_mapping(16, "qam", normalize=True)
    pam_bits = generate_bits(2*SYMBOL_COUNT, seed=25)
    qam_bits = generate_bits(4*SYMBOL_COUNT, seed=26)
    pam_sent = modulate_gray(pam_bits, 4, "pam", normalize=True)
    qam_sent = modulate_gray(qam_bits, 16, "qam", normalize=True)
    # 随机抽样沿用第 102 课；复噪声的总功率是每实维方差的两倍。
    pam_noise = np.sqrt(PAM_VARIANCE) * np.random.RandomState(30).standard_normal(SYMBOL_COUNT)
    rng = np.random.RandomState(31)
    qam_sigma = np.sqrt(QAM_VARIANCE)
    qam_noise = qam_sigma * rng.standard_normal(SYMBOL_COUNT)
    qam_noise = qam_noise + 1j * (qam_sigma * rng.standard_normal(SYMBOL_COUNT))
    pam_received, qam_received = pam_sent+pam_noise, qam_sent+qam_noise

    print("1. 从映射到接收判决")
    print("第 103 课验证无噪声往返；本课选择含噪观测对应的符号标签。")
    pam_ml = detect_symbols(pam_received, pam_points)
    qam_ml = detect_symbols(qam_received, qam_points)
    print("前 8 个 4-PAM 观测:", pam_received[:8])
    print("判决符号/标签:", pam_ml["symbols"][:8], pam_ml["labels"][:8])

    # 2. 最近邻与判决区域
    print("\n2. 最近邻与判决区域")
    ordered_pam = np.sort(pam_points)
    ml_thresholds = (ordered_pam[:-1]+ordered_pam[1:])/2
    print("4-PAM 几何顺序电平:", ordered_pam, "ML 门限:", ml_thresholds)
    pam_figure, pam_axis = panels(1, 1, height=3.5)
    pam_axis.hist(pam_received, bins=160, density=True, alpha=.5, label=label("含噪观测", "Noisy observations"))
    for index, threshold in enumerate(ml_thresholds):
        pam_axis.axvline(threshold, color="tab:red", linestyle="--", ymax=.83,
                        label=label("ML 门限", "ML thresholds") if index == 0 else None)
    pam_axis.plot(pam_points, np.zeros(4), "ko", label=label("星座点", "Constellation"))
    pam_axis.set(title=label("4-PAM 的三个判决门限", "4-PAM: nearest-neighbor hard decisions"),
                 xlabel=label("幅度", "Amplitude"), ylabel=label("概率密度", "Density"))
    pam_axis.legend(ncols=3, loc="upper left", bbox_to_anchor=(0, 1.02))
    pam_axis.set_ylim(-.017, pam_axis.get_ylim()[1]*1.25)
    figure(root, pam_figure, "01_pam")

    axis_values = np.linspace(-1.4, 1.4, 281)
    grid_i, grid_q = np.meshgrid(axis_values, axis_values)
    grid = (grid_i+1j*grid_q).reshape(-1)
    region = detect_symbols(grid, qam_points)["labels"].reshape(grid_i.shape)
    qam_figure, qam_axis = panels(1, 1, width=6.6, height=6.1)
    qam_axis.pcolormesh(grid_i, grid_q, region, shading="nearest", cmap="tab20", alpha=.25)
    qam_axis.scatter(qam_received[:3000].real, qam_received[:3000].imag, s=3, alpha=.25,
                     label=label("含噪观测", "Noisy observations"))
    qam_axis.scatter(qam_points.real, qam_points.imag, marker="x",
                     color="black", label=label("星座点", "Constellation"))
    for index, point in enumerate(qam_points):
        qam_axis.annotate(format(index, "04b"), (point.real, point.imag), xytext=(4, 4),
                          textcoords="offset points", fontsize=8)
    qam_axis.set(title=label("16-QAM 的判决区域与比特标签", "16-QAM: ML regions and Gray labels"), xlabel="I", ylabel="Q",
                 xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect="equal")
    figure(root, qam_figure, "02_qam")

    # 3. 高斯噪声下的最大似然判决
    print("\n3. 高斯噪声下的最大似然判决")
    print("ML 最小化 |y-c|²；圆对称复噪声 E|n|²=2*noise_variance。")
    print("PAM 设置/实测噪声功率:", PAM_VARIANCE, np.mean(pam_noise**2))
    print("QAM 设置总功率/实测总功率:", 2*QAM_VARIANCE, np.mean(abs(qam_noise)**2))
    uniform_map = detect_symbols(qam_received, qam_points, rule="map", noise_variance=QAM_VARIANCE)
    print("均匀先验 MAP 与 ML 标签一致:", np.array_equal(uniform_map["labels"], qam_ml["labels"]))

    # 4. 星座尺度与判决边界
    print("\n4. 星座尺度与判决边界")
    # 同一批单位能量观测，误用未归一化电平，会改变判决区域。
    wrong_scale = detect_symbols(pam_received, gray_mapping(4, "pam"))
    pam_labels = np.asarray(bits_to_ints(pam_bits.reshape(-1, 2)), dtype=np.intp)
    print("正确/错误尺度下的符号错误数:", np.count_nonzero(pam_ml["labels"] != pam_labels),
          np.count_nonzero(wrong_scale["labels"] != pam_labels))
    scale_figure, scale_axes = panels(2, 1, width=11, height=5, sharex=True)
    for axis, decided, title in zip(scale_axes, (pam_ml, wrong_scale),
            (label("使用归一化电平", "Correct scale"), label("误用原始电平", "Wrong scale"))):
        axis.plot(pam_sent[:64], "o-", label=label("发送符号（仅核对）", "Tx, evaluation only"))
        axis.plot(pam_received[:64], ".", alpha=.6, label=label("观测值", "Observation"))
        # 比较标签对应的发送星座位置，避免把错误尺度的电压当作正确重构幅度。
        axis.plot(pam_points[decided["labels"][:64]], "x",
                  label=label("标签对应的发送电平", "Chosen label on Tx constellation"))
        axis.set(title=title, ylabel=label("幅度", "Amplitude"))
    scale_axes[-1].set_xlabel(label("符号序号", "Symbol index"))
    scale_axes[0].legend(ncols=3, loc="upper center", fontsize=8)
    for axis in scale_axes:
        axis.set_ylim(-2.25, 2.7)
    figure(root, scale_figure, "03_scale")
    table(root, "decisions", "sent,received,tx_label,ml_label,wrong_scale_label",
          zip(pam_sent[:64], pam_received[:64], pam_labels[:64],
              pam_ml["labels"][:64], wrong_scale["labels"][:64]))
    metrics = dict(pam_power=np.mean(pam_noise**2), qam_power=np.mean(abs(qam_noise)**2),
                   uniform_disagreements=np.count_nonzero(uniform_map["labels"] != qam_ml["labels"]),
                   scale_errors=[np.count_nonzero(r["labels"] != pam_labels) for r in (pam_ml, wrong_scale)])
    return metrics, qam_received, qam_ml["labels"]


# 5. 非均匀先验与最大后验概率判决
def prior_decisions(root, qam_received, qam_labels):
    print("\n5. 非均匀先验与最大后验概率判决")
    source = generate_symbols(SYMBOL_COUNT, 35, gray_mapping(4, "pam"),
                              mode="maxwell-boltzmann", factor=.2)
    mb_points, priors = source["constellation"], source["probabilities"]
    mb_noise = np.sqrt(MB_VARIANCE) * np.random.RandomState(36).standard_normal(SYMBOL_COUNT)
    mb_received = source["symbols"]+mb_noise
    mb_ml = detect_symbols(mb_received, mb_points)
    mb_map = detect_symbols(mb_received, mb_points, rule="map", noise_variance=MB_VARIANCE,
                            probabilities=priors)
    # 两个故意错误的接收配置，仅作单因素对照，仍输出硬标签。
    wrong_prior = detect_symbols(mb_received, mb_points, rule="map", noise_variance=MB_VARIANCE,
                                 probabilities=priors[::-1])
    wrong_variance = detect_symbols(mb_received, mb_points, rule="map", noise_variance=4*MB_VARIANCE,
                                    probabilities=priors)
    sorting = np.argsort(mb_points)
    levels, sorted_priors = mb_points[sorting], priors[sorting]
    midpoints = (levels[:-1]+levels[1:])/2
    # 这是本节四电平/选定先验的相邻边界公式；一般判决仍由全点集比较完成。
    map_thresholds = midpoints+MB_VARIANCE/np.diff(levels)*np.log(sorted_priors[:-1]/sorted_priors[1:])
    print("按标签排序的实际星座/先验:", mb_points, priors)
    print("非均匀星座的 ML/MAP 门限:", midpoints, map_thresholds)
    comparison = []
    for name, result in (("ML", mb_ml), ("MAP", mb_map), ("错误先验", wrong_prior),
                         ("错误方差", wrong_variance)):
        count = np.count_nonzero(result["labels"] != source["labels"])
        print(name, "符号错误数:", count)
        comparison.append((name, count, SYMBOL_COUNT))
    map_figure, map_axes = panels(2, 1, width=10, height=6.5, sharex=True)
    amplitude = np.linspace(levels[0]-1.1, levels[-1]+1.1, 1001)
    for index, point in enumerate(mb_points):
        map_axes[0].plot(amplitude, priors[index]*norm.pdf(amplitude, loc=point, scale=np.sqrt(MB_VARIANCE)),
                         label=f"p(y|i={index}) p(i)")
    for boundaries, color, style, name in ((midpoints, "tab:blue", "--", "ML"),
                                            (map_thresholds, "tab:red", ":", "MAP")):
        for index, boundary in enumerate(boundaries):
            map_axes[0].axvline(boundary, color=color, linestyle=style,
                               label=f"{name} thresholds" if index == 0 else None)
    map_axes[0].set(title=label("非均匀 4-PAM 的加权似然与门限", "Nonuniform 4-PAM: weighted likelihoods and thresholds"),
                    ylabel=label("加权密度", "Weighted density"))
    for rule, options, style in (("ml", {}, "-"),
                                 ("map", {"noise_variance": MB_VARIANCE, "probabilities": priors}, "--")):
        chosen = detect_symbols(amplitude, mb_points, rule=rule, **options)
        map_axes[1].step(amplitude, chosen["symbols"], where="mid", linestyle=style, label=rule.upper())
    map_axes[1].set(xlabel=label("观测幅度", "Observation amplitude"), ylabel=label("判决电平", "Hard decided symbol"))
    map_axes[0].legend(ncols=2, fontsize=8, loc="upper left")
    map_axes[1].legend()
    for axis in map_axes:
        axis.axvspan(midpoints[-1], map_thresholds[-1], color="orange", alpha=.16)
    figure(root, map_figure, "04_map")
    table(root, "nonuniform", "method,symbol_errors,symbols", comparison)
    table(root, "thresholds", "lower,upper,prior_lower,prior_upper,ml,map",
          zip(levels, levels[1:], sorted_priors, sorted_priors[1:], midpoints, map_thresholds))

    # 6. 硬标签与 gray 编码的比特恢复
    print("\n6. 硬标签与 gray 编码的比特恢复")
    map_bits = ints_to_bits(mb_map["labels"], 2).reshape(-1)
    print("前 8 个 MB 观测/硬标签/硬比特:", mb_received[:8], mb_map["labels"][:8],
          map_bits[:16].reshape(-1, 2), sep="\n")
    recovered_bits = demodulate_gray(qam_received, 16, "qam", normalize=True)
    print("QAM 直接解调与标签反映射一致:", np.array_equal(
        recovered_bits, ints_to_bits(qam_labels, 4).reshape(-1)))
    print("MAP 以符号错误概率为目标，不保证同时最小化 BER。")
    print("本课只作固定工作点对照；性能曲线、BER/SER 统计和置信区间留给第 108 课。")
    return dict(ml_thresholds=midpoints, map_thresholds=map_thresholds, comparisons=comparison)


# 7. 时钟恢复后的符号判决
def device_decisions(root):
    print("\n7. 时钟恢复后的符号判决")
    data = pam_observations(**PAM_DEVICE)
    expected_bits = data["bits"]
    hardware = detect_symbols(data["received"], gray_mapping(4, "pam"))
    hardware_bits = ints_to_bits(hardware["labels"], 2).reshape(-1)
    errors = np.count_nonzero(hardware_bits != expected_bits)
    print("评价段前五个观测值、判决电平和比特组:", data["received"][:5],
          hardware["symbols"][:5], hardware_bits[:10].reshape(-1, 2), sep="\n")
    print("评价段符号数/比特数/错误数:", data["received"].size, hardware_bits.size, errors)
    print("DAC/ADC 限幅比例:", data["clipping"])
    hardware_figure, hardware_axes = panels(2, 1, width=11, height=5.5)
    hardware_axes[0].plot(data["received"][:64], ".-", label=label("恢复时钟后的观测", "Recovered observations"))
    hardware_axes[0].plot(hardware["symbols"][:64], "x", label=label("判决电平", "Hard decisions"))
    hardware_axes[0].set(title=label("器件链路上的符号判决", "Device chain: hard decisions after timing recovery"),
                         ylabel=label("幅度", "Amplitude"))
    hardware_axes[1].step(np.arange(96), expected_bits[:96], where="mid",
                          label=label("发送比特（仅核对）", "Tx bits, evaluation only"))
    hardware_axes[1].plot(hardware_bits[:96], ".", label=label("恢复比特", "Recovered hard bits"))
    hardware_axes[1].set(xlabel=label("比特序号", "Bit index"), ylabel=label("比特", "Bit"), yticks=(0, 1))
    for ax in hardware_axes:
        ax.legend(ncols=2, loc="upper center", fontsize=8)
    hardware_axes[0].set_ylim(-3.6, 4.8)
    hardware_axes[1].set_ylim(-.15, 1.35)
    figure(root, hardware_figure, "05_hardware")
    table(root, "recovered", "k,adc_position,observation,decided,b0,b1,tx0,tx1",
          ((k, data["positions"][k], data["received"][k], hardware["symbols"][k],
            *hardware_bits[2*k:2*k+2], *expected_bits[2*k:2*k+2]) for k in range(64)))
    return dict(hardware_bits=hardware_bits.size, hardware_errors=errors, clipping=data["clipping"])


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(symbols=SYMBOL_COUNT, pam_variance=PAM_VARIANCE, qam_variance_per_axis=QAM_VARIANCE,
                     mb_variance=MB_VARIANCE, mb_factor=.2, wrong_variance_scale=4, device=pam_settings(),
                     pam_seed=25, qam_seed=26, mb_seed=35, pam_noise=30, qam_noise=31, mb_noise=36,
                     pam_bins=160, qam_grid=[-1.4, 1.4, 281], scatter_count=3000))
    np.set_printoptions(precision=6, suppress=True)
    uniform, samples, labels = uniform_decisions(root)
    priors = prior_decisions(root, samples, labels)
    hardware = device_decisions(root)
    return report(root, **uniform, **priors, **hardware)


if __name__ == "__main__":
    main()
    plt.show()
