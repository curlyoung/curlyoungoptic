from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _lesson import BLUE, GREEN, RED, STYLE, figure, label, panels, report, start, table
from curlyoungoptic.source import (
    bits_to_int,
    bits_to_ints,
    generate_bits,
    generate_symbols,
    int_to_bits,
    ints_to_bits,
)


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数：修改此处调整本课配置，运行过程在函数内执行。
BIT_WIDTH = 4
INTEGER_VALUE = 5
INTEGER_VALUES = [0, 1, 5, 15]
BIT_COUNT = 2048
RANDOM_SEED = 25
CONSTELLATION = np.array([-3.0, -1.0, 1.0, 3.0])
SYMBOL_COUNT = 32768
SYMBOL_SEED = 10
DISTRIBUTIONS = [
    ("均匀", {}),
    ("自定义", {"mode": "custom", "distribution": [0.1, 0.4, 0.4, 0.1]}),
    ("Maxwell–Boltzmann", {"mode": "maxwell-boltzmann", "factor": 0.2}),
]


# 1. 比特与整数转换
def bit_groups_demo(root):
    # 批量示例依次得到 0000、0001、0101、1111，往返后应恢复 [0, 1, 5, 15]。
    bit_values = int_to_bits(INTEGER_VALUE, BIT_WIDTH)
    bit_groups = ints_to_bits(INTEGER_VALUES, BIT_WIDTH)
    print("\n1. 比特与整数转换")
    print("单值转换:", INTEGER_VALUE, "->", bit_values, "->", bits_to_int(bit_values))
    print("批量转换:\n", INTEGER_VALUES, "\n->\n", bit_groups, "\n->\n", bits_to_ints(bit_groups))

    table(root, "groups", "input,bits,restored",
          ((v, "".join(map(str, group)), bits_to_int(group)) for v, group in zip(INTEGER_VALUES, bit_groups)))


# 2. 随机比特源
def random_bits(root):
    bits = generate_bits(count=BIT_COUNT, seed=RANDOM_SEED)
    print("\n2. 随机比特源")
    print("比特长度:", bits.size)
    print("前 32 位:", bits[:32])
    print("样本中 0 和 1 的比例:", np.mean(bits == 0), np.mean(bits == 1))

    n = np.arange(1, len(bits)+1)
    proportion = np.cumsum(bits)/n
    fig, ax = panels(width=11, height=3.4)
    shown = min(32, BIT_COUNT)
    ax[0].stairs(bits[:shown], baseline=None, color=BLUE)
    ax[0].set(title=label(f"前 {shown} 位", f"First {shown} bits"),
              xlabel=label("比特序号", "Bit index"), ylabel=label("比特值", "Bit"), yticks=[0, 1],
              xticks=np.arange(0, shown+1, 4), ylim=(-.15, 1.15), xlim=(0, shown))
    ax[1].plot(n, proportion, color=GREEN, label=label("累计比例", "Cumulative fraction"))
    ax[1].axhline(.5, ls="--", color=RED, label=label("理论概率", "Probability"))
    ax[1].fill_between(n, .5-.5/np.sqrt(n), .5+.5/np.sqrt(n), color=BLUE, alpha=.10)
    ax[1].set(title=label("1 所占的比例", "Fraction of ones"),
              xlabel=label("已观察位数", "Bits observed"), ylabel=label("比例", "Fraction"), xlim=(0, BIT_COUNT),
              ylim=(.37, .63))
    ax[1].legend()
    figure(root, fig, "01_bits")
    table(root, "bits", "count,bit,ones_fraction", zip(n, bits, proportion))
    return bits.sum(), proportion[-1]


# 3. 符号概率抽样
def symbol_distributions(root):
    print("\n3. 符号概率抽样")
    print("符号数量:", SYMBOL_COUNT)
    print("原始符号集合:", CONSTELLATION)
    rows, energies = [], []
    fig, axes = panels(1, len(DISTRIBUTIONS), width=11, height=3.5, sharey=True)
    for axis, (name, options) in zip(axes, DISTRIBUTIONS):
        result = generate_symbols(SYMBOL_COUNT, SYMBOL_SEED, CONSTELLATION, **options)
        symbols = result["symbols"]
        labels = result["labels"]
        points = result["constellation"]
        probabilities = result["probabilities"]
        frequencies = np.bincount(labels, minlength=CONSTELLATION.size) / SYMBOL_COUNT
        weighted_energy = np.dot(probabilities, np.abs(points) ** 2)
        print(f"{name}分布")
        print("理论概率:", probabilities)
        print("经验频率:", frequencies)
        print("实际归一化星座:", points)
        print("归一化尺度:", result["normalization_scale"])
        print("加权理论能量:", weighted_energy)
        print("样本平均能量:", np.mean(np.abs(symbols) ** 2))
        print("熵 [bit/符号]:", result["entropy_bits"])
        print("前 12 个标签:", labels[:12])
        print("前 12 个符号:", symbols[:12])
        print("符号与标签对应:", np.array_equal(symbols, points[labels]))
        rows.extend((name, j, raw, value, p, f) for j, (raw, value, p, f) in enumerate(
            zip(CONSTELLATION, points, probabilities, frequencies)))
        energies.append((name, result["normalization_scale"]**2, weighted_energy,
                         np.mean(abs(symbols)**2), result["entropy_bits"]))
        axis.bar(CONSTELLATION, frequencies, .95, label=label("样本频率", "Observed"), color=BLUE)
        axis.scatter(CONSTELLATION, probabilities, marker="_", s=340, lw=2, label=label("理论概率", "Probability"),
                     color=RED, zorder=3)
        axis.set(title=label(name, {"均匀": "Uniform", "自定义": "Custom"}.get(name, name)),
                 xlabel=label("原始电平", "Raw level"), xticks=CONSTELLATION, ylim=(0, .52))
    axes[0].set_ylabel(label("概率或频率", "Probability or frequency"))
    axes[0].legend(ncols=2)
    figure(root, fig, "02_probabilities")
    table(root, "points", "distribution,label,raw,normalized,probability,frequency", rows)
    table(root, "energy", "distribution,raw_energy,normalized_energy,sample_energy,entropy", energies)
    return energies


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(bit_width=BIT_WIDTH, value=INTEGER_VALUE, values=INTEGER_VALUES,
                     bit_count=BIT_COUNT, bit_seed=RANDOM_SEED, levels=CONSTELLATION,
                     symbol_count=SYMBOL_COUNT, symbol_seed=SYMBOL_SEED, distributions=DISTRIBUTIONS))
    np.set_printoptions(precision=6, suppress=True)
    bit_groups_demo(root)
    ones, fraction = random_bits(root)
    energies = symbol_distributions(root)
    return report(root, ones=ones, ones_fraction=fraction, records=energies)


if __name__ == "__main__":
    main()
    plt.show()
