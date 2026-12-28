from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _lesson import BLUE, GREEN, RED, STYLE, figure, label, panels, report, start, table
from curlyoungoptic.channel import average_power
from curlyoungoptic.modulation import (
    apsk_constellation,
    demodulate_gray,
    gray_code,
    gray_mapping,
    modulate_gray,
    pam_constellation,
    psk_constellation,
    qam_constellation,
)
from curlyoungoptic.source import bits_to_ints, generate_bits, ints_to_bits


RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
# 实验参数：修改此处调整本课配置，运行过程在函数内执行。
BIT_VALUES = [1, 0, 0, 1, 1, 1, 0, 0]
SYMBOL_COUNT = 256
DATA_SEED = 25


# 1. 从比特到符号
def assign_labels(root):
    print("\n1. 从比特到符号")
    groups = np.array(BIT_VALUES).reshape(-1, 2)
    labels = bits_to_ints(groups)
    levels = pam_constellation(4)
    print("每行两位，高位在前:\n", groups)
    print("整数标签:", labels)
    print("顺序查表:", levels[labels])

    # 2. nature 编码与 gray 编码
    print("\n2. nature 编码与 gray 编码")
    natural = ints_to_bits(np.arange(4), 2)
    gray = gray_code(2)
    print("电平  nature 编码  gray 编码")
    for level, (high, low), code in zip(levels, natural, gray):
        print(f"{level:+.0f}         {high}{low}          {code}")
    mapping = gray_mapping(4, mode="pam")
    table(root, "labels", "level,nature,gray",
          ((v, f"{h}{l}", g) for v, (h, l), g in zip(levels, natural, gray)))
    print("nature 编码对应的电平:", levels[labels])
    print("gray 编码对应的电平:", mapping[labels])
    return levels, gray, mapping


# 3. 星座能量与归一化
def constellations(root):
    print("\n3. 星座能量与归一化")
    cases = [
        ("pam", pam_constellation(4)),
        ("psk", psk_constellation(8)),
        ("qam", qam_constellation(16)),
        ("apsk", apsk_constellation(16)),
    ]
    fig, axes = panels(2, 2, width=9, height=8)
    energy, coordinates = [], []
    for axis, (mode, raw) in zip(axes.flat, cases):
        order = raw.size
        width = order.bit_length() - 1
        points = gray_mapping(order, mode, normalize=True)
        name = f"{order}-{mode.upper()}"
        print(f"{name} 等概率平均能量: {average_power(raw.ravel()):.6f} → {average_power(points):.6f}")

        bits = generate_bits(SYMBOL_COUNT * width, seed=DATA_SEED)
        symbols = modulate_gray(bits, order, mode, normalize=True)
        print(f"  随机发送 {symbols.size} 个符号，实际平均能量为 {average_power(symbols):.6f}")
        if mode == "pam":
            outer = np.count_nonzero(np.abs(symbols) > 1)
            print(f"  其中能量为 1.8 的有 {outer} 个，能量为 0.2 的有 {symbols.size - outer} 个。")

        axis.axhline(0, color="gray", linewidth=0.6)
        axis.axvline(0, color="gray", linewidth=0.6)
        energy.append((name, average_power(raw.ravel()), average_power(points), average_power(symbols)))
        axis.scatter(points.real, points.imag, s=30, color=BLUE)
        for index, point in enumerate(points):
            coordinates.append((name, f"{index:0{width}b}", point.real, point.imag))
            axis.annotate(
                f"{index:0{width}b}", (point.real, point.imag),
                xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9,
            )
        axis.set(title=name, xlabel="I", ylabel="Q", xlim=(-1.65, 1.65),
                 ylim=(-1.55, 1.65), aspect="equal")
    figure(root, fig, "01_constellations")
    table(root, "energy", "format,raw,normalized,sample", energy)
    table(root, "coordinates", "format,bits,I,Q", coordinates)
    return energy


# 4. 调制与无噪声解调
def round_trip(root, levels, gray, mapping):
    groups = np.array(BIT_VALUES).reshape(-1, 2)
    labels = bits_to_ints(groups)
    print("\n4. 调制与无噪声解调")
    sent = modulate_gray(BIT_VALUES, 4, "pam", normalize=True)
    restored = demodulate_gray(sent, 4, "pam", normalize=True)
    mismatched = demodulate_gray(sent, 4, "pam", normalize=False)
    print("发送端采用归一化 4-PAM，接收电平与发送电平相同。")
    for pair, level, decoded in zip(groups, sent, restored.reshape(-1, 2)):
        print(f"发送 {pair[0]}{pair[1]} → 电平 {level:+.3f} → 接收端恢复 {decoded[0]}{decoded[1]}")

    print("\n如果接收端仍按原始电平 −3、−1、+1、+3 判决，会怎样？")
    for level, correct, wrong in zip(sent, restored.reshape(-1, 2), mismatched.reshape(-1, 2)):
        if not np.array_equal(correct, wrong):
            index = bits_to_ints(wrong.reshape(1, 2))[0]
            print(f"收到 {level:+.3f}，最接近的原始电平是 {mapping[index]:+.0f}，"
                  f"因此把 {correct[0]}{correct[1]} 误读为 {wrong[0]}{wrong[1]}。")



    fig, axes = panels(2, 1, width=9, height=4.5, sharex=True)
    for ax, scale, bits, title in (
        (axes[0], np.sqrt(average_power(levels)), restored, label("双方使用相同尺度", "Matched scale")),
        (axes[1], 1, mismatched, label("仍用原始电平判决", "Unscaled reference")),
    ):
        ref = levels / scale
        for threshold in (ref[:-1] + ref[1:]) / 2:
            ax.axvline(threshold, ls="--", color="0.55", lw=1)
        ax.scatter(ref, np.ones_like(ref), color=BLUE, marker="s", s=40)
        for x, code in zip(ref, gray):
            ax.text(x, 1.15, code, ha="center", color=BLUE)
        for v, pair, decoded in zip(sent, groups, bits.reshape(-1, 2)):
            color = GREEN if np.array_equal(pair, decoded) else RED
            ax.scatter(v, 0, s=42, color=color)
            ax.text(v, -.2, f"{decoded[0]}{decoded[1]}", ha="center", va="top", color=color)
        ax.set(title=title, yticks=[0, 1], yticklabels=[label("收到", "Input"), label("参考", "Reference")],
               xlim=(-3.4, 3.4), ylim=(-.65, 1.7))
        ax.grid(False, axis="x")
    axes[1].set_xlabel(label("电平", "Level"))
    figure(root, fig, "02_decisions")
    table(root, "decisions", "sent,received,matched,mismatched",
          ((f"{v:02b}", x, f"{a:02b}", f"{b:02b}") for v, x, a, b in
           zip(labels, sent, bits_to_ints(restored.reshape(-1, 2)), bits_to_ints(mismatched.reshape(-1, 2)))))
    return np.count_nonzero(restored != BIT_VALUES), np.count_nonzero(mismatched != BIT_VALUES)


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(bits=BIT_VALUES, symbol_count=SYMBOL_COUNT, seed=DATA_SEED,
                     formats=dict(pam=4, psk=8, qam=16, apsk=16), normalize=True))
    np.set_printoptions(precision=5, suppress=True)
    levels, gray, mapping = assign_labels(root)
    energy = constellations(root)
    matched, mismatched = round_trip(root, levels, gray, mapping)
    return report(root, matched_errors=matched, mismatched_errors=mismatched,
                  bits=len(BIT_VALUES), energies=energy)


if __name__ == "__main__":
    main()
    plt.show()
