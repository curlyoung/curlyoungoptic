"""第 204 课　强度调制发射机。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _imdd import (ASCENDING, CASES, DPI, GUARD, POINTS, TX, payload_slice, payload_time,
                   random_record, short_record, static_levels)
from _lesson import BLUE, GREEN, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.field import field_to_power

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem


# 1. 4-PAM 符号与稳态驱动
def operating_points(root):
    drives, powers = static_levels()
    table(root, "levels", "label,bits,symbol,drive_v,power_mw",
          [(k, f"{k:02b}", POINTS[k], u, p*1e3) for k, u, p in zip(ASCENDING, drives, powers)])


# 2. RRC 成形、DAC 与输出光场
def plot_stages(root, symbols, tx, stages):
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.7), layout="constrained", sharex=True)
    k = np.arange(symbols.size)
    axes[0].stem(k, symbols, basefmt=" ", linefmt=BLUE, markerfmt="o")
    axes[0].set(yticks=POINTS[ASCENDING], ylim=(-4, 4), ylabel=label("发送符号", "Symbol"))
    # 两级波形各自扣除其因果时延，横轴统一为数据符号坐标。
    td = np.arange(stages["target"].size) / TX.sps - TX.span/2 - GUARD
    t = payload_time(tx, np.arange(tx["field"].size))
    axes[1].plot(td, stages["target"], ".", color=RED, ms=4, label=label("目标", "Target"))
    axes[1].plot(t, stages["drive"], color=BLUE, lw=1.5, label=label("驱动", "Drive"))
    axes[1].set(ylabel=label("电压", "Voltage")+" (V)", ylim=(-2.2, 2.6))
    axes[1].legend(ncol=2, loc="upper right")
    axes[2].plot(t, field_to_power(tx["field"])*1e3, color=GREEN)
    axes[2].set(ylabel=label("光功率", "Power")+" (mW)", xlim=(-.5, k.size-.5),
                xlabel=label("符号序号", "Symbol index"), xticks=k)
    save(root, fig, "01_transmitter", DPI)


def main(root=RESULT):
    prepare(root, CASES)
    operating_points(root)
    stages = {}
    _, symbols, short_tx = short_record(stages=stages)
    with plt.rc_context(STYLE):
        plot_stages(root, symbols, short_tx, stages)

    _, _, tx = random_record(stages=stages)
    valid = payload_slice(tx)
    drive = stages["drive"][valid]
    power = field_to_power(tx["field"][valid])
    biased = drive + TX.bias
    outside = np.count_nonzero((biased < -TX.v_pi) | (biased > 0))
    stats = dict(gain=tx["gain"], peak_v=np.max(np.abs(drive)), outside=int(outside),
                 samples=drive.size, dac_clip=tx["dac_clip"], mean_mw=power.mean()*1e3)
    table(root, "waveforms", ",".join(stats), [stats.values()])
    finish(root, dict(stats, delays_s=tx["delay_seconds"], **tx["timebase"]), [
        f"4-PAM: peak {stats['peak_v']:.5f} V, outside {outside}/{drive.size}, "
        f"mean {stats['mean_mw']:.6f} mW"])


if __name__ == "__main__":
    main()
    plt.show()
