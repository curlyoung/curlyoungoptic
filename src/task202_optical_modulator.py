"""第 202 课 · 光调制器。从双臂干涉得到 MZM 静态曲线，再反求驱动。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _lesson import BLUE, GREEN, INK, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.channel import linear_to_db
from curlyoungoptic.field import field_to_power, optical_combiner, power_to_field
from curlyoungoptic.optical_modulator import mzm

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
CONFIG = dict(modulation="4-PAM", input_mw=1., v_pi=4., bias_v=-2., probe_v=.5, sweep_points=801,
              target_mw=np.linspace(.1, .9, 4).tolist(),
              extinction_db=linear_to_db(9), dpi=150)


# 1. 双臂干涉与光强调制
def transfer(root, cfg, incident, metrics):
    v_pi = cfg["v_pi"]
    drive = np.linspace(0, 2*v_pi, cfg["sweep_points"])
    theta = np.pi * drive / (2*v_pi)
    # 用第 201 课的无损合束器先分光再合光，独立验证调制器返回的复场。
    top, bottom = optical_combiner(incident, 0)
    phase = np.exp(1j*theta)
    a, b = optical_combiner(top*phase, bottom*phase.conj())
    output = mzm(incident, drive, v_pi=v_pi, bias=0)
    pa, pb = field_to_power(output)*1000, field_to_power(b)*1000
    ratio = (output / incident).real
    metrics.update(arm_field_error=np.max(abs(output-a)),
                   balance_error_mw=np.max(abs(pa+pb-cfg["input_mw"])))
    table(root, "transfer", "drive_v,phase_difference_rad,field_ratio,a_mw,b_mw",
          zip(drive, 2*theta, ratio, pa, pb))

    fig, (p, f, w) = plt.subplots(3, 1, sharex=True, figsize=(9.2, 7.9), layout="constrained")
    p.plot(drive, theta/np.pi, color=BLUE, label=label("上臂", "Upper arm"))
    p.plot(drive, -theta/np.pi, color=RED, label=label("下臂", "Lower arm"))
    p.set(title=label("两臂施加相反的相移", "Opposite arm phases"), ylabel=r"$\phi\,/\,\pi$")
    f.plot(drive, ratio, color=BLUE)
    f.axhline(0, ls="--", lw=1, color=INK)
    f.set(title=label("和端口的光场传输系数", "Sum-port field transmission"),
          ylabel=r"$E_A\,/\,E_i$")
    w.plot(drive, pa, color=BLUE, label=label("和端口 A", "Port A"))
    w.plot(drive, pb, color=RED, label=label("差端口 B", "Port B"))
    w.set(title=label("两个端口的功率互补", "Complementary output powers"),
          ylabel=label("光功率", "Power")+" (mW)", xlabel=label("驱动电压", "Drive")+" (V)",
          xlim=(0, 2*v_pi), xticks=np.arange(5)*v_pi/2)
    for ax in (p, f, w):
        ax.axvline(v_pi, color=INK, lw=1, ls=":")
    for ax in (p, w):
        ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    save(root, fig, "01_transfer", cfg["dpi"])


# 2. 偏置电压与工作点
def bias_points(root, cfg, incident):
    v_pi, probe = cfg["v_pi"], cfg["probe_v"]
    bias = np.arange(-2, 3)*v_pi/2
    readings = []
    drive = np.linspace(-v_pi, v_pi, cfg["sweep_points"])
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.3), layout="constrained")
    ax = axes[0]
    for value, color in zip(bias, (INK, BLUE, GREEN, RED, INK)):
        points = mzm(incident, [-probe, 0., probe], v_pi=v_pi, bias=value)
        readings.append((value, *(field_to_power(points)*1000)))
        if value == v_pi:  # 两个谷底偏置的功率曲线重合。
            continue
        power = field_to_power(mzm(incident, drive, v_pi=v_pi, bias=value))*1000
        name = f"{value:+g} V" if value else "0 V"
        if value == -v_pi:
            name = f"±{v_pi:g} V"
        ax.plot(drive, power, color=color, label=name)
    table(root, "bias", "bias_v,negative_probe_mw,zero_drive_mw,positive_probe_mw", readings)
    ax.axvline(0, color=INK, ls=":", lw=1.1)
    ax.set(title=label("改变偏置，比较零驱动附近的斜率", "Slope near zero drive for each bias"),
           xlabel=label("驱动电压", "Drive")+" (V)", ylabel=label("光功率", "Power")+" (mW)",
           xlim=(-v_pi, v_pi))
    ax.legend(title=label("偏置", "Bias"), loc="center left", bbox_to_anchor=(1, .5))
    return fig, axes[1]


# 3. 从目标光功率反求驱动
def operating_points(root, cfg, incident, metrics, fig, ax):
    v_pi, bias = cfg["v_pi"], cfg["bias_v"]
    drive = np.linspace(-v_pi-bias, -bias, cfg["sweep_points"])
    curve = field_to_power(mzm(incident, drive, v_pi=v_pi, bias=bias))*1000
    ax.plot(drive, curve, color=INK)
    # 在同一上升支路上比较等间隔功率和等间隔电压，保持外档不变。
    targets = np.asarray(cfg["target_mw"])
    if (targets.shape != (4,) or not np.all(np.diff(targets) > 0)
            or targets[0] < 0 or targets[-1] > cfg["input_mw"]):
        raise ValueError("需要四个递增且落在调制器功率范围内的目标值。")
    inverse = -2*v_pi/np.pi * np.arccos(np.sqrt(targets/cfg["input_mw"])) - bias
    uniform = np.linspace(inverse[0], inverse[-1], 4)
    out = mzm(incident, np.stack((inverse, uniform)), v_pi=v_pi, bias=bias)
    recovered, actual = field_to_power(out)*1000
    table(root, "levels", "target_mw,inverse_v,recovered_mw,uniform_v,actual_mw",
          zip(targets, inverse, recovered, uniform, actual))
    metrics.update(drive_v=uniform.tolist(), vpp_v=np.ptp(uniform),
                   powers_mw=actual.tolist(), spacing_mw=np.diff(actual).tolist())
    for v, p in zip(uniform, actual):
        ax.plot([drive[0], v, v], [p, p, 0], ":", color=BLUE, lw=1.2)
    ax.scatter(inverse, recovered, facecolors="none", edgecolors=RED, s=95, zorder=3,
               label=label("等功率间隔", "Uniform power"))
    ax.scatter(uniform, actual, color=BLUE, s=24, zorder=4,
               label=label("等电压间隔", "Uniform voltage"))
    ax.set(title=label("4-PAM 的四个静态工作点", "Four 4-PAM operating points"),
           xlabel=label("驱动电压", "Drive")+" (V)", ylabel=label("光功率", "Power")+" (mW)",
           ylim=(-.04, cfg["input_mw"]*1.04))
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    save(root, fig, "02_bias", cfg["dpi"])
    return drive, curve, uniform, actual


# 4. 有限消光比与残余光功率
def extinction(root, cfg, incident, metrics, drive, ideal, levels, original):
    # 两种消光比在同一组电压上比较，理想曲线和四档读数沿用上一节。
    er = cfg["extinction_db"]
    out = mzm(incident, np.r_[drive, levels], v_pi=cfg["v_pi"], bias=cfg["bias_v"], extinction_db=er)
    finite, shifted = np.split(field_to_power(out)*1000, [drive.size])
    table(root, "extinction", "drive_v,ideal_mw,finite_mw", zip(drive, ideal, finite))
    metrics.update(finite_range_mw=[finite.min(), finite.max()], finite_levels_mw=shifted.tolist(),
                   device_er_db=linear_to_db(finite.max()/finite.min()),
                   outer_ratio_db=linear_to_db(shifted[-1]/shifted[0]))
    fig, ax = plt.subplots(figsize=(9.2, 4.9), layout="constrained")
    ax.plot(drive, ideal, color=BLUE, label=label("理想平衡", "Balanced"))
    ax.plot(drive, finite, color=RED, label=f"ER = {er:.2f} dB")
    for x in levels:
        ax.axvline(x, color=INK, ls=":", lw=1)
    for values, color in [(original, BLUE), (shifted, RED)]:
        ax.scatter(levels, values, color=color, zorder=3)
    ax.set(title=label("有限消光比压缩四档光功率的间隔", "Finite extinction compresses all three gaps"),
           xlim=(drive.min(), drive.max()), ylim=(-.04, cfg["input_mw"]*1.04),
           xlabel=label("驱动电压", "Drive")+" (V)", ylabel=label("输出光功率", "Output power")+" (mW)")
    ax.legend(loc="upper left")
    save(root, fig, "03_extinction", cfg["dpi"])


def main(root=RESULT):
    cfg, metrics = CONFIG, {}
    incident = power_to_field(cfg["input_mw"]*1e-3)
    prepare(root, cfg)
    with plt.rc_context(STYLE):
        transfer(root, cfg, incident, metrics)
        fig, ax = bias_points(root, cfg, incident)
        drive, ideal, levels, original = operating_points(root, cfg, incident, metrics, fig, ax)
        extinction(root, cfg, incident, metrics, drive, ideal, levels, original)
    finish(root, metrics, [
        f"1. Difference from two-arm interference: {metrics['arm_field_error']:.3e} sqrt(W)",
        f"2. Selected bias: {cfg['bias_v']:g} V, half-wave voltage: {cfg['v_pi']:g} V",
        f"3. 4-PAM drive: {levels[0]:.6f} to {levels[-1]:.6f} V, Vpp = {metrics['vpp_v']:.6f} V",
        f"4. Device ER: {metrics['device_er_db']:.6f} dB, outer level ratio: {metrics['outer_ratio_db']:.6f} dB",
    ])


if __name__ == "__main__":
    main()
    plt.show()
