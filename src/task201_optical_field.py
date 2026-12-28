"""第 201 课 · 光场与光功率。四节实验共用功率和相位约定。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.constants import c

from _lesson import BLUE, GREEN, INK, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.channel import db_to_linear, dbm_to_watts, watts_to_dbm
from curlyoungoptic.field import field_to_power, optical_combiner, power_to_field, voa

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
CONFIG = dict(power_dbm=[0, -10], loss_db=3, beam_mw=1., attenuation_db=20*np.log10(2),
              phase_points=361, wavelength_nm=1550, sample_rate_hz=64e9,
              tone_hz=8e9, samples=1024, dpi=150)


# 1. 光功率与功率单位
def power_units(root, cfg, metrics):
    power = dbm_to_watts(cfg["power_dbm"])
    after = power * db_to_linear(-cfg["loss_db"])
    after_dbm = watts_to_dbm(after)
    table(root, "power", "input_dbm,input_mw,output_mw,output_dbm",
          zip(cfg["power_dbm"], power*1000, after*1000, after_dbm))
    metrics.update(after_loss_mw=(after*1000).tolist(), after_loss_dbm=after_dbm.tolist(),
                   mean_mw=power.mean()*1000, mean_dbm=watts_to_dbm(power.mean()),
                   mean_of_dbm=np.mean(cfg["power_dbm"]))


# 2. 光场与复包络
def field_plane(root, cfg, metrics):
    # 2.1 光功率与光场幅度
    degrees = np.linspace(0, 360, cfg["phase_points"])
    power = np.full(degrees.shape, cfg["beam_mw"] * 1e-3)
    wave = power_to_field(power, np.deg2rad(degrees))

    # 2.2 光场的平均值与平均光功率
    opposite = power_to_field(power[:2], [0, np.pi])
    metrics.update(power_of_mean_w=field_to_power(opposite.mean()),
                   mean_power_w=field_to_power(opposite).mean())

    # 2.3 可变光衰减器
    attenuated = voa(wave, attenuation_db=cfg["attenuation_db"])
    metrics.update(input_amplitude=abs(wave[0]), output_amplitude=abs(attenuated[0]),
                   output_power_mw=field_to_power(attenuated[0])*1000)
    table(root, "field", "phase_deg,real,imag,power_mw,voa_real,voa_imag,voa_mw",
          zip(degrees, wave.real, wave.imag, field_to_power(wave)*1000,
              attenuated.real, attenuated.imag, field_to_power(attenuated)*1000))

    fig, ax = plt.subplots(figsize=(6.6, 6.2), layout="constrained")
    radius = abs(wave[0])
    ax.set_aspect("equal")
    ax.set(xlim=(-1.26*radius, 1.26*radius), ylim=(-1.26*radius, 1.26*radius),
           xlabel=r"Re $E$  ($\sqrt{\mathrm{W}}$)", ylabel=r"Im $E$  ($\sqrt{\mathrm{W}}$)")
    for z, color, width in [(wave, BLUE, 2.7), (attenuated, RED, 1.9)]:
        ax.plot(z.real, z.imag, color=color, label=f"{field_to_power(z[0])*1000:g} mW")
        for direction in (1, 1j, -1, -1j):
            point = z[0] * direction
            ax.annotate("", (point.real, point.imag), (0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=width,
                                        shrinkA=0, shrinkB=0, mutation_scale=15))
    for angle, direction in zip([0, 90, 180, 270], [1, 1j, -1, -1j]):
        tip = radius * 1.13 * direction
        ax.text(tip.real, tip.imag, f"{angle}°", va="center", ha="center")
    ax.set_title(label("衰减前后的复光场", "Optical field before and after attenuation"))
    ax.legend(loc="upper right")
    save(root, fig, "01_field", cfg["dpi"])
    return degrees, wave, attenuated


# 3. 光场相位与相干叠加
def interference(root, cfg, metrics, degrees, wave, attenuated):
    # 3.1 同一位置的两个光场分量
    reference = np.full_like(wave, wave[0])
    local = field_to_power(reference + wave) * 1000
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 8.3), sharex=True, layout="constrained")
    axes[0].plot(degrees, local, color=BLUE, label=label("局部等效值", "Local equivalent"))
    axes[0].plot(degrees, field_to_power(wave)*1000, "--", color=GREEN,
                 label=label("单个分量", "One field"))
    axes[0].set_title(label("同一位置的场叠加", "Local superposition"))
    axes[0].set(ylim=(-.15, 4.35), yticks=[0, 1, 2, 3, 4])

    # 3.2 理想无损光合束器
    def ports(ax, second, title):
        a, b = optical_combiner(reference, second)
        pa, pb = field_to_power(a), field_to_power(b)
        total = field_to_power(reference) + field_to_power(second)
        ax.plot(degrees, pa*1000, color=BLUE, label=label("和端口 A", "Port A"))
        ax.plot(degrees, pb*1000, color=RED, label=label("差端口 B", "Port B"))
        ax.plot(degrees, (pa+pb)*1000, "--", color=GREEN, label=label("总功率", "Sum"))
        ax.set(title=title, ylim=(-.08, 2.18), yticks=[0, .5, 1, 1.5, 2])
        return pa*1000, pb*1000, np.max(abs(pa + pb - total))

    a, b, err = ports(axes[1], wave, label("等功率合束", "Equal inputs"))

    # 3.3 两束光功率不相等时的干涉
    weak_a, weak_b, weak_err = ports(axes[2], attenuated, label("不等功率合束", "Unequal inputs"))
    axes[2].annotate(f"{weak_a.min():g} mW", (180, weak_a.min()), (207, .60),
                     arrowprops=dict(arrowstyle="->", color=INK))
    for ax in axes:
        ax.set_ylabel(label("功率", "Power") + " (mW)")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    axes[-1].set(xlim=(0, 360), xticks=np.arange(0, 361, 45),
                 xlabel=label("相位差", "Phase difference") + " (°)")
    save(root, fig, "02_interference", cfg["dpi"])
    table(root, "phase", "phase_deg,local_mw,a_mw,b_mw,attenuated_a_mw,attenuated_b_mw",
          zip(degrees, local, a, b, weak_a, weak_b))
    metrics.update(equal_balance_error_w=err, unequal_balance_error_w=weak_err,
                   dark_port_mw=weak_a.min())


# 4. 光载频与复包络频谱
def spectrum(root, cfg, metrics):
    fs, n = cfg["sample_rate_hz"], cfg["samples"]
    carrier = c / (cfg["wavelength_nm"] * 1e-9)
    t = np.arange(n) / fs
    tone = power_to_field(np.full(n, cfg["beam_mw"] * 1e-3), 2*np.pi*cfg["tone_hz"]*t)
    # 矩形窗双边功率谱保留直流，纵轴是每格 W，不能再乘频率间隔。
    freq, bins = signal.periodogram(tone, fs, window="boxcar", detrend=False,
                                    return_onesided=False, scaling="spectrum")
    freq, bins = np.fft.fftshift(freq), np.fft.fftshift(bins)
    power = field_to_power(tone)
    peak = freq[bins.argmax()]
    metrics.update(carrier_hz=carrier, optical_hz=carrier+peak, bin_width_hz=fs/n, peak_hz=peak,
                   spectrum_power_mw=bins.sum()*1000, time_power_mw=power.mean()*1000)
    table(root, "spectrum", "offset_hz,bin_power_mw", zip(freq, bins*1000))

    fig, (field_ax, power_ax, fft_ax) = plt.subplots(3, 1, figsize=(9, 7.8), layout="constrained")
    # 前两个子图只展示前 32 个采样间隔，频谱使用整段记录。
    time_ps = t[:33]*1e12
    field_ax.plot(time_ps, tone[:33].real, "o-", ms=4, color=BLUE, label=r"Re $E$")
    field_ax.plot(time_ps, tone[:33].imag, "o-", ms=4, color=RED, label=r"Im $E$")
    field_ax.set(title=label("复包络的实部与虚部", "Complex envelope"),
                 ylabel=r"$E$  ($\sqrt{\mathrm{W}}$)")
    field_ax.legend(loc="upper right", ncols=2, bbox_to_anchor=(1, 1.28))
    power_ax.plot(time_ps, power[:33]*1000, "o-", ms=4, color=GREEN)
    power_ax.set(title=label("瞬时光功率", "Instantaneous power"),
                 ylim=(0, cfg["beam_mw"]*1.28), ylabel=r"$|E|^2$  (mW)")
    for ax in (field_ax, power_ax):
        ax.set(xticks=time_ps[::8], xlim=(0, time_ps[-1]), xlabel=label("时间", "Time") + " (ps)")
    fft_ax.axvline(0, color="#7c919b", ls="--", lw=1.1)
    fft_ax.vlines(freq/1e9, 0, bins*1000, color=BLUE, lw=2.5)
    fft_ax.scatter(peak/1e9, bins.max()*1000, color=BLUE, zorder=3)
    fft_ax.annotate(f"{peak/1e9:+g} GHz", (peak/1e9, bins.max()*1000),
                    xytext=(9, -4), textcoords="offset points")
    fft_ax.set(title=label("以光载频为零点的双边频谱", "Two-sided envelope spectrum"),
               xlim=(-fs/2e9, fs/2e9), xticks=np.linspace(-fs/2e9, fs/2e9, 9),
               ylim=(0, bins.max()*1200), ylabel=label("每格功率", "Power per bin") + " (mW)",
               xlabel=label("相对光载频的频率", "Offset from carrier") + " (GHz)")
    save(root, fig, "03_spectrum", cfg["dpi"])


def main(root=RESULT):
    cfg, metrics = CONFIG, {}
    prepare(root, cfg)
    with plt.rc_context(STYLE):
        power_units(root, cfg, metrics)
        degrees, wave, attenuated = field_plane(root, cfg, metrics)
        interference(root, cfg, metrics, degrees, wave, attenuated)
        spectrum(root, cfg, metrics)
    finish(root, metrics, [
        f"1. Average power: {metrics['mean_mw']:g} mW = {metrics['mean_dbm']:.6f} dBm",
        f"2. VOA: {metrics['input_amplitude']:.8f} -> {metrics['output_amplitude']:.8f} sqrt(W)",
        f"3. Residual power at 180 deg: {metrics['dark_port_mw']:.6f} mW",
        f"4. Peak: {metrics['peak_hz']/1e9:+g} GHz, total: {metrics['spectrum_power_mw']:.8f} mW",
    ])


if __name__ == "__main__":
    main()
    plt.show()
