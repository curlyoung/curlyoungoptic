"""第 203 课　光电探测器。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import constants

from _imdd import ASCENDING, CONFIG, DPI, POINTS, SEED, static_levels
from _lesson import BLUE, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.field import power_to_field
from curlyoungoptic.photodetector import direct_detection, photodiode, tia

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
FRONT = dict(responsivity=.8, transimpedance=1000., sample_rate=100e9,
             bandwidth=10e9, taps=255, temperature_c=25.)
N, LOAD = 131072, 50.


# 1. 光功率、光电流与跨阻电压
def conversion(root, powers):
    current = photodiode(power_to_field(powers), responsivity=FRONT["responsivity"])
    volts = tia(current, transimpedance=FRONT["transimpedance"])
    table(root, "levels", "symbol,power_mw,current_ua,voltage_v",
          zip(POINTS[ASCENDING], powers*1e3, current*1e6, volts))
    return volts


# 2. 散粒噪声与负载热噪声
def fluctuations(root, powers):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained", sharey=True)
    shot = 2 * constants.e * powers * FRONT["responsivity"]
    thermal = 4 * constants.k * (FRONT["temperature_c"] + constants.zero_Celsius) / LOAD
    for i, (kind, psd) in enumerate((("shot", shot), ("thermal", np.full_like(shot, thermal)))):
        means, measured = np.empty_like(powers), np.empty_like(powers)
        for j, power in enumerate(powers):
            st = {}
            wave, _ = direct_detection(
                np.full(N, power_to_field(power)), **FRONT, shot_noise="gaussian" if i == 0 else "off",
                load_resistance=None if i == 0 else LOAD, seed=SEED + 2*j + i, stages=st)
            h = st["front"]
            steady = wave[h.size-1:N]
            means[j], measured[j] = steady.mean(), steady.std()
        enbw = FRONT["sample_rate"] * np.dot(h, h) / 2
        predicted = FRONT["transimpedance"] * np.sqrt(psd * enbw)
        rows.extend((p*1e3, kind, steady.size, v, s, t)
                    for p, v, s, t in zip(powers, means, measured, predicted))
        ax = axes[i]
        ax.plot(powers*1e3, predicted*1e3, color=BLUE, label=label("理论", "Theory"))
        ax.scatter(powers*1e3, measured*1e3, color=RED, zorder=3, label=label("实测", "Measured"))
        ax.set(title=label("散粒噪声", "Shot noise") if i == 0 else label("负载热噪声", "Thermal noise"),
               xlabel=label("入射功率", "Incident power")+" (mW)", ylim=(0, 2.1),
               xticks=powers*1e3, xticklabels=[f"{x*1e3:.3f}" for x in powers])
        ax.legend(loc="lower right")
    axes[0].set_ylabel(label("稳态电压标准差", "Voltage standard deviation")+" (mV)")
    save(root, fig, "01_noise", DPI)
    table(root, "noise", "power_mw,source,count,mean_v,std_v,predicted_std_v", rows)
    return enbw, rows


def main(root=RESULT):
    _, powers = static_levels()
    prepare(root, dict(modulation=CONFIG["modulation"], powers_w=powers.tolist(), front=FRONT,
                       load_ohm=LOAD, count=N, seed=SEED, sources=["gaussian", "load_only"],
                       dark_current_a=0., response="gauss", dpi=DPI))
    with plt.rc_context(STYLE):
        volts = conversion(root, powers)
        enbw, rows = fluctuations(root, powers)
    finish(root, dict(voltages_v=volts.tolist(), gaps_v=np.diff(volts).tolist(), enbw_hz=enbw,
                      max_relative_error=max(abs(s/t-1) for *_, s, t in rows)), [
        f"4-PAM: {volts} V, ENBW {enbw/1e9:.4f} GHz",
        *(f"{p:.5f} mW {kind}: {s*1e3:.4f} mV (expected {t*1e3:.4f})" for p, kind, _, _, s, t in rows)])


if __name__ == "__main__":
    main()
    plt.show()
