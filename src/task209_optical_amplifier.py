"""第 209 课　光放大器。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import constants, signal

from _imdd import CONFIG, COUNT, DPI, EDFA, FIBER, GUARD, TX, payload_slice, payload_time, random_record
from _lesson import BLUE, GREEN, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.amplifier import edfa
from curlyoungoptic.channel import average_power, db_to_linear, linear_to_db
from curlyoungoptic.fiber import propagate_linear_fiber
from curlyoungoptic.field import field_to_power

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
LOSS_ONLY = dict(FIBER, dispersion_ps_per_nm_km=0.)
REFERENCE_HZ, SEGMENT = 12.5e9, 4096


# 1. 光纤损耗与场增益
def compensate(root, tx):
    fs = tx["simulation_rate"]
    sent = tx["field"][payload_slice(tx)]
    attenuated = propagate_linear_fiber(sent, fs, **LOSS_ONLY)
    ideal = edfa(attenuated, sample_rate=fs, **dict(EDFA, noise_figure_db=None))
    noisy = edfa(attenuated, sample_rate=fs, **EDFA)
    powers = {name: average_power(wave) for name, wave in
              (("tx", sent), ("fiber", attenuated), ("ideal", ideal), ("with_ase", noisy))}
    table(root, "power", "stage,mean_w", powers.items())
    gain = linear_to_db(powers["ideal"] / powers["fiber"])
    return attenuated, ideal, noisy, dict(power_w=powers, measured_gain_db=gain,
                                         max_field_error_sqrt_w=np.max(np.abs(ideal-sent)))


# 2. 关断信号测量 ASE
def measure_ase(root, fs, count):
    gain = db_to_linear(EDFA["gain_db"])
    nsp = (gain * db_to_linear(EDFA["noise_figure_db"]) - 1) / (2 * (gain - 1))
    density = (gain - 1) * nsp * constants.h * EDFA["carrier_frequency"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.3), sharex=True, sharey=True, layout="constrained")
    rows = []
    for i, (rate, size) in enumerate(((fs, count), (fs/2, count//2))):
        settings = dict(EDFA, seed=EDFA["seed"]+i)
        noise = edfa(np.zeros(size), sample_rate=rate, **settings)
        if i == 0:
            # 与带信号的放大使用同一随机实现，第三节可逐点分离拍频项。
            paired = noise
        f, psd = signal.welch(noise, rate, window="boxcar", nperseg=SEGMENT,
                              noverlap=0, detrend=False, return_onesided=False)
        band = (f >= -REFERENCE_HZ/2) & (f < REFERENCE_HZ/2)
        measured = psd[band].sum() * (rate/SEGMENT)
        rows.append([rate, size, density*rate, average_power(noise), density*REFERENCE_HZ,
                     measured, average_power(noise.real), average_power(noise.imag)])
        ax = axes[i]
        ax.axvspan(-REFERENCE_HZ/2e9, REFERENCE_HZ/2e9, color=GREEN, alpha=.2,
                   label=label("参考带宽", "Reference band"))
        ax.plot(np.fft.fftshift(f)/1e9, np.fft.fftshift(psd)*1e18, lw=.75, color=BLUE)
        ax.axhline(density*1e18, ls="--", color=RED, label=label("理论谱密度", "Expected PSD"))
        ax.set(title=f"{rate/1e9:g} GSa/s", ylabel=label("双边谱密度", "PSD")+" (aW/Hz)",
               xlim=(-fs/2e9, fs/2e9), ylim=(0, density*1.85e18))
    axes[0].legend(ncol=2, loc="upper right")
    axes[-1].set_xlabel(label("相对载波频率", "Frequency offset")+" (GHz)")
    save(root, fig, "01_ase", DPI)
    table(root, "ase", "fs_hz,samples,expected_full_w,full_w,expected_ref_w,ref_w,i_w,q_w", rows)
    return paired, rows, density


# 3. 信号光功率、总功率与光信噪比
def compare(root, tx, attenuated, ideal, noisy, noise):
    signal_w = field_to_power(ideal)
    total_w = field_to_power(noisy)
    cross_w = 2 * (ideal.conj() * noise).real
    difference = total_w - signal_w
    ase_w = field_to_power(noise)
    residual = difference - ase_w - cross_w
    n = 6 * TX.simulation_sps
    t = payload_time(tx, payload_slice(tx).start + np.arange(n))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, layout="constrained")
    top.plot(t, total_w[:n]*1e3, color=BLUE, lw=1, label=label("含 ASE", "With ASE"))
    top.plot(t, signal_w[:n]*1e3, color=RED, label=label("理想放大", "Ideal gain"))
    top.plot(t, field_to_power(attenuated[:n])*1e3, color=GREEN, label=label("仅损耗", "Loss only"))
    top.set(ylabel=label("光功率", "Power")+" (mW)", xlim=(t[0], t[-1]))
    bottom.plot(t, difference[:n]*1e6, color=BLUE, lw=1, label=label("总功率减信号功率", "Total minus signal"))
    bottom.plot(t, ase_w[:n]*1e6, color=RED, lw=1.4, label=label("ASE 自身功率", "ASE power"))
    bottom.set(xlabel=label("符号序号", "Symbol index"), ylabel=label("功率", "Power")+" (µW)")
    for ax in (top, bottom):
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18))
    save(root, fig, "02_power", DPI)
    return dict(cross_mean_w=cross_w.mean(), cross_rms_w=np.sqrt(average_power(cross_w)),
                max_balance_error_w=np.max(np.abs(residual)))


def main(root=RESULT):
    _, _, tx = random_record()
    fs = tx["simulation_rate"]
    prepare(root, dict(CONFIG, data=COUNT, guard=GUARD, fiber=LOSS_ONLY, edfa=EDFA,
                       polarizations=1, reference_hz=REFERENCE_HZ, sample_rates_hz=[fs, fs/2],
                       noise_seeds=[EDFA["seed"], EDFA["seed"]+1], segment=SEGMENT,
                       window="boxcar", overlap=0, detrend=False))
    attenuated, ideal, noisy, summary = compensate(root, tx)
    with plt.rc_context(STYLE):
        noise, rows, density = measure_ase(root, fs, ideal.size)
        summary.update(compare(root, tx, attenuated, ideal, noisy, noise))
    power = summary["power_w"]["ideal"]
    summary.update(ase_psd_w_hz=density, ase_w=rows[0][3], reference_ase_w=rows[0][5],
                   osnr_db=linear_to_db(power / rows[0][5]),
                   expected_osnr_db=linear_to_db(power / (density * REFERENCE_HZ)))
    finish(root, summary, [
        f"Power (W): {summary['power_w']}, gain {summary['measured_gain_db']:.6f} dB",
        *(f"{rate/1e9:g} GSa/s: ASE {full*1e6:.6f} uW, reference {ref*1e9:.6f} nW"
          for rate, _, _, full, _, ref, *_ in rows),
        f"Single-polarization OSNR at {REFERENCE_HZ/1e9:g} GHz: {summary['osnr_db']:.4f} dB"])


if __name__ == "__main__":
    main()
    plt.show()
