"""第 208 课　线性光纤。"""

from dataclasses import asdict
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _imdd import (POINTS, CONFIG, DPI, FIBER, GUARD, ReceiverConfig, SEED, TX, receive_pam4,
                   payload_slice, payload_time, transmit_pam4)
from _lesson import BLUE, GREEN, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.baseband import eye_samples, symbol_voltages
from curlyoungoptic.channel import average_power
from curlyoungoptic.fiber import propagate_linear_fiber
from curlyoungoptic.field import field_to_power
from curlyoungoptic.modulation import modulate_gray
from curlyoungoptic.performance import eye_heights
from curlyoungoptic.source import generate_bits

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
RX = ReceiverConfig()
COUNT, EYES = 4096, 192
PANELS = {"direct": (0, BLUE, "背靠背"), "loss": (1, GREEN, "仅损耗"), "dispersion": (2, RED, "仅色散")}


# 1. 直连、零长度与纯损耗
propagate = partial(propagate_linear_fiber, sample_rate=TX.symbol_rate * TX.simulation_sps,
                    **FIBER)


def compare_paths(tx):
    field = tx["field"]
    zero = propagate(field, length_km=0.)
    attenuated = propagate(field, dispersion_ps_per_nm_km=0.)
    return dict(direct=field, zero=zero, loss=attenuated)


# 2. 色散与探测前反向补偿
def measure(root, tx, payload, paths):
    field = tx["field"]
    paths["dispersion"] = propagate(field, loss_db_per_km=0.)
    paths["compensated"] = propagate(paths["dispersion"], loss_db_per_km=0.,
                                     dispersion_ps_per_nm_km=-FIBER["dispersion_ps_per_nm_km"])
    valid = payload_slice(tx, count=COUNT)
    k = GUARD + np.arange(COUNT)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), layout="constrained")
    rows = []
    direct = receive_pam4(field, RX, **tx["timebase"])
    for name, wave in paths.items():
        rx = direct if name == "direct" else receive_pam4(wave, RX, **tx["timebase"])
        if name == "zero":
            for key in ("adc", "matched", "adc_start", "start", "delay_seconds"):
                np.testing.assert_array_equal(direct[key], rx[key])
        if name in PANELS:
            volts, offsets, eye = eye_samples(rx, RX.sps, k, EYES, steps=32)
        else:
            volts = symbol_voltages(rx, RX.sps, k)
        if name == "dispersion":
            dispersed_volts = volts
        eyes = eye_heights(payload, volts, points=POINTS)
        diff = np.max(np.abs(wave - field))
        rows.append([name, average_power(wave)*1e3, average_power(wave[valid])*1e3,
                     diff, *eyes, rx["adc"].size, rx["matched"].size, rx["start"]])
        if name not in PANELS:
            continue
        col, color, title = PANELS[name]
        top, bottom = axes[:, col]
        segment = wave[valid][:16*TX.simulation_sps]
        t = payload_time(tx, valid.start + np.arange(segment.size))
        top.plot(t, field_to_power(segment)*1e3, color=color, lw=1.5)
        top.set(title=label(title, name),
                xlabel=label("符号序号", "Symbol index"), ylim=(0, None))
        bottom.plot(offsets, eye, color=color, lw=.65, alpha=.18)
        bottom.axvline(0, color="0.3", lw=.8, ls="--")
        bottom.set(xlabel=label("相对取样时刻", "Relative time")+" (T)", xlim=(-1, 1))
    axes[0, 0].set_ylabel(label("入射功率", "Incident power")+" (mW)")
    axes[1, 0].set_ylabel(label("匹配电压", "Matched voltage")+" (V)")
    save(root, fig, "01_fiber", DPI)
    table(root, "paths", "path,record_mw,payload_mw,max_field_change_sqrt_w,"
          "lower_eye_v,middle_eye_v,upper_eye_v,adc_n,matched_n,start", rows)
    return rows, paths["dispersion"][valid], dispersed_volts


# 3. 周期边界与保护区
def compare_guards(root, symbols, field, volts):
    # 两次发送的有效数据和紧邻数据的 32 个保护符号完全相同。
    tx = transmit_pam4(symbols, TX)
    wave = propagate(tx["field"], loss_db_per_km=0.)
    rx = receive_pam4(wave, RX, **tx["timebase"])
    delta_v = symbol_voltages(rx, RX.sps, 2*GUARD + np.arange(COUNT)) - volts
    delta_field = wave[payload_slice(tx, guard=2*GUARD, count=COUNT)] - field
    table(root, "guards", "k,delta_v", enumerate(delta_v))
    return dict(max_field_sqrt_w=np.max(np.abs(delta_field)),
                rms_field_sqrt_w=np.sqrt(average_power(delta_field)),
                max_voltage_v=np.max(np.abs(delta_v)), rms_voltage_v=np.sqrt(average_power(delta_v)))


def main(root=RESULT):
    prepare(root, dict(CONFIG, rx=asdict(RX), count=COUNT, guards=[GUARD, 2*GUARD],
                       length_km=FIBER["length_km"], loss_db_km=FIBER["loss_db_per_km"],
                       dispersion_ps_nm_km=FIBER["dispersion_ps_per_nm_km"],
                       carrier_hz=FIBER["carrier_frequency"], eye_symbols=EYES))
    bits = generate_bits(2*(COUNT + 4*GUARD), seed=SEED)
    symbols = modulate_gray(bits, 4, "pam")
    tx = transmit_pam4(symbols[GUARD:-GUARD], TX)
    paths = compare_paths(tx)
    with plt.rc_context(STYLE):
        rows, field, volts = measure(root, tx, symbols[2*GUARD:-2*GUARD], paths)
    guards = compare_guards(root, symbols, field, volts)
    finish(root, dict(record_power_ratios={r[0]: r[1]/rows[0][1] for r in rows},
                      eye_heights_v={r[0]: r[4:7] for r in rows},
                      compensation_error_sqrt_w=rows[-1][3], guards=guards), [
        *(f"{name}: record {p:.8f} mW, payload {pv:.8f} mW, field diff {d:.5g}, eyes {a:.6f}, {b:.6f}, {c:.6f} V"
          for name, p, pv, d, a, b, c, *_ in rows),
        f"Guard comparison: {guards}"])


if __name__ == "__main__":
    main()
    plt.show()
