"""第 205 课　直接检测接收机。"""

from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _imdd import (ASCENDING, CASES, DPI, GUARD, POINTS, ReceiverConfig, RUN, TX, receive_pam4,
                   payload_slice, random_record, short_record, transmit_pam4)
from _lesson import BLUE, GREEN, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.baseband import eye_samples, symbol_voltages
from curlyoungoptic.field import field_to_power
from curlyoungoptic.modulation import calibrate_levels, detect_symbols
from curlyoungoptic.performance import error_rates, eye_heights
from curlyoungoptic.source import ints_to_bits

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
RX = ReceiverConfig()
EYES = 256


# 1. 直接检测与已知符号时刻
def plot_samples(ax, record, values):
    for key, origin, color in (("adc", "adc_start", BLUE), ("matched", "start", GREEN)):
        wave = record[key]
        t = (np.arange(wave.size) - record[origin]) / RX.sps - GUARD
        ax.plot(t, wave, color=color, lw=1.5, label="ADC" if key == "adc" else "RRC")
    ax.scatter(np.arange(values.size), values, color=RED, s=18, zorder=3)
    ax.set(ylabel=label("电压", "Voltage")+" (V)", xlim=(-.5, values.size-.5), ylim=(-.08, 1.1),
           xlabel=label("符号序号", "Symbol index"), xticks=np.arange(values.size))
    ax.legend(ncol=2, loc="upper right")


# 2. 独立标定与判决门限
def calibration():
    training = np.repeat(ASCENDING, RUN)
    tx = transmit_pam4(POINTS[training], TX)
    record = receive_pam4(tx["field"], RX, **tx["timebase"])
    k = np.arange(training.size)
    selected = k[(k % RUN >= RUN//4) & (k % RUN < 3*RUN//4)]
    volts = symbol_voltages(record, RX.sps, selected)
    return calibrate_levels(volts, training[selected], order=len(POINTS))


# 3. 眼图、标签与比特恢复
def plot_eye(ax, offsets, wave, thresholds):
    ax.plot(offsets, wave, color=BLUE, lw=.65, alpha=.16)
    ax.axvline(0, color=GREEN, lw=1)
    ax.set(xlim=(-1, 1), ylim=(-.08, .9), xlabel=label("相对符号中心的时间", "Relative time")+" (T)")
    for threshold in thresholds:
        ax.axhline(threshold, color=RED, ls="--", lw=1.3)


def main(root=RESULT):
    prepare(root, dict(CASES, rx=asdict(RX), path="back_to_back", timing="known",
                       calibration="central half", symbols_per_level=RUN,
                       eye_symbols=EYES, decision="nearest"))
    levels, thresholds = calibration()
    table(root, "levels", "label,bits,symbol,voltage_v",
          [(k, f"{k:02b}", POINTS[k], levels[k]) for k in np.argsort(levels)])
    with plt.rc_context(STYLE):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.3), layout="constrained")
        data, symbols, tx = short_record()
        record = receive_pam4(tx["field"], RX, **tx["timebase"])
        volts = symbol_voltages(record, RX.sps, GUARD + np.arange(symbols.size))
        labels = detect_symbols(volts, levels)["labels"]
        plot_samples(top, record, volts)
        table(root, "short", "k,sent,measured_v,label,received",
              [(n, f"{a}{b}", v, index, f"{index:02b}")
               for n, ((a, b), v, index) in enumerate(zip(data.reshape(-1, 2), volts, labels))])

        data, symbols, tx = random_record()
        record = receive_pam4(tx["field"], RX, **tx["timebase"])
        volts, offsets, eye = eye_samples(record, RX.sps, GUARD + np.arange(symbols.size), EYES, steps=32)
        labels = detect_symbols(volts, levels)["labels"]
        plot_eye(bottom, offsets, eye, thresholds)
        bottom.set_ylabel(label("匹配滤波电压", "Matched voltage")+" (V)")
        save(root, fig, "01_receiver", DPI)

    bits = ints_to_bits(labels, 2).ravel()
    errors = error_rates(data, bits, bits_per_symbol=2)
    errors["bit_errors_by_position"] = errors["bit_errors_by_position"].tolist()
    eyes = eye_heights(symbols, volts, points=POINTS)
    summary = dict(levels_by_label_v=levels.tolist(), thresholds_v=thresholds.tolist(),
                   eye_heights_v=eyes.tolist(), adc_start=record["adc_start"],
                   matched_start=record["start"],
                   delays_s=tx["delay_seconds"] | record["delay_seconds"],
                   incident_mw=field_to_power(tx["field"][payload_slice(tx)]).mean()*1e3,
                   adc_clip=record["adc_clip"], **errors)
    finish(root, summary, [
        f"4-PAM: thresholds {thresholds} V, eyes {eyes} V",
        f"Bit errors {errors['bit_errors']}/{errors['bit_count']}, "
        f"symbol errors {errors['symbol_errors']}/{errors['symbol_count']}"])


if __name__ == "__main__":
    main()
    plt.show()
