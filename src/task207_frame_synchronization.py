"""第 207 课　帧同步。"""

from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _imdd import (CLOCK_RX, CONFIG, DATA, DPI, GUARD, POINTS, PREFIX, SEED, SYNC, TRACKING, TRAIN,
                   TX, WARMUP, receive_pam4, frame, synchronized_frame, transmit_pam4)
from _lesson import BLUE, GREEN, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.synchronization import synchronize_sequences
from curlyoungoptic.timing import recover_clock

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
DELAYS = (17, -13)
DC = np.sqrt(np.mean(POINTS**2))  # 各档等频，直流取训练信号的均方根。


# 1. 训练块位置与整数延迟
def training_cases(labels, ref):
    ideal = POINTS[labels]
    early, late = (ideal[WARMUP-shift:] for shift in DELAYS)
    start = PREFIX + DELAYS[0]

    missing = early.copy()
    missing[start:start+TRAIN] = 0.
    repeated = early.copy()
    repeated[start+TRAIN:start+2*TRAIN] = ref
    return [("prefix", early, False), ("crop", late, False), ("dc", early+DC, False),
             ("centered", early+DC, True), ("missing", missing, True), ("repeated", repeated, True)]


# 2. 直流偏置、训练块缺失与重复峰
def diagnostics(root, labels, ref):
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), layout="constrained", sharex=True, sharey=True)
    rows = []
    names = dict(dc="含直流", centered="逐窗去直流", missing="训练块缺失", repeated="重复训练块")
    for name, samples, center in training_cases(labels, ref):
        match = synchronize_sequences(samples, ref, **SYNC, remove_dc=center)
        rows.append([name, match["received_start"], match["delay"], match["peak_correlation"],
                     match["peak_ratio"], match["reason"] or "ok"])
        if name in names:
            ax = axes[{"dc": 0, "centered": 0, "missing": 1, "repeated": 2}[name]]
            color = GREEN if name == "centered" else BLUE
            lags, scores = match["lags"], match["scores"]
            ax.plot(lags, scores, color=color, lw=1.2, label=label(names[name], name))
            # 两条曲线在同一延迟处达到峰值，标出实测峰高以免互相遮挡。
            if name in ("dc", "centered"):
                peak = np.argmax(scores)
                xy = (lags[peak], scores[peak])
                ax.scatter(*xy, color=color, s=30, zorder=4)
                ax.annotate(f"{scores[peak]:.3f}", xy, xytext=(8, -5),
                            textcoords="offset points", color=color)
    for ax in axes:
        ax.axhline(SYNC["min_correlation"], color=RED, ls="--", lw=1)
        ax.set(ylabel=label("相关幅度", "Score"), xlim=(-PREFIX, TRAIN+128), ylim=(0, 1.08))
        ax.legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel(label("候选延迟（符号）", "Candidate delay (symbols)"))
    save(root, fig, "01_peaks", DPI)
    table(root, "peaks", "case,received_start,delay,peak,peak_ratio,status", rows)
    return rows


# 3. 时钟恢复后的帧定位与数据判决
def receive(labels, training, ref):
    tx = transmit_pam4(POINTS[labels], TX)
    rx = receive_pam4(tx["field"], CLOCK_RX, **tx["timebase"])
    clock = recover_clock(rx["matched"], CLOCK_RX.sps, **TRACKING, start=rx["start"])
    data_start = WARMUP + PREFIX + TRAIN
    sent = labels[data_start:data_start+DATA]
    keys = ("status", "delay", "peak", "bit_count", "bit_errors", "ber",
            "symbol_count", "symbol_errors", "ser")
    rows = []
    for shift in DELAYS:
        stats = synchronized_frame(rx, clock, shift, training, ref, sent)
        rows.append([shift, *(stats.get(key) for key in keys)])
    return rows


def main(root=RESULT):
    labels, training, ref = frame()
    prepare(root, dict(CONFIG, rx=asdict(CLOCK_RX), loop=TRACKING, sync=SYNC,
                       training_seed=SEED, data_seed=SEED+1, warmup=WARMUP, training=TRAIN,
                       data=DATA, guard=GUARD, shifts=DELAYS, dc=DC,
                       sync_remove_dc=True))
    with plt.rc_context(STYLE):
        peaks = diagnostics(root, labels, ref)
    rows = receive(labels, training, ref)
    table(root, "payload", "applied,status,delay,peak,bits,bit_errors,ber,symbols,symbol_errors,ser", rows)
    finish(root, dict(status={r[0]: r[-1] for r in peaks},
                      sync_failures=sum(r[1] != "ok" for r in rows),
                      delays=[r[2] for r in rows], bit_errors=[r[5] for r in rows],
                      symbol_errors=[r[8] for r in rows]), [
        *(f"{n}: {status}, peak {p:.5f}, ratio {ratio:.3f}, delay {d}"
          for n, _, d, p, ratio, status in peaks),
        *(f"ADC {shift:+d}: {status}, delay {d}, errors {err}/{count} bits, {se}/{n} symbols"
          for shift, status, d, _, count, err, _, n, se, _ in rows)])


if __name__ == "__main__":
    main()
    plt.show()
