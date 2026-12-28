"""第 210 课　系统性能评估。"""

from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _imdd import (CLOCK_RX, CONFIG, DPI, EDFA, FIBER, GUARD, POINTS, PREFIX, SEED, SYNC, TRACKING,
                   TRAIN, TX, WARMUP, receive_pam4, frame, payload_slice, score_frame,
                   synchronized_frame, transmit_pam4)
from _lesson import BLUE, GREEN, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.amplifier import edfa
from curlyoungoptic.baseband import symbol_voltages
from curlyoungoptic.channel import average_power, watts_to_dbm
from curlyoungoptic.fiber import propagate_linear_fiber
from curlyoungoptic.field import voa
from curlyoungoptic.performance import receiver_sensitivity
from curlyoungoptic.timing import recover_clock

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
RX = replace(CLOCK_RX, shot_noise="gaussian", load_resistance=50., seed=SEED+3)
COUNT, SHIFT = 32768, 17
POWERS_DBM = (-26., -23., -21., -20., -19., -18., -17.5, -17., -16.5, -16., -15.5, -15., -14., -13.)
TARGET_BER = 1e-3
PATHS = {"b2b": (BLUE, "o", "背靠背"), "fiber": (RED, "s", "光纤与 EDFA")}
MODES = {"known": "已知时序与帧位置", "auto": "自动同步"}


# 1. 探测器入射功率与有效区间
def paths(tx, valid):
    """VOA 在链路末端。信号分量和含 ASE 的总场经历相同衰减。"""
    field, fs = tx["field"], tx["simulation_rate"]
    yield "b2b", field, watts_to_dbm(average_power(field[valid]))
    fiber = propagate_linear_fiber(field, fs, **FIBER)
    signal_dbm = watts_to_dbm(average_power(fiber[valid])) + EDFA["gain_db"]
    yield "fiber", edfa(fiber, sample_rate=fs, **EDFA), signal_dbm


def sweep():
    labels, training, reference = frame(COUNT)
    first = WARMUP + PREFIX + TRAIN
    sent = labels[first:first+COUNT]
    tx = transmit_pam4(POINTS[labels], TX)
    valid = payload_slice(tx, guard=first, count=COUNT)
    for path, field, signal_dbm in paths(tx, valid):
        total_dbm = watts_to_dbm(average_power(field[valid]))
        for target in POWERS_DBM:
            loss = total_dbm - target
            incident = voa(field, attenuation_db=loss)
            measured = watts_to_dbm(average_power(incident[valid]))
            point = dict(path=path, set_dbm=target, voa_db=loss, incident_dbm=measured,
                         signal_dbm=signal_dbm-loss)
            # 两种定时方法共享同一条含噪、量化后的匹配滤波记录。
            rx = receive_pam4(incident, RX, **tx["timebase"])
            for result in evaluate(rx, training, reference, sent):
                yield point | result


# 2. 已知时序与自动同步
def evaluate(rx, training, reference, sent):
    origin = WARMUP - SHIFT
    known = symbol_voltages(rx, RX.sps, np.arange(origin, WARMUP+PREFIX+TRAIN+sent.size),
                            use_adc_times=True)
    yield dict(mode="known", **score_frame(known, training, SHIFT, sent))

    clock = recover_clock(rx["matched"], RX.sps, start=rx["start"], **TRACKING)
    yield dict(mode="auto", **synchronized_frame(rx, clock, SHIFT, training, reference, sent))


def plot_training(root, curves):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for path, (color, marker, name) in PATHS.items():
        rows = curves["auto", path]
        left.plot([r["incident_dbm"] for r in rows], [r["peak"] for r in rows],
                  marker=marker, color=color, mfc="white", label=label(name, path))
    left.axhline(SYNC["min_correlation"], ls="--", lw=1.3, color=GREEN)
    left.set(title=label("训练块定位", "Frame synchronization"),
             ylabel=label("最高相关幅度", "Peak correlation"), ylim=(0, 1.05))
    left.legend()
    rows = curves["auto", "fiber"]
    for i, color in enumerate((BLUE, GREEN, RED)):
        values = [r["thresholds"][i]*1e3 if r["status"] == "ok" else np.nan for r in rows]
        right.plot([r["incident_dbm"] for r in rows], values, color=color, marker=".",
                   label=label(("下门限", "中门限", "上门限")[i], f"Threshold {i+1}"))
    right.set(title=label("光纤链路的自动标定", "Fiber link calibration"),
              ylabel=label("判决门限", "Threshold")+" (mV)")
    right.legend()
    for ax in (left, right):
        ax.set_xlabel(label("探测器入射功率", "Incident power")+" (dBm)")
    save(root, fig, "01_training", DPI)


# 3. 误码率、接收灵敏度与传输代价
def sensitivities(curves):
    results, penalties = {}, {}
    for mode in MODES:
        results[mode] = {}
        for path in PATHS:
            rows = curves[mode, path]
            results[mode][path] = receiver_sensitivity(
                [r["incident_dbm"] for r in rows], [r.get("ber") for r in rows],
                target_ber=TARGET_BER)
        b2b = results[mode]["b2b"]["sensitivity_dbm"]
        fiber = results[mode]["fiber"]["sensitivity_dbm"]
        penalties[mode] = None if b2b is None or fiber is None else fiber - b2b
    return results, penalties


def plot_rates(root, curves, results):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, sharey=True, layout="constrained")
    for j, (mode, title) in enumerate(MODES.items()):
        axes[0, j].set_title(label(title, mode))
        axes[0, j].axhline(TARGET_BER, color=GREEN, lw=1.3, ls="--")
        for path, (color, marker, name) in PATHS.items():
            rows = curves[mode, path]
            for ax, key in zip(axes[:, j], ("ber", "ser")):
                y = [r.get(key) or np.nan for r in rows]  # 零错误及拒绝定位都不放到对数轴上。
                ax.semilogy([r["incident_dbm"] for r in rows], y, marker=marker, ms=5,
                            mfc="white", color=color, label=label(name, path))
            p = results[mode][path]["sensitivity_dbm"]
            if p is not None:
                axes[0, j].scatter(p, TARGET_BER, marker=marker, color=color, s=45, zorder=4)
        axes[0, j].legend()
        axes[1, j].set_xlabel(label("探测器入射功率", "Incident power")+" (dBm)")
    axes[0, 0].set_ylabel("BER")
    axes[1, 0].set_ylabel("SER")
    save(root, fig, "02_rates", DPI)


def main(root=RESULT):
    prepare(root, dict(CONFIG, rx=asdict(RX), fiber=FIBER, edfa=EDFA, polarizations=1,
                       loop=TRACKING, sync=dict(SYNC, remove_dc=True), shift=SHIFT,
                       training_seed=SEED, data_seed=SEED+1, warmup=WARMUP, prefix=PREFIX,
                       training=TRAIN, data=COUNT, guard=GUARD, incident_dbm=POWERS_DBM,
                       target_ber=TARGET_BER, paths=list(PATHS), modes=list(MODES),
                       measurement="payload_total", interpolation="log10_ber_vs_dbm"))
    rows = list(sweep())
    columns = ("path,mode,set_dbm,voa_db,incident_dbm,signal_dbm,status,delay,peak,peak_ratio,"
               "timing_rms_t,symbol_count,symbol_errors,ser,bit_count,bit_errors,ber")
    table(root, "sweep", columns, ([r.get(k) for k in columns.split(",")] for r in rows))
    table(root, "training", "path,mode,incident_dbm,v00,v01,v10,v11,lower_v,middle_v,upper_v",
          ([r["path"], r["mode"], r["incident_dbm"], *r["levels"], *r["thresholds"]]
           for r in rows if r["status"] == "ok"))
    curves = {(m, p): [r for r in rows if r["mode"] == m and r["path"] == p]
              for m in MODES for p in PATHS}
    results, penalties = sensitivities(curves)
    with plt.rc_context(STYLE):
        plot_training(root, curves)
        plot_rates(root, curves, results)
    failures = [[r["path"], r["mode"], r["incident_dbm"], r["status"]]
                for r in rows if r["status"] != "ok"]
    finish(root, dict(target_ber=TARGET_BER, sensitivity=results, penalty_db=penalties,
                      failures=failures, symbols_per_valid_frame=COUNT, bits_per_valid_frame=2*COUNT), [
        f"Target BER {TARGET_BER:g}, {len(rows)-len(failures)}/{len(rows)} valid records",
        *(f"{mode}: {values}, penalty (dB) {penalties[mode]}" for mode, values in results.items()),
        f"Rejected: {failures}"])


if __name__ == "__main__":
    main()
    plt.show()
