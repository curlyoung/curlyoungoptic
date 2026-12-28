from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _baseband import packet, reference_coordinates
from _lesson import BLUE, RED, STYLE, constellation, figure, label, panels, report, start, table
from curlyoungoptic.delivery import score_qpsk
from curlyoungoptic.electrical import ElectricalLink
from curlyoungoptic.filter import shape_rrc
from curlyoungoptic.modulation import demodulate_gray
from curlyoungoptic.performance import evm_rms
from curlyoungoptic.single_carrier import receive_qpsk
from curlyoungoptic.synchronization import fit_gain, synchronize_sequences
from curlyoungoptic.timing import PIController

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
LINK = ElectricalLink(8000, 8, 1500, 16, .5)
COUNT, TRAINING, SEED = 4096, 512, 11
SPS, SPAN, ALPHA, START = 8, 16, .25, 5.6
FAULTS = ("missing", "duplicate", "truncated")
CASES = [(4921, .5j, 100), (5407, .8*np.exp(.6j), -100), (4594, -1., 0)]


# 1. 相关峰、幅度与旋转
def constant_gain(root):
    x, form, _ = packet(SEED, prefix=0, training=TRAINING, count=COUNT)
    h = form.training
    rows = []
    for g in (.5, 1j, -1):
        y = g*x
        peak = synchronize_sequences(y, h)
        estimate = fit_gain(y[:len(h)], h)
        for mode, z in (("raw", y), ("corrected", y/estimate)):
            d, r = x[len(h):len(h)+COUNT], z[len(h):len(h)+COUNT]
            errors = np.mean(demodulate_gray(r, 4, "psk") != demodulate_gray(d, 4, "psk"))
            rows.append((g.real, g.imag, mode, peak["peak_correlation"], evm_rms(d, r), errors))
    table(root, "gain", "real,imag,mode,peak,evm,ber", rows)


# 2. 从未知起点接收一帧
def trial(seed, prefix, g, ppm, fault=None):
    x, form, bits = packet(seed, prefix=prefix, training=TRAINING, count=COUNT, fault=fault)
    record = LINK.transmit(shape_rrc(x, SPS, SPAN, ALPHA), start=START, ppm=ppm, gain=g)
    rx = receive_qpsk(record["samples"], form, LINK.sample_rate, sps=SPS, span=SPAN,
                      rolloff=ALPHA, return_search=True)
    # 评分端按注入的实际时钟核对第一个正式符号，绝不拿载荷相关搜位置。
    aligned = False
    if rx["success"]:
        nominal = SPAN*SPS+record["delay_seconds"]*LINK.sample_rate-START
        actual = reference_coordinates(rx["positions"][0], nominal, sps=SPS, span=SPAN,
                                       offset=0, ppm=ppm)
        aligned = abs(actual-prefix-TRAINING) < .5
    return record, form, rx, score_qpsk(bits, rx, aligned=aligned)


# 3. 缺失、重复和截断的训练
@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(link=LINK, cases=CASES, seed=SEED, training=TRAINING, payload=COUNT,
                     sps=SPS, span=SPAN, rolloff=ALPHA, guard=64, adc_start=START, controller=PIController(),
                     threshold=.8, peak_ratio=1.2, faults=FAULTS))
    constant_gain(root)
    rows, searches = [], []
    fig, axes = panels()
    scan, plots = panels(2, 2, width=11, height=6, sharex=True, sharey=True)
    view = iter(plots.flat)
    normal = len(CASES)
    for j, fault in enumerate([None]*normal+list(FAULTS)):
        params = CASES[j] if fault is None else CASES[0]
        record, form, rx, score = trial(SEED+j, *params, fault)
        if fault or not j:
            search = rx["search"]
            lags, scores = search["lags"], search["scores"]
            top, second = np.argsort(scores)[-2:][::-1]
            searches.append((fault or "normal", lags[top], scores[top], lags[second],
                             scores[second], search["peak_ratio"], search["success"]))
            axis = next(view)
            axis.plot(lags, scores, lw=.65, color=BLUE)
            axis.axhline(.8, color=RED, ls="--", lw=1)
            axis.scatter(lags[[top, second]], scores[[top, second]], s=25, color=RED, zorder=3)
            heading = {None: label("正常训练", "Normal"), "missing": label("缺失", "Missing"),
                       "duplicate": label("重复", "Duplicate"), "truncated": label("截断", "Truncated")}
            axis.set(title=heading[fault], ylim=(-.03, 1.1))
        gain = rx.get("gain", 0j)
        rows.append((fault or "normal", *params, rx.get("first"), rx.get("peak"),
                     score.status(rx),
                     gain.real, gain.imag, score.decided, score.missing, score.ber, score.ser, score.evm))
        if not j:
            np.savez_compressed(root/"metrics"/"input.npz", samples=record["samples"],
                                sample_rate=record["sample_rate"], training=form.training,
                                count=form.count)
            z = rx["symbols"]
            constellation(axes[0], z*gain, label("幅度减半并旋转 90°", "Half amplitude, 90° rotation"))
            constellation(axes[1], z, label("只用训练估计复增益", "After training correction"))
            for a, value in zip(axes, (z[0]*gain, z[0])):
                a.annotate("", xy=(value.real, value.imag), xytext=(0, 0),
                           arrowprops=dict(arrowstyle="->", color=RED, lw=2))
                a.scatter(value.real, value.imag, facecolors="none", edgecolors=RED, s=120)
                a.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
    figure(root, fig, "01_calibration")
    for ax in plots[1]:
        ax.set_xlabel(label("候选训练起点 / 符号", "Candidate index"))
    for ax in plots[:, 0]:
        ax.set_ylabel(label("归一化相关幅度", "Correlation"))
    figure(root, scan, "02_search")
    table(root, "search", "case,first,highest,second,next_highest,ratio,accepted", searches)
    table(root, "frames", "case,prefix,gain,ppm,found,peak,status,g_real,g_imag,bits,missing,ber,ser,evm", rows)
    return report(root, located=sum(r[6] == "accepted" for r in rows[:normal]), normal_frames=normal,
                  decided=sum(r[9] for r in rows), rejected=[r[6] for r in rows[normal:]],
                  evm=[r[-1] for r in rows[:normal]])


if __name__ == "__main__":
    main()
    plt.show()
