from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _baseband import device_link, device_waveform, reference_coordinates
from _lesson import BLUE, GREEN, RED, STYLE, figure, label, panels, report, start, table
from curlyoungoptic.modulation import demodulate_gray, qpsk
from curlyoungoptic.performance import evm_rms
from curlyoungoptic.timing import (PIController, lagrange4, recover_clock, timing_error,
                                  timing_metrics, track_clock)

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
N, SEED, SPS, TAIL, SPAN = 12288, 10, 8, 4096, 16
TOLERANCE, HOLD = .06, 64
CASES = [(0.2, 0), (0, -100), (0, 100), (.2, -100), (.2, 100)]
GAINS = [(.001, 1e-6), (.035, 8e-5)]


# 1. 两路误差为什么能相加
def detector(root, wave, first):
    # 100 个连续的名义符号区间，每段在起点、中点、终点读数。
    k = np.arange(100)
    p = first+SPS*(k+np.array([[0], [.5], [1]]))
    triples = lagrange4(wave, p)
    e = timing_error(triples)
    i, q = timing_error(triples.real), timing_error(triples.imag)
    rotated = timing_error(triples*np.exp(.73j))
    table(root, "detector", "k,first,mid,last,early_i,early_q,mid_i,mid_q,late_i,late_q,i,q,total,rotated",
          zip(k, *p, *(v for z in triples for v in (z.real, z.imag)), i, q, e, rotated))
    fig, ax = panels(width=11, height=3.8)
    shown = k[:12]
    ax[0].bar(shown-.19, i[shown], .38, color=BLUE, label="I")
    ax[0].bar(shown+.19, q[shown], .38, color=GREEN, label="Q")
    ax[0].plot(shown, e[shown], "o", color=RED, label=label("两路之和", "Sum"))
    ax[0].axhline(0, lw=.8, color="black")
    ax[0].set(title=label("同一间隔的两个贡献", "Components of one error"),
              xlabel=label("符号区间序号", "Interval"), xticks=shown, ylabel=label("检测值", "TED"))
    ax[0].legend(ncols=3, loc="lower center")
    ax[0].set_ylim(bottom=ax[0].get_ylim()[0]-.36)
    bounds = [np.min(e), np.max(e)]
    ax[1].plot(bounds, bounds, color=RED, ls="--", lw=1)
    ax[1].scatter(e, rotated, s=18, color=BLUE)
    ax[1].set(title=label("整体旋转 0.73 rad", "Common rotation of 0.73 rad"),
              xlabel=label("旋转前", "Before"), ylabel=label("旋转后", "After"), aspect="equal")
    figure(root, fig, "02_detector")
    return np.max(abs(e-(i+q))), np.max(abs(e-rotated))


# 2. 固定取样、单路驱动与联合定时
def observe(wave, first, x, bits, offset, ppm, mode):
    if mode == "fixed":
        p = first+SPS*np.arange(N)
    else:
        # I 路只有一半的期望能量。控制误差按相同的平均尺度比较。
        driver = wave.real*np.sqrt(2) if mode == "I" else wave
        p = track_clock(driver, SPS, start=first)["symbol_positions"][:N]
    z = lagrange4(wave, p)
    # 真实时间仅在此用于评价，去掉接收匹配滤波的 64 点固定延迟。
    q = reference_coordinates(p, first, sps=SPS, span=SPAN, offset=offset, ppm=ppm)
    err = q-np.arange(N)
    diag = timing_metrics(err, tolerance=TOLERANCE, hold=HOLD)
    recovered = demodulate_gray(z[-TAIL:], 4, "psk")
    row = (offset, ppm, mode, diag["capture"], diag["stable"], np.sqrt(np.mean(err[-TAIL:]**2)),
           np.mean(np.diff(p[-TAIL:])), evm_rms(x[-TAIL:], z[-TAIL:]),
           np.count_nonzero(recovered != bits[-2*TAIL:]))
    return err, row


# 3. 交叉检查插值方法与环路增益
def cross_check(root, wave, first, x):
    rows = []
    for kp, ki in GAINS:
        for method in ("spline", "local"):
            if method == "spline":
                state = recover_clock(wave, SPS, start=first, kp=kp, ki=ki)
            else:
                state = track_clock(wave, SPS, start=first, controller=PIController(kp, ki))
            z = state["symbols"][N-TAIL:N]
            rows.append((method, kp, ki, evm_rms(x[-TAIL:], z)))
    table(root, "gains", "interpolation,kp,ki,evm", rows)
    return rows


@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(symbols=N, seed=SEED, sps=SPS, tail=TAIL, cases=CASES, gains=GAINS,
                     rolloff=.25, span=SPAN, origin_ui=.5, link=device_link(sps=SPS),
                     controller=PIController(), tolerance_ui=TOLERANCE, hold=HOLD, rotation_rad=.73,
                     detector_intervals=100))
    x, bits = qpsk(N, SEED)
    rows = []
    fig, axes = panels(width=11, height=4)
    for ax in axes:
        ax.axhspan(-TOLERANCE, TOLERANCE, alpha=.1, color=GREEN)
    for offset, ppm in CASES:
        wave, first, _ = device_waveform(x, sps=SPS, span=SPAN, offset=offset, ppm=ppm)
        for mode, color in zip(("fixed", "I", "IQ"), (RED, GREEN, BLUE)):
            e, row = observe(wave, first, x, bits, offset, ppm, mode)
            rows.append(row)
            if (offset, ppm) == CASES[-1]:
                for ax, n in zip(axes, (1200, N)):
                    ax.plot(e[:n], lw=1.3, color=color, label=mode)
    for at, color in zip(rows[-1][3:5], (BLUE, GREEN)):
        if at is not None:
            axes[0].axvline(at, color=color, ls="--", lw=1)
    for ax, title in zip(axes, (label("捕获初期", "Acquisition"), label("整帧漂移", "Frame drift"))):
        ax.set(xlabel="k", ylabel=label("定时误差 / UI", "Error / UI"), title=title)
        ax.legend()
    figure(root, fig, "01_tracking")
    table(root, "timing", "offset_ui,ppm,driver,confirm,stable,rms_ui,period,evm,bit_errors", rows)
    a, b = detector(root, wave, first)
    gains = cross_check(root, wave, first, x)
    return report(root, sum_error=a, rotation_error=b, final_iq=rows[-1],
                  rotated_bit_errors=np.count_nonzero(demodulate_gray(1j*x, 4, "psk") != bits),
                  evm_by_gain=gains)


if __name__ == "__main__":
    main()
    plt.show()
