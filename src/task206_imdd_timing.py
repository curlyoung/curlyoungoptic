"""第 206 课　IM-DD 时钟恢复。"""

from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

from _imdd import CLOCK_RX, CONFIG, DPI, LOOP, SEED, TX, receive_pam4, transmit_pam4
from _lesson import BLUE, GREEN, INK, RED, STYLE, finish, label, prepare, save, table
from curlyoungoptic.baseband import symbol_coordinates, symbol_voltages
from curlyoungoptic.modulation import modulate_gray
from curlyoungoptic.source import generate_bits
from curlyoungoptic.timing import recover_clock

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
COUNT, TAIL = 20480, 4096
RUN = (8192, 10240)
STEP = (9216 * CLOCK_RX.sps, -100.)
LIMIT, HOLD = .03, 512
MODES = dict(raw=dict(remove_dc=False, normalize=False),
             centered=dict(remove_dc=True, normalize=False),
             normalized=dict(remove_dc=True, normalize=True))
COLORS = dict(fixed=INK, raw=RED, centered=BLUE, normalized=GREEN)
NAMES = dict(fixed="固定取样", raw="原始电压", centered="仅去直流", normalized="去直流后归一化",
             random="随机数据", long_run="连续 +3")


# 1. 名义取样与实际时钟
def observe(rx, mode):
    k = np.arange(COUNT)
    sps = CLOCK_RX.sps
    if mode == "fixed":
        positions = rx["start"] + k * sps
        volts = symbol_voltages(rx, sps, k)
    else:
        loop = recover_clock(rx["matched"], sps, start=rx["start"], **LOOP, **MODES[mode])
        positions = loop["symbol_positions"][:COUNT]
        volts = loop["symbols"][:COUNT]
    # 真实 ADC 时间只在此处进入评价，不送给 Gardner。
    phase = symbol_coordinates(rx, sps, positions) - k
    ppm = (linregress(k[-TAIL:], positions[-TAIL:]).slope / sps - 1) * 1e6
    return phase, volts, ppm


# 2. 去直流、归一化与 Gardner 跟踪
def settling(phase):
    """最后一次越界后，至少再连续观察 HOLD 个符号。"""
    outside = np.flatnonzero(np.abs(phase) > LIMIT)
    start = int(outside[-1] + 1) if outside.size else 0
    return start if start + HOLD <= phase.size else None


def compare(root, tx, symbols):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharex=True)
    rows, traces, transitions = [], [], []
    for j, ppm in enumerate((100., -100.)):
        cfg = replace(CLOCK_RX, adc_ppm=ppm)
        rx = receive_pam4(tx["field"], cfg, **tx["timebase"])
        for mode, color in COLORS.items():
            phase, volts, estimate = observe(rx, mode)
            slips = int(np.abs(np.diff(np.floor(phase + .5))).sum())
            rows.append([ppm, mode, settling(phase), np.sqrt(np.mean(phase[-TAIL:]**2)),
                         slips, estimate, phase[-1]])
            if mode == "normalized":
                # 只在评价时按发送符号的跳变分组，比较恢复电压的端点差。
                jumps = np.abs(np.diff(symbols[-TAIL:]))
                change = np.abs(np.diff(volts[-TAIL:]))
                groups = jumps.astype(np.intp) // 2
                counts = np.bincount(groups, minlength=4)
                means = np.bincount(groups, weights=change, minlength=4) / counts
                transitions.extend((ppm, 2*i, n, mean) for i, (n, mean) in enumerate(zip(counts, means)))
            traces.extend((ppm, mode, k, phase[k], volts[k]) for k in range(0, COUNT, 32))
            axes[0, j].plot(phase, color=color, label=label(NAMES[mode], mode),
                            ls="--" if mode == "centered" else "-", lw=1.3)
            if mode != "fixed":
                axes[1, j].plot(phase, color=color, lw=1.1,
                                ls="--" if mode == "centered" else "-")
        axes[0, j].set_title(f"ADC {ppm:+g} ppm")
        axes[1, j].set(ylim=(-.12, .12), xlabel=label("符号序号", "Symbol index"))
        axes[1, j].axhspan(-LIMIT, LIMIT, color=GREEN, alpha=.09)
    axes[0, 0].legend(ncol=2)
    axes[0, 0].set_ylabel(label("取样偏差", "Timing offset")+" (T)")
    axes[1, 0].set_ylabel(label("闭环局部放大", "Loop detail")+" (T)")
    save(root, fig, "01_clock", DPI)
    table(root, "tracking", "ppm,mode,settle_symbols,tail_rms_t,slips,estimated_ppm,final_t", rows)
    table(root, "transitions", "ppm,jump,count,mean_abs_voltage_change_v", transitions)
    table(root, "samples", "ppm,mode,k,phase_t,voltage_v", traces)
    return rows


# 3. 连续相同符号中的速率阶跃
def step_response(root, symbols, random_tx):
    cfg = replace(CLOCK_RX, adc_step=STEP)
    run = symbols.copy()
    run[slice(*RUN)] = 3
    run[RUN[0]-1] = run[RUN[1]] = -3
    run_tx = transmit_pam4(run, TX)
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    rows = []
    for name, tx, color in (("random", random_tx, BLUE), ("long_run", run_tx, RED)):
        rx = receive_pam4(tx["field"], cfg, **tx["timebase"])
        phase, _, estimate = observe(rx, "normalized")
        switch = symbol_coordinates(rx, cfg.sps, STEP[0] + rx["start"] - rx["adc_start"])
        rows.append([name, switch, phase[RUN[1]], settling(phase[RUN[1]:]), estimate])
        ax.plot(phase, color=color, lw=1.2, label=label(NAMES[name], name))
    ax.axvspan(*RUN, color=INK, alpha=.07)
    ax.axvline(switch, color=INK, ls="--", lw=1.2, label=label("时钟阶跃", "Rate step"))
    ax.set(xlim=(RUN[0]-1024, COUNT), xlabel=label("符号序号", "Symbol index"),
           ylabel=label("取样偏差", "Timing offset")+" (T)")
    ax.legend(ncol=3)
    save(root, fig, "02_step", DPI)
    table(root, "step", "input,step_symbol,phase_at_return_t,recovery_symbols,tail_ppm", rows)
    return rows


def main(root=RESULT):
    prepare(root, dict(CONFIG, rx=asdict(CLOCK_RX), loop=LOOP, ppm=[100., -100.],
                       modes=MODES, symbols=COUNT, tail=TAIL, run=RUN,
                       run_symbol=3, boundary_symbol=-3,
                       adc_step=STEP, tolerance_t=LIMIT, min_hold=HOLD))
    symbols = modulate_gray(generate_bits(2*COUNT, seed=SEED), 4, "pam")
    tx = transmit_pam4(symbols, TX)
    with plt.rc_context(STYLE):
        tracking = compare(root, tx, symbols)
        steps = step_response(root, symbols, tx)
    finish(root, dict(normalized_rms_t=[r[3] for r in tracking if r[1] == "normalized"],
                      recovery_symbols={r[0]: r[3] for r in steps}), [
        *(f"{p:+g} ppm {m}: settle {n}, RMS {r:.5g} T, slips {s}, estimate {e:.3f} ppm"
          for p, m, n, r, s, e, _ in tracking),
        *(f"{name}: phase {v:.5f} T, recovery {n} symbols" for name, _, v, n, _ in steps)])


if __name__ == "__main__":
    main()
    plt.show()
