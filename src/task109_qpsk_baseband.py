from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from _baseband import device_waveform
from _lesson import BLUE, RED, STYLE, constellation, figure, label, panels, report, start, table
from curlyoungoptic.baseband import symbol_voltages
from curlyoungoptic.filter import shape_rrc
from curlyoungoptic.modulation import demodulate_gray, gray_mapping, qpsk
from curlyoungoptic.performance import evm_rms

RESULT = Path(__file__).resolve().parents[1] / "result" / Path(__file__).stem
SEED, N, RS, SPS, GRID, SPAN, ALPHA = 9, 4096, 1000, 8, 64, 16, .25
SCALE = .25


# 1. 四个标签与两路电压
def labels(root):
    points = gray_mapping(4, "psk", normalize=True)
    table(root, "labels", "bits,I,Q,angle_deg",
          [(f"{i:02b}", z.real, z.imag, np.angle(z, deg=True)) for i, z in enumerate(points)])
    return points


# 2. 复数卷积与两次实数卷积
def shaping(root, x, points):
    a, h = shape_rrc(x, SPS, SPAN, ALPHA, return_taps=True)
    up = np.zeros(len(x)*SPS, complex)
    up[::SPS] = x
    b = signal.convolve(up.real, h)+1j*signal.convolve(up.imag, h)
    y = signal.convolve(a, h[::-1].conj())
    # 第一个符号的脉冲中心只收到第 0 至 8 个符号的贡献。
    center = (len(h)-1)//2
    indices = np.arange(min(len(x), center//SPS+1))
    terms = SCALE*x[indices]*h[center-SPS*indices]
    table(root, "superposition", "k,symbol_i,symbol_q,tap_index,tap,i_volts,q_volts",
          ((k, x[k].real, x[k].imag, center-SPS*k, h[center-SPS*k], z.real, z.imag)
           for k, z in zip(indices, terms)))
    fig, ax = panels(width=10, height=3.8)
    constellation(ax[0], points, label("两位比特选中一个点", "Two bits per point"))
    for k, z in enumerate(points):
        ax[0].annotate(f"{k:02b}", (z.real, z.imag), xytext=(6, 5), textcoords="offset points")
    ax[0].set(xlim=(-1.28, 1.28), ylim=(-1.28, 1.28))
    ax[0].axhline(0, color="0.7", lw=.7)
    ax[0].axvline(0, color="0.7", lw=.7)
    ax[1].bar(indices, 1e3*terms.real, color=BLUE, label=label("单个贡献", "Contribution"))
    ax[1].plot(indices, 1e3*np.cumsum(terms.real), "o-", color=RED, label=label("累计", "Sum"))
    ax[1].set(title=label("首个脉冲中心的 I 路电压", "I at the first pulse center"),
              xticks=indices, xlabel=label("贡献符号序号", "Symbol index"), ylabel="mV")
    ax[1].legend(ncols=2)
    figure(root, fig, "02_contributions")
    return a, y[len(h)-1::SPS][:len(x)], np.max(abs(a-b)), abs(terms.sum()-SCALE*a[center])


# 3. 已知时刻下的电域收发
@plt.rc_context(STYLE)
def main(root=RESULT):
    start(root, dict(seed=SEED, symbols=N, symbol_rate=RS, sps=SPS, simulation_sps=GRID,
                     span=SPAN, rolloff=ALPHA, bits=12, volts_per_unit=SCALE, origin_ui=.5, bandwidth_hz=1.5*RS,
                     filter_taps=2*GRID+1, offset=0, ppm=0, voltage_range=(-1, 1)))
    points = labels(root)
    x, b = qpsk(N, SEED)
    a, ideal, diff, residual = shaping(root, x, points)
    stages = {}
    wave, first, clip = device_waveform(x, symbol_rate=RS, sps=SPS, simulation_sps=GRID,
                                        span=SPAN, rolloff=ALPHA, volts_per_unit=SCALE, stages=stages)
    positions = first+SPS*np.arange(N)
    z = symbol_voltages(dict(matched=wave, start=first), SPS, np.arange(N))
    bits = demodulate_gray(z, 4, "psk")
    idx = np.arange(16)
    centers = (SPAN//2+idx)*SPS
    v = a[centers]*SCALE
    codes = stages["dac"]["codes"][centers]
    table(root, "updates", "k,index,target_i_v,target_q_v,code_i,code_q",
          zip(idx, centers, v.real, v.imag, *codes.T))
    table(root, "trace", "k,b0,b1,I,Q,dac_I_V,dac_Q_V,adc_index,rx_I,rx_Q,d0,d1",
          [(k, *b[2*k:2*k+2], x[k].real, x[k].imag, v[k].real, v[k].imag, positions[k],
            z[k].real, z[k].imag, *bits[2*k:2*k+2]) for k in idx])
    fig, ax = panels()
    t = np.arange(len(a))/SPS-SPAN/2
    ax[0].plot(t, SCALE*a.real, color=BLUE, label="I")
    ax[0].plot(t, SCALE*a.imag, color=RED, label="Q")
    ax[0].set(xlim=(-.5, 12), xlabel="t / T", ylabel="V",
              title=label("量化前的两路目标电压", "Target voltages before quantization"))
    ax[0].axvline(0, color="0.35", lw=1, ls="--")
    ax[0].scatter([0, 0], [v[0].real, v[0].imag], color=[BLUE, RED], zorder=4)
    ax[0].legend(ncols=2)
    constellation(ax[1], z, label("已知时刻的判决输入", "Samples at known times"), reference=points)
    figure(root, fig, "01_iq")
    return report(root, convolution_max_error=diff, first_sample=first, clip=clip,
                  first_center_volts=v[0], first_codes=codes[0], superposition_error=residual,
                  digital_errors=np.count_nonzero(demodulate_gray(ideal, 4, "psk") != b),
                  digital_evm=evm_rms(x, ideal), device_evm=evm_rms(x, z),
                  device_errors=np.count_nonzero(bits != b), bits=len(b))


if __name__ == "__main__":
    main()
    plt.show()
