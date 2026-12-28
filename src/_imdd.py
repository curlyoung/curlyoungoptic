"""4-PAM 强度调制实验的工作点、组帧和有效区间统计。各课可独立运行。"""

from dataclasses import asdict, dataclass
from math import fsum

import numpy as np
from scipy import signal

from _optical import DriveConfig, drive_per_unit, launch
from curlyoungoptic._validation import _as_finite_scalar, _symbol_rates
from curlyoungoptic.baseband import symbol_coordinates
from curlyoungoptic.field import field_to_power, power_to_field
from curlyoungoptic.filter import filter_coefficients
from curlyoungoptic.modulation import calibrate_levels, detect_symbols, gray_mapping, modulate_gray
from curlyoungoptic.optical_modulator import mzm
from curlyoungoptic.performance import error_rates
from curlyoungoptic.receiver import direct_receiver
from curlyoungoptic.source import bits_to_ints, generate_bits, ints_to_bits
from curlyoungoptic.synchronization import align_sequences, synchronize_sequences
from curlyoungoptic.transmitter import intensity_transmitter


@dataclass(frozen=True)
class TransmitterConfig(DriveConfig):
    v_pi: float = 4.
    bias: float = -2.
    amplitude: float = 4 * np.arcsin(.8) / np.pi


@dataclass(frozen=True)
class ReceiverConfig:
    """sps 为 ADC 每符号采样点数，滤波跨度以符号周期计。"""
    sps: int = 8
    span: int = 16
    rolloff: float = .25
    responsivity: float = .8
    transimpedance: float = 1000.
    shot_noise: str = "off"
    load_resistance: float | None = None
    temperature_c: float = 25.
    seed: int | None = None
    frontend_hz: float = 8e9
    frontend_span: int = 4
    adc_range: tuple = (-1., 1.)
    adc_bits: int | None = 12
    adc_hz: float | None = 15e9
    adc_span: int = 2
    adc_offset: float = 0.  # 起始时刻相对零点延后多少个符号周期
    adc_ppm: float = 0.
    adc_step: tuple[int, float] | None = None  # (ADC 样本序号, 新的速率偏差 ppm)


TX = TransmitterConfig()
CLOCK_RX = ReceiverConfig(adc_offset=.2, adc_ppm=100.)
LOOP = dict(method="standard", kp=.025, ki=2e-5, max_ppm=500.)
POINTS = gray_mapping(4, "pam")  # 按标签 00、01、10、11 寻址。
ASCENDING = np.argsort(POINTS)
SHORT = "00 01 11 10 10 10 01 00 10 00 11 01 11 10 01 00"
COUNT, GUARD, RUN, SEED, DPI = 8192, 32, 96, 20261227, 140
CONFIG = dict(tx=asdict(TX), modulation="4-PAM", bits_per_symbol=2, mapping="gray",
              points_by_label=POINTS.tolist(), normalize_constellation=False,
              pulse="rrc", seed=SEED, dpi=DPI)
CASES = dict(CONFIG, short_bits=SHORT, symbols=COUNT, guard_symbols=GUARD)
WARMUP, PREFIX, TRAIN, DATA = 6144, 64, 256, 4096
SYNC = dict(reference_start=PREFIX, min_correlation=.8, min_peak_ratio=1.2)
TRACKING = dict(LOOP, remove_dc=True, normalize=True)
FIBER = dict(length_km=50., loss_db_per_km=.2, dispersion_ps_per_nm_km=17.,
             carrier_frequency=193.1e12)
EDFA = dict(gain_db=FIBER["length_km"] * FIBER["loss_db_per_km"], noise_figure_db=4.5,
            carrier_frequency=FIBER["carrier_frequency"], seed=SEED+2)


def transmit_pam4(symbols, cfg=TX, *, stages=None):
    return launch(symbols, cfg, POINTS, intensity_transmitter, stages=stages,
                  v_pi=cfg.v_pi, bias=cfg.bias)


def receive_pam4(optical_field, cfg=ReceiverConfig(), *, symbol_rate, simulation_sps,
                    first_symbol_seconds=0., stages=None):
    """从单路入射光场（√W）生成 ADC 和匹配滤波电压（V），不需要发送数据。

    输入从 t=0 开始。first_symbol_seconds 为入射端首符号的已知时间基准，
    只影响返回的名义浮点索引 adc_start、start，不改变采样或裁剪波形。
    名义索引与 sample_rate 均不含注入的时钟误差，adc_times 只用于事后评价。
    delay_seconds 只列接收端新增时延。stages 可选记录各级模拟波形。
    """
    fs, fa = _symbol_rates(symbol_rate, cfg.sps, simulation_sps)
    origin = _as_finite_scalar(first_symbol_seconds, "首符号时刻")
    converter = dict(sample_rate=fs, simulation_rate=fa, sample_count=None,
                     start_time=cfg.adc_offset/symbol_rate, clock_ppm=cfg.adc_ppm,
                     clock_step=cfg.adc_step, voltage_range=cfg.adc_range, bits=cfg.adc_bits,
                     bandwidth=cfg.adc_hz, filter_taps=cfg.adc_span*simulation_sps+1)
    rx = direct_receiver(optical_field, adc_options=converter, bandwidth=cfg.frontend_hz,
                         taps=cfg.frontend_span*simulation_sps+1, responsivity=cfg.responsivity,
                         transimpedance=cfg.transimpedance, shot_noise=cfg.shot_noise,
                         load_resistance=cfg.load_resistance, temperature_c=cfg.temperature_c,
                         seed=cfg.seed, stages=stages)
    front_delay = rx["front_delay_seconds"]
    samples = rx["samples"]
    taps = filter_coefficients("rrc", cfg.sps, cfg.span, cfg.rolloff, normalize="energy")
    matched = signal.convolve(samples, taps[::-1].conj(), mode="full") / taps.sum()

    delay = dict(frontend=front_delay, adc=rx["filter_delay_seconds"])
    adc_start = fsum([origin, *delay.values()]) * fs
    delay["rx_rrc"] = (taps.size - 1) / (2 * fs)
    return dict(adc=samples, adc_times=rx["times"], matched=matched, sample_rate=fs, adc_start=adc_start,
                start=fsum([origin, *delay.values()]) * fs, delay_seconds=delay,
                adc_clip=rx["clipped_fraction"])


def frame(data=DATA):
    """四档等频训练块，预热、前置保护、训练、正式数据和尾部保护均按符号编址。"""
    training = np.random.default_rng(SEED).permutation(np.repeat(np.arange(4), TRAIN//4))
    bits = generate_bits(2*(WARMUP + PREFIX + TRAIN + data + GUARD), seed=SEED+1)
    labels = np.asarray(bits_to_ints(bits.reshape(-1, 2)))
    labels[WARMUP+PREFIX:WARMUP+PREFIX+TRAIN] = training
    return labels, training, POINTS[training]


def score_frame(samples, training, delay, sent):
    """训练块后紧跟正式数据。只在完整帧上判决，发送标签仅用于最后的计数。"""
    start = PREFIX + delay
    first = start + training.size
    if start < 0 or first + sent.size > samples.size:
        raise ValueError("训练块或正式数据不完整。")
    levels, thresholds = calibrate_levels(samples[start:first], training, order=len(POINTS))
    # sent 从正式数据第 0 个符号开始，对应的接收索引为 first。
    pair = align_sequences(sent, samples, first)
    detected = detect_symbols(pair["received"], levels)["labels"]
    bits = ints_to_bits(sent, 2).ravel()
    stats = error_rates(bits, ints_to_bits(detected, 2).ravel(), bits_per_symbol=2)
    return dict(status="ok", delay=delay, levels=levels, thresholds=thresholds, **stats)


def synchronized_frame(rx, clock, shift, training, reference, sent):
    """在截取的符号点中定位训练块。真实 ADC 时刻仅用于核对，不能修正定位结果。"""
    origin = WARMUP - shift
    samples = clock["symbols"][origin:]
    match = synchronize_sequences(samples, reference, remove_dc=True, **SYNC)
    info = dict(peak=match["peak_correlation"], peak_ratio=match["peak_ratio"], delay=match["delay"])
    if not match["success"]:
        return info | dict(status=match["reason"])
    start = origin + match["received_start"]
    size = training.size + sent.size
    positions = clock["symbol_positions"][start:start+size]
    if positions.size != size:
        return info | dict(status="incomplete")
    coord = symbol_coordinates(rx, rx["sample_rate"] / TX.symbol_rate, positions)
    phase = coord - (WARMUP + PREFIX + np.arange(size))
    if np.any(np.abs(phase) >= .5):
        return info | dict(status="wrong_frame" if abs(phase[0]) >= .5 else "clock_slip")
    info["timing_rms_t"] = np.sqrt(np.mean(phase[training.size:]**2))
    return info | score_frame(samples, training, match["delay"], sent)


def static_levels():
    """按驱动电压升序计算四个静态工作点，供探测器和发射机实验共用。"""
    drive = POINTS[ASCENDING] * drive_per_unit(POINTS, TX.amplitude)
    field = mzm(power_to_field(TX.power_w), drive, v_pi=TX.v_pi, bias=TX.bias)
    return drive, field_to_power(field)


def payload_time(tx, sample_indices, *, guard=GUARD):
    """模拟网格样本索引换算为以首个数据符号中心为零点的符号坐标。"""
    base = tx["timebase"]
    return (sample_indices / base["simulation_sps"]
            - base["first_symbol_seconds"] * base["symbol_rate"] - guard)


def payload_slice(tx, *, guard=GUARD, count=COUNT):
    """从首个有效符号中心前半个周期开始，排除保护段和滤波尾部。"""
    grid = tx["timebase"]["simulation_sps"]
    start = int(np.ceil((-payload_time(tx, 0, guard=guard) - .5) * grid))
    return slice(start, start + count * grid)


def short_record(*, stages=None):
    """短序列在两端分别延续边缘符号，保护区不计入数据。"""
    bits = np.fromiter(SHORT.replace(" ", ""), dtype=np.uint8)
    symbols = modulate_gray(bits, 4, "pam")
    guarded = np.pad(symbols, GUARD, mode="edge")
    return bits, symbols, transmit_pam4(guarded, TX, stages=stages)


def random_record(*, stages=None):
    """随机保护段和数据一起生成。返回有效比特、有效符号和完整发射记录。"""
    bits = generate_bits(2 * (COUNT + 2 * GUARD), seed=SEED)
    symbols = modulate_gray(bits, 4, "pam")
    tx = transmit_pam4(symbols, TX, stages=stages)
    return bits[2*GUARD:-2*GUARD], symbols[GUARD:-GUARD], tx
