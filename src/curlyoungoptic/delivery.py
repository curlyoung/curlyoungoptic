"""同一时间区间内按发送数、判决数、错误数和能量汇总。只在评价端调用。"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .modulation import gray_mapping
from .source import bits_to_ints
from .performance import error_rates


@dataclass(frozen=True)
class Delivery:
    sent: int
    decided: int = 0
    errors: int = 0
    symbol_errors: int = 0
    error_energy: float = 0.
    reference_energy: float = 0.
    frames: int = 1
    rejected: int = 0
    misplaced: int = 0
    intact_bits: int = 0
    decided_symbols: int = 0

    def __add__(self, other):
        return Delivery(**{name: value+getattr(other, name) for name, value in vars(self).items()})

    @property
    def ber(self):
        return self.errors/self.decided if self.decided else None

    @property
    def ser(self):
        return self.symbol_errors/self.decided_symbols if self.decided_symbols else None

    @property
    def evm(self):
        return (self.error_energy/self.reference_energy)**.5 if self.reference_energy else None

    @property
    def missing(self):
        return self.sent-self.decided

    @property
    def accepted(self):
        return self.frames-self.rejected-self.misplaced

    def status(self, result):
        """保留接收机的拒收原因。只有评价端能识别成功捕获后的误定位。"""
        if self.frames != 1:
            raise ValueError("接收状态须逐帧报告。")
        if self.rejected:
            return result.get("reason") or "rejected"
        return "wrong_start" if self.misplaced else "accepted"

    def rates(self, seconds):
        """同一发送时长内，已判决、判对、完整无错分支帧的三种 bit/s。"""
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("发送时长须有限且为正。")
        return self.decided/seconds, (self.decided-self.errors)/seconds, self.intact_bits/seconds

    def metrics(self):
        return dict(sent=self.sent, decided=self.decided, errors=self.errors, missing=self.missing,
                    ber=self.ber, ser=self.ser, evm=self.evm, frames=self.frames,
                    rejected=self.rejected, misplaced=self.misplaced, intact_bits=self.intact_bits)


def score(bits, result, *, constellation=None, aligned=True):
    """只按恢复的位置核对，不搜索正式数据。判决位只包含 valid 标出的符号。"""
    sent = len(bits)
    if not result["success"]:
        return Delivery(sent, rejected=1)
    if not aligned:
        return Delivery(sent, misplaced=1)
    z = np.asarray(result["symbols"]).ravel()
    points = gray_mapping(4, "psk", normalize=True) if constellation is None else np.asarray(constellation)
    width = len(points).bit_length()-1
    if width < 1 or 2**width != len(points) or sent != width*len(z):
        raise ValueError("发送与接收数据长度不对应。")
    valid = np.asarray(result.get("valid", np.ones(len(z), bool))).ravel()
    if valid.dtype != bool or valid.shape != z.shape:
        raise ValueError("有效频点或符号掩码不对应。")
    if not valid.any():
        return Delivery(sent)
    tx = np.asarray(bits).reshape(-1, width)[valid].ravel()
    counts = error_rates(tx, result["bits"], bits_per_symbol=width)
    d = points[bits_to_ints(tx.reshape(-1, width))]
    e = z[valid]-d
    errors = counts["bit_errors"]
    return Delivery(sent, len(tx), errors, counts["symbol_errors"], np.vdot(e, e).real.item(),
                    np.vdot(d, d).real.item(), intact_bits=sent if not errors and valid.all() else 0,
                    decided_symbols=len(d))


score_qpsk = score


def papr_db(samples, axis=None):
    """同一观察区内的复包络峰均功率比。"""
    p = np.abs(samples)**2
    mean = p.mean(axis=axis)
    if not np.all(mean > 0):
        raise ValueError("无能量记录无法测峰均比。")
    return 10*np.log10(p.max(axis=axis)/mean)


def power_spectrum(samples, sample_rate):
    """未移位双边 Welch 谱。时间沿第 0 轴，多列正交分量按功率相加。"""
    x = np.asarray(samples)
    if x.ndim not in (1, 2) or not x.size:
        raise ValueError("功率谱需要非空时间序列或时间与分量组成的矩阵。")
    f, p = signal.welch(x, sample_rate, nperseg=min(4096, len(x)), axis=0,
                        detrend=False, return_onesided=False)
    return f, p if x.ndim == 1 else p.sum(axis=1)


def occupied_band(frequencies, psd, fraction=.99):
    """从未移位双边谱中找包含目标功率的最窄连续区间，不跨奈奎斯特边界回绕。"""
    if not 0 < fraction <= 1:
        raise ValueError("功率比例须在 (0, 1]。")
    f, p = np.fft.fftshift(frequencies), np.fft.fftshift(psd)
    if f.ndim != 1 or len(f) < 2 or p.shape != f.shape or np.any(p < 0):
        raise ValueError("频率与非负功率谱须为对应的一维数组。")
    c = np.r_[0., np.cumsum(p)]
    if c[-1] <= 0:
        raise ValueError("零功率无法定义占用频带。")
    ends = np.searchsorted(c, c[:-1]+fraction*c[-1])
    starts = np.flatnonzero(ends <= len(p))
    i = starts[np.argmin(ends[starts]-starts)]
    df = f[1]-f[0]
    return f[i]-df/2, f[ends[i]-1]+df/2
