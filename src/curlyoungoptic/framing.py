"""公开帧格式。帧头、按标签排列的星座和周期导频不含正式载荷。"""

from dataclasses import dataclass, field

import numpy as np

from ._validation import _as_finite_array, _constellation


def _legacy_points():
    # 只读含完整星座的回放文件无需导入调制或光学模块。
    from .modulation import gray_mapping
    return gray_mapping(4, "psk", normalize=True)


@dataclass(frozen=True)
class Frame:
    """每隔 interval 个数据符号插入一个公共导频。无导频时同时省略间隔和序列。"""
    header: np.ndarray
    payload_length: int
    interval: int | None = None
    constellation: np.ndarray = field(kw_only=True, default_factory=_legacy_points)
    pilot_cycle: tuple = field(default=(), kw_only=True)

    def __post_init__(self):
        h = _as_finite_array(self.header, "训练序列", dtype=complex, dimensions=(1, 2)).copy()
        if h.ndim == 1 and (len(h) < 2 or np.any(h == 0)):
            raise ValueError("训练须有至少两个非零符号。")
        if h.ndim == 2 and h.shape[1] != 2:
            raise ValueError("训练序列应为一列或两个偏振。")
        for v in (self.payload_length, self.period):
            if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 1:
                raise ValueError("载荷长度与导频间隔须为正整数。")
        points = _constellation(self.constellation).copy()
        if points.size & (points.size-1):
            raise ValueError("按标签恢复比特需要二次幂个星座点。")
        pilots = _as_finite_array(self.pilot_cycle, "导频", dtype=complex, dimensions=(1,),
                                  nonempty=False)
        if (self.interval is None) != (pilots.size == 0) or np.any(pilots == 0):
            raise ValueError("导频间隔与非零导频序列须同时提供。")
        h.flags.writeable = points.flags.writeable = False
        object.__setattr__(self, "header", h)
        object.__setattr__(self, "constellation", points)
        object.__setattr__(self, "pilot_cycle", tuple(pilots))

    # 保留早期基带帧的只读字段名。
    training = property(lambda self: self.header)
    count = property(lambda self: self.payload_length)

    def decide(self, symbols):
        """按发送标签恢复比特。双偏振逐时刻先 X 后 Y。"""
        from .modulation import detect_symbols
        from .source import ints_to_bits
        labels = detect_symbols(np.asarray(symbols).ravel(), self.constellation)["labels"]
        return ints_to_bits(labels, self.constellation.size.bit_length()-1).ravel()

    @property
    def period(self):
        return self.payload_length+1 if self.interval is None else self.interval

    @property
    def size(self):
        return len(self.header)+self.payload_length+self.payload_length//self.period

    @property
    def data(self):
        k = np.arange(self.payload_length)
        return len(self.header)+k+k//self.period

    @property
    def pilots(self):
        positions = range(len(self.header)+self.period, self.size, self.period+1)
        return {k: self.pilot_cycle[i % len(self.pilot_cycle)] for i, k in enumerate(positions)}

    def encode(self, symbols):
        x = np.asarray_chkfinite(symbols, dtype=complex)
        shape = self.header.shape[1:]
        if x.shape != (self.payload_length, *shape):
            raise ValueError("载荷与帧格式的长度或偏振数不符。")
        frame = np.empty((self.size, *shape), complex)
        frame[:len(self.header)] = self.header
        frame[self.data] = x
        for k, v in self.pilots.items():
            frame[k] = v
        return frame
