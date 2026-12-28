"""直接检测接收机。输入为一维光场，输出为按实际采样时刻排列的 ADC 记录。"""

from .converter import adc
from .photodetector import direct_detection

__all__ = ["direct_receiver"]


def direct_receiver(optical_field, *, adc_options, stages=None, **frontend):
    """单路 PD、TIA、可选模拟限带和 ADC。输出为 ADC 原始记录，不使用符号时钟。

    adc_options 含 simulation_rate 和 sample_rate（Hz），缺省采到记录末尾。
    front_delay_seconds 与 ADC 的 filter_delay_seconds 分别记录，不裁去尾部。
    """
    voltage, delay = direct_detection(optical_field, sample_rate=adc_options["simulation_rate"],
                                      stages=stages, **frontend)
    rx = adc(voltage, stages=stages, **adc_options)
    rx.update(sample_rate=adc_options["sample_rate"], front_delay_seconds=delay)
    return rx
