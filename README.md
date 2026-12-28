# curlyoungoptic V2.0

光纤通信系统仿真课程，共 21 课。先用 4-PAM 观察比特如何变成电压波形，再将同一组符号送入光链路，检验光纤损耗、放大器噪声和接收定时对判决的影响。

| 课程设计 | 课号 | 实验内容 |
|---|---|---|
| [第一阶段 · 数字基带](docs/course_design_chapter1.md) | 101–108 | 信源、噪声、调制、成形、数模与模数转换、时钟恢复、判决和性能评估 |
| [第一阶段扩展 · 单载波 QPSK](src/task109_qpsk_baseband.py) | 109–111 | 复基带波形、定时跟踪、帧同步与自动判决 |
| [第二阶段 · 强度调制与直接检测](docs/course_design_chapter2.md) | 201–210 | 光场与器件、4-PAM 收发机、同步、光纤、光放大与接收灵敏度 |

学习 IM-DD 可从 108 直接进入 201。各课独立运行，课程设计中的链接可直接打开脚本。

## 运行实验

安装 uv 后，在仓库根目录同步 Python 3.10.22 环境。以下命令分别运行两阶段的起始实验。

~~~powershell
uv sync --locked
uv run --locked python src/task101_source.py
uv run --locked python src/task201_optical_field.py
~~~

实验参数位于脚本开头。运行后在同名的 result 子目录中查看图形、指标、日志和配置，例如 [第 101 课](src/task101_source.py) 的图形写入 `result/task101_source/figures/`。

## 验证

在 PowerShell 中使用无窗口绘图模式运行测试。

~~~powershell
$env:MPLBACKEND = "Agg"
uv run --locked pytest -q
~~~
