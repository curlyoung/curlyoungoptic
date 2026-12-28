"""课程脚本共用的结果写入与绘图样式，不含通信模型。"""

import csv
from dataclasses import asdict, is_dataclass
from pathlib import Path
import json
import platform
from datetime import datetime

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib import font_manager

BLUE, RED, GREEN, INK = "#126388", "#c55428", "#187864", "#243b4c"
_FONTS = font_manager.get_font_names()
_CJK = next((font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                                "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if font in _FONTS), None)
STYLE = {
    "font.family": ["DejaVu Sans", _CJK] if _CJK else ["DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 10, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#99adb9",
    "axes.axisbelow": True, "axes.grid": True, "grid.color": "#e1e9ed",
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 9,
}


def label(chinese, english):
    return chinese if _CJK else english


def _yaml(path, values):
    # YAML 行内值使用 JSON 表示，禁止写入非有限数值。
    path.write_text("".join(f"{k}: {json.dumps(v, allow_nan=False)}\n"
                            for k, v in values.items()), encoding="utf-8")


def prepare(root, config):
    for folder in ("figures", "logs", "metrics"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    _yaml(root / "metadata.yaml", dict(
        time=datetime.now().astimezone().isoformat(), platform=platform.platform(),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        matplotlib=matplotlib.__version__, backend=matplotlib.get_backend()))
    _yaml(root / "resolvedconfig.yaml", config)


def table(root, name, header, rows):
    with (root / "metrics" / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def records_table(root, name, rows):
    """按首条记录的字段顺序写表，列名与用于计算和绘图的字段保持一致。"""
    with (root / "metrics" / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(root, fig, name, dpi):
    fig.savefig(root / "figures" / f"{name}.png", dpi=dpi)
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)


def finish(root, summary, lines):
    _yaml(root / "metrics" / "summary.yaml", summary)
    log = "\n".join(lines) + "\n"
    (root / "logs" / "run.log").write_text(log, encoding="utf-8")
    print(log, end="")


DPI = 145


def _plain(value):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, complex):
        return [value.real, value.imag]
    return value


def start(root, config):
    prepare(Path(root), _plain(dict(dpi=DPI, **config)))


def report(root, **metrics):
    values = _plain(metrics)
    finish(root, values, [f"{name} = {value}" for name, value in values.items()])
    return values


def panels(rows=1, columns=2, *, width=10, height=None, **options):
    return plt.subplots(rows, columns, figsize=(width, height or 3.75*rows),
                        layout="constrained", **options)


def constellation(ax, z, title, *, reference=None, color=BLUE):
    z = np.asarray(z).ravel()
    ax.scatter(z.real, z.imag, s=24 if z.size <= 64 else 4, color=color,
               alpha=1 if z.size <= 64 else .42, linewidths=0)
    if reference is not None:
        ax.scatter(reference.real, reference.imag, s=45, marker="+", c="#cf5728", zorder=4)
    ax.set(title=title, xlabel="I", ylabel="Q", aspect="equal")


def figure(root, fig, name):
    save(root, fig, name, DPI)
