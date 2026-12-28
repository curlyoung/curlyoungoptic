import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose

from task202_optical_modulator import main


def test_static_modulator_lesson(tmp_path):
    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            main(tmp_path)
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)

    repo = Path(__file__).resolve().parents[1]
    script = (repo / "src/task202_optical_modulator.py").read_text(encoding="utf-8")
    assert len(re.findall(r"^# (\d+\. .+)$", script, re.M)) == 4
    figures = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert figures == {'01_transfer.png', '02_bias.png', '03_extinction.png'}
    for path in ("metadata.yaml", "resolvedconfig.yaml", "logs/run.log"):
        assert (tmp_path / path).stat().st_size > 0

    def columns(name):
        return np.loadtxt(tmp_path / f"metrics/{name}.csv", delimiter=",", skiprows=1).T

    u, phase, field, a, b = columns("transfer")
    assert_allclose(u, np.linspace(0, 8, 801))
    assert_allclose(phase, np.pi*u/4)
    assert_allclose(field[::200], [1, np.sqrt(.5), 0, -np.sqrt(.5), -1], atol=1e-15)
    assert_allclose(a, (1+np.cos(phase))/2, atol=1e-15)
    assert_allclose(a+b, 1, rtol=2e-15)

    bias, negative, center, positive = columns("bias")
    assert_allclose(bias, [-4, -2, 0, 2, 4])
    assert_allclose(center, [0, .5, 1, .5, 0], atol=1e-15)
    assert_allclose(positive, negative[::-1])
    assert_allclose(positive-negative, np.sin(np.pi/8)*np.array([0, 1, 0, -1, 0]), atol=1e-15)

    target, inverse, recovered, uniform, actual = columns("levels")
    assert_allclose(target, np.linspace(.1, .9, 4))
    assert_allclose(inverse, 4/np.pi * np.arcsin(2*target-1))
    assert_allclose(recovered, target)
    assert_allclose(uniform, 4/np.pi * np.arcsin(.8) * np.array([-1, -1/3, 1/3, 1]))
    assert_allclose(actual, (1+np.sin(np.pi*uniform/4))/2)
    assert np.diff(actual)[1] > np.diff(actual)[0]

    drive, ideal, finite = columns("extinction")
    assert_allclose(drive[[0, -1]], [-2, 2])
    assert_allclose(finite, .1 + .8*ideal, rtol=3e-15)
    lines = (tmp_path / "metrics/summary.yaml").read_text(encoding="utf-8").splitlines()
    result = {k: json.loads(v) for k, v in (line.split(": ", 1) for line in lines)}
    assert result["arm_field_error"] < 3e-17
    assert result["balance_error_mw"] < 3e-15
    assert_allclose(result["finite_range_mw"], [.1, .9])
    assert_allclose(result["finite_levels_mw"], .1 + .8*actual)
    assert_allclose(result["device_er_db"], 10*np.log10(9))
    assert_allclose(result["outer_ratio_db"], 10*np.log10(.82/.18))
