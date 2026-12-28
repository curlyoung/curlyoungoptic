import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose

from task201_optical_field import main


def test_optical_field_lesson(tmp_path):
    old = set(plt.get_fignums())
    try:
        with plt.ioff():
            main(tmp_path)
    finally:
        for number in set(plt.get_fignums()) - old:
            plt.close(number)

    repo = Path(__file__).resolve().parents[1]
    script = (repo / "src/task201_optical_field.py").read_text(encoding="utf-8")
    assert len(re.findall(r"^# (\d+\. .+)$", script, re.M)) == 4
    figures = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert figures == {'01_field.png', '02_interference.png', '03_spectrum.png'}
    for path in ("metadata.yaml", "resolvedconfig.yaml", "logs/run.log"):
        assert (tmp_path / path).stat().st_size > 0

    def columns(name):
        return np.loadtxt(tmp_path / f"metrics/{name}.csv", delimiter=",", skiprows=1).T

    dbm, mw, out, out_dbm = columns("power")
    assert_allclose(dbm, [0, -10])
    assert_allclose(mw, [1, .1])
    assert_allclose(out, mw * 10**(-.3))
    assert_allclose(out_dbm, [-3, -13])
    angles, x, y, p, x2, y2, p2 = columns("field")
    assert_allclose(angles, np.arange(361))
    assert_allclose(x + 1j*y, np.sqrt(.001)*np.exp(1j*np.deg2rad(angles)), atol=1e-17)
    assert_allclose(x2 + 1j*y2, .5*(x + 1j*y))
    assert_allclose(p, 1)
    assert_allclose(p2, .25)

    degrees, local, a, b, weak_a, weak_b = columns("phase")
    assert_allclose(degrees, angles)
    cosine = np.cos(np.deg2rad(degrees))
    assert_allclose(local, 2 + 2*cosine, atol=2e-15)
    assert_allclose(a, 1 + cosine, atol=1e-15)
    assert_allclose(a+b, 2)
    assert_allclose(weak_a, .625 + .5*cosine)
    assert_allclose(weak_a+weak_b, 1.25)
    assert_allclose(weak_a[180], .125)

    freq, spectrum = columns("spectrum")
    assert len(freq) == 1024
    assert_allclose(np.diff(freq), 62.5e6)
    assert_allclose(freq[spectrum.argmax()], 8e9)
    assert_allclose(spectrum.sum(), 1)
    assert spectrum[np.argmin(abs(freq + 8e9))] < 1e-24
    lines = (tmp_path / "metrics/summary.yaml").read_text(encoding="utf-8").splitlines()
    result = {k: json.loads(v) for k, v in (line.split(": ", 1) for line in lines)}
    assert_allclose(result["mean_mw"], .55)
    assert_allclose(result["mean_dbm"], 10*np.log10(.55))
    assert result["power_of_mean_w"] < 1e-32
    assert_allclose(result["mean_power_w"], .001)
    assert_allclose(result["time_power_mw"], spectrum.sum(), atol=2e-15)
    assert_allclose(result["optical_hz"] - result["carrier_hz"], 8e9)
    assert max(result["equal_balance_error_w"], result["unequal_balance_error_w"]) < 5e-18
