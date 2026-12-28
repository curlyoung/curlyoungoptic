"""在独立结果目录复算第一阶段讲义里的对照，避免依赖开发机已有的图表。"""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import task101_source as source
import task102_channel as channel
import task103_modulation as modulation
import task104_filter as shaping
import task105_converter as converter
import task106_timing as timing
import task107_demodulation as decisions
import task108_performance as performance
import task109_qpsk_baseband as baseband
import task110_qpsk_timing as tracking
import task111_qpsk_receiver as receiver
from _baseband import reference_coordinates
from curlyoungoptic.single_carrier import Burst, receive_qpsk


EXPECTED = {
    "task101_source": (
        "figures/01_bits.png",
        "figures/02_probabilities.png",
        "metrics/bits.csv",
        "metrics/energy.csv",
        "metrics/points.csv",
        "metrics/summary.yaml",
        "resolvedconfig.yaml",
    ),
    "task102_channel": (
        "figures/01_noise.png",
        "figures/02_constellations.png",
        "metrics/correlation.csv",
        "metrics/noise.csv",
        "metrics/snr.csv",
        "metrics/summary.yaml",
        "resolvedconfig.yaml",
    ),
    "task103_modulation": (
        "figures/01_constellations.png",
        "figures/02_decisions.png",
        "metrics/coordinates.csv",
        "metrics/decisions.csv",
        "metrics/energy.csv",
        "metrics/labels.csv",
        "metrics/summary.yaml",
        "resolvedconfig.yaml",
    ),
    "task104_filter": (
        "figures/01_shaping.png",
        "figures/02_rolloff.png",
        "figures/03_matched.png",
        "figures/04_samples.png",
        "metrics/bandwidth.csv",
        "metrics/centers.csv",
        "metrics/observations.csv",
        "metrics/summary.yaml",
        "metrics/taps.csv",
        "resolvedconfig.yaml",
    ),
    "task105_converter": (
        "figures/01_conversion.png",
        "figures/02_aliasing.png",
        "figures/03_delays.png",
        "metrics/aliasing.csv",
        "metrics/delays.csv",
        "metrics/quantization.csv",
        "metrics/reconstruction.csv",
        "metrics/summary.yaml",
        "resolvedconfig.yaml",
    ),
    "task106_timing": (
        "figures/01_eyes.png",
        "figures/02_drift.png",
        "figures/03_detector.png",
        "figures/04_loop.png",
        "metrics/curves.csv",
        "metrics/eye.csv",
        "metrics/feedback.csv",
        "metrics/interpolation.csv",
        "metrics/slopes.csv",
        "metrics/summary.yaml",
        "metrics/tracking.csv",
        "resolvedconfig.yaml",
    ),
    "task107_demodulation": (
        "figures/01_pam.png",
        "figures/02_qam.png",
        "figures/03_scale.png",
        "figures/04_map.png",
        "figures/05_hardware.png",
        "metrics/decisions.csv",
        "metrics/nonuniform.csv",
        "metrics/recovered.csv",
        "metrics/summary.yaml",
        "metrics/thresholds.csv",
        "resolvedconfig.yaml",
    ),
    "task108_performance": (
        "figures/01_rates.png",
        "figures/02_vectors.png",
        "figures/03_confidence.png",
        "figures/04_evm.png",
        "figures/05_chain.png",
        "figures/06_devices.png",
        "metrics/alignment.csv",
        "metrics/chain.csv",
        "metrics/confidence.csv",
        "metrics/curves.csv",
        "metrics/devices.csv",
        "metrics/positions.csv",
        "metrics/readings.csv",
        "metrics/references.csv",
        "metrics/summary.yaml",
        "resolvedconfig.yaml",
    ),
    "task109_qpsk_baseband": (
        "figures/01_iq.png",
        "figures/02_contributions.png",
        "metrics/labels.csv",
        "metrics/summary.yaml",
        "metrics/superposition.csv",
        "metrics/trace.csv",
        "metrics/updates.csv",
        "resolvedconfig.yaml",
    ),
    "task110_qpsk_timing": (
        "figures/01_tracking.png",
        "figures/02_detector.png",
        "metrics/detector.csv",
        "metrics/gains.csv",
        "metrics/summary.yaml",
        "metrics/timing.csv",
        "resolvedconfig.yaml",
    ),
    "task111_qpsk_receiver": (
        "figures/01_calibration.png",
        "figures/02_search.png",
        "metrics/frames.csv",
        "metrics/gain.csv",
        "metrics/input.npz",
        "metrics/search.csv",
        "metrics/summary.yaml",
        "resolvedconfig.yaml",
    ),
}


def run(lesson, root):
    old = set(plt.get_fignums())
    state = np.random.get_state()
    try:
        with plt.ioff(), np.printoptions():
            values = lesson.main(root)
    finally:
        np.random.set_state(state)
        for number in set(plt.get_fignums()) - old:
            plt.close(number)
    links = EXPECTED[lesson.__name__]
    for path in [*links, "metadata.yaml", "logs/run.log"]:
        assert (root/path).stat().st_size > 0
    assert set((root/"figures").glob("*.png")) == {root/p for p in links if p.endswith(".png")}
    lines = (root/"metrics/summary.yaml").read_text(encoding="utf-8").splitlines()
    assert {k: json.loads(v) for k, v in (line.split(": ", 1) for line in lines)} == values
    return values


def rows(root, name):
    with (root/"metrics"/(name+".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_probability_and_energy(tmp_path):
    stats = run(source, tmp_path)
    assert stats["ones"] == 1015
    points = rows(tmp_path, "points")
    for name, raw, normalized, empirical, _ in stats["records"]:
        group = [r for r in points if r["distribution"] == name]
        assert len(group) == 4
        weights = [float(r["probability"]) for r in group]
        counts = [float(r["frequency"]) for r in group]
        energy = np.square([float(r["raw"]) for r in group])
        assert_allclose([raw, normalized, empirical], [weights @ energy, 1, counts @ energy/raw])


def test_noise_lag_psd_and_fixed_floor(tmp_path):
    stats = run(channel, tmp_path)
    assert stats["change_db"] == pytest.approx(10*np.log10(4))
    corr = rows(tmp_path, "correlation")
    for record in rows(tmp_path, "noise"):
        assert_allclose(float(record["power"]), float(record["psd_integral"]), rtol=1e-12)
        group = [r for r in corr if r["kind"] == record["kind"]]
        assert_array_equal([int(r["lag"]) for r in group], np.arange(21))
        assert float(group[0]["normalized_real"]) == pytest.approx(1.)


def test_gray_scale_mismatch(tmp_path):
    stats = run(modulation, tmp_path)
    assert (stats["matched_errors"], stats["mismatched_errors"]) == (0, 2)
    pairs = rows(tmp_path, "decisions")
    assert [r["matched"] for r in pairs] == ["10", "01", "11", "00"]
    assert [r["mismatched"] for r in pairs] == ["11", "01", "11", "01"]


def test_matched_samples_split_isi_and_noise(tmp_path):
    stats = run(shaping, tmp_path)
    assert stats["shaping_max_error"] < 1e-14
    k, tx, clean, noisy, isi, noise = np.loadtxt(
        tmp_path/"metrics/observations.csv", delimiter=",", skiprows=1).T
    assert_array_equal(k, 128+8*np.arange(4096))
    assert_allclose(isi, clean-tx)
    assert_allclose(noise, noisy-clean)
    assert_allclose([stats["isi_power"], stats["noise_power"]], [np.mean(isi**2), np.mean(noise**2)])
    assert stats["expected_db"] == pytest.approx(18-10*np.log10(8000/1250))


def test_causal_conversion_and_aliasing(tmp_path):
    stats = run(converter, tmp_path)
    assert stats["first_sample"] == 2*64+2*8+3.5/8
    assert stats["center_error"] < 1e-12
    assert_allclose(stats["tone_volts"], [.4, .8, .7912954, .3956476], atol=1e-6)
    assert_allclose(stats["clipped"], 201/1001)


def test_ted_and_feedback(tmp_path):
    stats = run(timing, tmp_path)
    assert stats["first_sample"] == 144.4375-4
    assert stats["integer_offsets"] == [0]*8
    assert_allclose(stats["gains"][1], [.25, 3.53235, 59.41934], atol=1e-5)
    first, second = rows(tmp_path, "feedback")[:2]
    period = float(first["sps"])-timing.PAM_LOOP["ki"]*float(first["ted"])
    position = float(first["position"])+period-timing.PAM_LOOP["kp"]*float(first["ted"])
    assert_allclose([float(second["position"]), float(second["sps"])], [position, period])


def test_decisions_and_performance_use_the_same_evaluation_window(tmp_path):
    hard = run(decisions, tmp_path/"hard")
    stats = run(performance, tmp_path/"stats")
    assert hard["uniform_disagreements"] == 0
    assert hard["scale_errors"] == [5501, 34233]
    assert [row[1] for row in hard["comparisons"]] == [6187, 5099, 9962, 9710]
    assert hard["hardware_bits"] == stats["hardware"]["bit_count"] == 65536
    assert hard["hardware_errors"] == stats["hardware"]["bit_errors"] == 0
    assert stats["hardware"]["evm"] == pytest.approx(.01172188, abs=1e-7)
    chain = rows(tmp_path/"stats", "chain")
    assert len(chain) == 32768
    for row in rows(tmp_path/"hard", "recovered"):
        item = chain[int(row["k"])]
        assert item["position"] == row["adc_position"] and item["received"] == row["observation"]
    curves = rows(tmp_path/"stats", "curves")
    positions = rows(tmp_path/"stats", "positions")
    assert len(curves) == 32 and len(positions) == 72
    for row in curves:
        group = [r for r in positions if (r["format"], r["ebn0_db"]) == (row["format"], row["ebn0_db"])]
        assert sum(int(r["errors"]) for r in group) == int(row["bit_errors"])
        assert_allclose(float(row["ber_lo"]), np.mean([float(r["lower"]) for r in group]))
        assert_allclose(float(row["evm"])**2, float(row["error_energy"])/float(row["reference_energy"]))
    assert_allclose(stats["zero_upper"], 1-np.array([.05, .025])**1e-6, atol=1e-12)
    assert len(rows(tmp_path/"stats", "devices")) == 9


def test_qpsk_target_voltages_and_dac_codes(tmp_path):
    stats = run(baseband, tmp_path)
    contributions = rows(tmp_path, "superposition")
    assert len(contributions) == 9
    assert float(contributions[0]["i_volts"]) == 0
    v = np.sum([[float(r["i_volts"]), float(r["q_volts"])] for r in contributions], axis=0)
    assert_allclose(v, stats["first_center_volts"])
    assert_array_equal(np.floor((v+1)*2048), stats["first_codes"])
    assert stats["superposition_error"] < 1e-15


def test_fixed_grid_can_confirm_and_still_drift(tmp_path):
    stats = run(tracking, tmp_path)
    assert stats["rotation_error"] < 1e-14 and stats["rotated_bit_errors"] == 12288
    fixed, _, joint = rows(tmp_path, "timing")[-3:]
    assert fixed["confirm"] and not fixed["stable"] and int(fixed["bit_errors"]) > 0
    assert int(joint["confirm"]) < int(joint["stable"]) and int(joint["bit_errors"]) == 0


def test_training_search_and_public_replay(tmp_path):
    stats = run(receiver, tmp_path)
    assert (stats["located"], stats["decided"]) == (3, 24576)
    first, missing, duplicate, short = rows(tmp_path, "search")
    assert float(first["ratio"]) > 1.2
    assert float(missing["highest"]) < .8 and float(short["highest"]) < .8
    assert abs(int(duplicate["first"])-int(duplicate["second"])) == 512
    assert float(duplicate["highest"]) > .99 and float(duplicate["ratio"]) < 1.2
    with np.load(tmp_path/"metrics/input.npz", allow_pickle=False) as trace:
        assert set(trace.files) == {"samples", "sample_rate", "training", "count"}
        form = Burst(trace["training"], int(trace["count"]))
        rx = receive_qpsk(trace["samples"], form, float(trace["sample_rate"]))
    assert "search" not in rx and rx["first"] == int(first["first"])
    assert rx["peak"] == pytest.approx(float(first["highest"]))


@pytest.mark.parametrize("offset,ppm", [(.2, 100), (-.2, -100), (0., 0.)])
def test_reference_coordinates_remove_only_the_known_digital_delay(offset, ppm):
    # 不使用课内默认的 8 点/符号或 16 个符号跨度。
    k = np.arange(1024)
    nominal, sps, span = 80.625, 6, 12
    positions = (nominal-36+(k-offset)*sps)*(1+ppm*1e-6)+36
    expected = reference_coordinates(positions, nominal, sps=sps, span=span, offset=offset, ppm=ppm)
    assert_allclose(expected, k, atol=1e-12)
