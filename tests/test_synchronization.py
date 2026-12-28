import numpy as np
import pytest

from curlyoungoptic.synchronization import align_sequences, synchronize_sequences


def test_training_positions_and_failure():
    train = np.random.default_rng(4).choice([-3, -1, 1, 3], 128)
    rx = np.r_[0, 0, 2j * train, 0]
    result = synchronize_sequences(rx, train, reference_start=5)
    assert result["success"] and result["delay"] == -3
    for record in (train[:-1], np.tile(train, 2), np.zeros(130)):
        match = synchronize_sequences(record, train)
        assert not match["success"] and match["delay"] is None


def test_dc_is_removed_per_window_and_failures_have_no_delay():
    ref = np.random.default_rng(7).permutation(np.repeat([-3, -1, 1, 3], 32))
    rx = np.r_[np.full(17, 3.), ref + np.sqrt(5), np.full(16, 4.)]
    raw = synchronize_sequences(rx, ref)
    assert raw["scores"][17] == pytest.approx(1 / np.sqrt(2))
    assert raw["reason"] == "low_correlation"
    hit = synchronize_sequences(rx, ref, remove_dc=True, reference_start=30)
    assert hit["delay"] == -13 and hit["peak_correlation"] == pytest.approx(1)
    for samples, reason in ((ref[:-1], "insufficient_samples"), (np.ones(256), "low_correlation"),
                            (np.r_[ref, ref + 3], "ambiguous_peak")):
        result = synchronize_sequences(samples, ref, remove_dc=True)
        assert result["reason"] == reason and result["delay"] is None


@pytest.mark.parametrize("delay", [-4, 3])
def test_overlap(delay):
    tx = np.arange(30)
    rx = np.arange(24) - delay
    pair = align_sequences(tx, rx, delay, transmitted_range=(2, 25), received_range=(3, 23))
    np.testing.assert_array_equal(pair["received"], pair["transmitted"])
    assert pair["count"] == min(25, 23 - delay) - max(2, 3 - delay)
    with pytest.raises(ValueError):
        align_sequences(tx, rx, 24)
