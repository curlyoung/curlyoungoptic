import numpy as np

from task207_frame_synchronization import DATA, DELAYS, TRAIN, frame, receive


def test_clock_and_frame_recovery_count_symbols_before_bits():
    labels, training, ref = frame()
    np.testing.assert_array_equal(np.bincount(training), np.full(4, TRAIN//4))
    np.testing.assert_array_equal(ref, np.array([-3, -1, 3, 1])[training])
    rows = receive(labels, training, ref)
    assert [row[2] for row in rows] == list(DELAYS)
    for _, status, _, _, bits, errors, ber, symbols, wrong, ser in rows:
        assert status == "ok" and symbols == DATA and bits == 2*DATA
        assert errors == wrong == ber == ser == 0
