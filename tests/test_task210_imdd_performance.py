import numpy as np

import task210_imdd_performance as lesson


def test_paired_receivers_keep_failed_frames_out_of_ber(monkeypatch):
    monkeypatch.setattr(lesson, "COUNT", 512)
    monkeypatch.setattr(lesson, "POWERS_DBM", (-26., -16.))
    rows = list(lesson.sweep())
    assert len(rows) == 8
    for row in rows:
        np.testing.assert_allclose(row["incident_dbm"], row["set_dbm"], atol=1e-9)
        if row["mode"] == "auto" and row["set_dbm"] == -26.:
            assert row["status"] == "low_correlation"
            assert "ber" not in row and "ser" not in row
        else:
            assert row["status"] == "ok" and row["delay"] == lesson.SHIFT
            assert row["symbol_count"] == 512 and row["bit_count"] == 1024
            assert row["ber"] == row["bit_errors"]/1024
            assert row["ser"] == row["symbol_errors"]/512
            np.testing.assert_array_equal(np.argsort(row["levels"]), [0, 1, 3, 2])
