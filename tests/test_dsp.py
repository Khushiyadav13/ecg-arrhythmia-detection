import numpy as np

from ecg.beats import rr_features, segment
from ecg.config import DS1_TRAIN, DS2_TEST, FS
from ecg.filters import clean


def gain(freq):
    t = np.arange(20 * FS) / FS
    out = clean(np.sin(2 * np.pi * freq * t))
    return np.abs(out[10 * FS:]).max()


def test_filter_keeps_ecg_band_and_removes_noise():
    assert gain(10) > 0.9
    assert gain(60) < 0.05
    assert gain(0.05) < 0.05


def test_segment_skips_non_beats_and_edges():
    x, rr, y = segment(np.random.randn(1000), [10, 300, 500, 990], ["N", "+", "V", "N"])
    assert x.shape == (1, 180)
    assert y.tolist() == [2]
    assert rr.shape == (1, 2)


def test_early_beat_has_short_gap_before():
    rr = rr_features([0, 300, 600, 900, 1050, 1500])
    assert rr[4, 0] == 0.5
    assert rr[4, 1] == 1.5


def test_no_record_in_both_splits():
    assert not set(DS1_TRAIN) & set(DS2_TEST)
