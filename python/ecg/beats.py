"""Cut a filtered signal into labelled heartbeat windows, with beat timing."""
import numpy as np

from .config import AAMI, AFTER, BEFORE


def rr_features(positions):
    """For each beat: gap before and gap after, divided by the recent average gap.

    Values near 1 mean normal timing. An early beat has a first value below 1.
    'Gap after' means a live system must wait for the next beat.
    """
    gaps = np.diff(positions).astype(float)
    feats = np.ones((len(positions), 2), dtype=np.float32)
    for i in range(2, len(positions)):
        usual = gaps[max(0, i - 9):i - 1].mean()     # up to 8 earlier gaps
        feats[i, 0] = gaps[i - 1] / usual
        if i < len(gaps):
            feats[i, 1] = gaps[i] / usual
    return feats


def segment(signal, positions, symbols):
    """Return (beats, rr, labels). Non-beat marks and cut-off beats are skipped."""
    marks = [(p, s) for p, s in zip(positions, symbols) if s in AAMI]
    timing = rr_features([p for p, _ in marks])
    beats, rr, labels = [], [], []
    for (pos, sym), feat in zip(marks, timing):
        if pos < BEFORE or pos + AFTER > len(signal):
            continue
        beat = signal[pos - BEFORE:pos + AFTER]
        beats.append((beat - beat.mean()) / (beat.std() + 1e-8))
        rr.append(feat)
        labels.append(AAMI[sym])
    x = np.array(beats, dtype=np.float32).reshape(-1, BEFORE + AFTER)
    rr = np.array(rr, dtype=np.float32).reshape(-1, 2)
    return x, rr, np.array(labels, dtype=np.int64)
