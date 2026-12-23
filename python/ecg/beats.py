"""Cut a filtered signal into labelled heartbeat windows."""
import numpy as np

from .config import AAMI, AFTER, BEFORE


def segment(signal, positions, symbols):
    """Return (beats, labels). Non-beat marks and beats cut off at the edges are skipped."""
    beats, labels = [], []
    for pos, sym in zip(positions, symbols):
        if sym not in AAMI or pos < BEFORE or pos + AFTER > len(signal):
            continue
        beat = signal[pos - BEFORE:pos + AFTER]
        beats.append((beat - beat.mean()) / (beat.std() + 1e-8))
        labels.append(AAMI[sym])
    x = np.array(beats, dtype=np.float32).reshape(-1, BEFORE + AFTER)
    return x, np.array(labels, dtype=np.int64)
