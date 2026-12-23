"""Causal filters: they use only past samples, so C++ can do exactly the same live."""
import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

from .config import BAND, FS, NOTCH_HZ


def design_sos(fs=FS, band=BAND, notch=NOTCH_HZ):
    """Return all filter stages as second-order sections (biquads)."""
    bandpass = butter(4, band, btype="bandpass", fs=fs, output="sos")
    b, a = iirnotch(notch, Q=30, fs=fs)
    return np.vstack([tf2sos(b, a), bandpass])


def clean(signal):
    return sosfilt(design_sos(), signal)
