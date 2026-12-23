"""Download MIT-BIH, filter it, and save train/test beats. Run: python python/prepare_data.py"""
from pathlib import Path

import numpy as np
import wfdb

from ecg.beats import segment
from ecg.config import CLASSES, DS1_TRAIN, DS2_TEST
from ecg.filters import clean

RAW = Path("data/mitdb")
OUT = Path("data/processed")


def load(records):
    xs, ys, ids = [], [], []
    for r in records:
        rec = wfdb.rdrecord(str(RAW / str(r)))
        ann = wfdb.rdann(str(RAW / str(r)), "atr")
        lead = rec.sig_name.index("MLII")      # not always the first channel
        x, y = segment(clean(rec.p_signal[:, lead]), ann.sample, ann.symbol)
        xs.append(x)
        ys.append(y)
        ids.append(np.full(len(y), r))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


if __name__ == "__main__":
    if not (RAW / "234.atr").exists():
        wfdb.dl_database("mitdb", str(RAW))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in [("train", DS1_TRAIN), ("test", DS2_TEST)]:
        x, y, ids = load(records)
        np.savez_compressed(OUT / f"{name}.npz", x=x, y=y, record=ids)
        print(name, x.shape, dict(zip(CLASSES, np.bincount(y, minlength=5).tolist())))
