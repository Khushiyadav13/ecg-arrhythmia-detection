"""Save raw signals and doctors' R-peaks for the C++ detector test. Run: python python/export_records.py"""
from pathlib import Path

import numpy as np
import wfdb

from ecg.config import AAMI, DS1_TRAIN, DS2_TEST

out = Path("data/ref/records")
out.mkdir(parents=True, exist_ok=True)
records = sorted(DS1_TRAIN + DS2_TEST)
for r in records:
    rec = wfdb.rdrecord(f"data/mitdb/{r}")
    ann = wfdb.rdann(f"data/mitdb/{r}", "atr")
    rec.p_signal[:, rec.sig_name.index("MLII")].astype("<f8").tofile(out / f"{r}.sig")
    np.savetxt(out / f"{r}.ann", [p for p, s in zip(ann.sample, ann.symbol) if s in AAMI], fmt="%d")
(out / "list.txt").write_text("\n".join(map(str, records)) + "\n")
print("saved", len(records), "records")
