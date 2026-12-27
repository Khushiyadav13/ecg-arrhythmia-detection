"""Score the whole C++ pipeline on the test patients. Run: python python/eval_live.py"""
import os
import subprocess
from pathlib import Path

import numpy as np
import wfdb

from ecg.config import AAMI, CLASSES, DS2_TEST

EXE = Path("cpp/build") / ("ecg_live.exe" if os.name == "nt" else "ecg_live")
env = os.environ.copy()
if os.name == "nt":     # the C++ runtime libraries live in MSYS2
    env["PATH"] = os.environ.get("MSYS_BIN", r"D:\msys64\ucrt64\bin") + os.pathsep + env["PATH"]

cm = np.zeros((5, 6), dtype=int)           # last column: beat was never detected
false = np.zeros(5, dtype=int)             # detections where there was no beat
delays = []
for r in DS2_TEST:
    subprocess.run([str(EXE.resolve()), str(r), "--fast"], env=env, check=True)
    lines = Path(f"results/live/{r}.csv").read_text().splitlines()[1:]
    found = [(int(p), CLASSES.index(c)) for p, c, *_ in (s.split(",") for s in lines)]
    delays += [float(s.split(",")[4]) for s in lines]
    ann = wfdb.rdann(f"data/mitdb/{r}", "atr")
    truth = [(p, AAMI[s]) for p, s in zip(ann.sample, ann.symbol) if s in AAMI]

    i = j = 0
    while i < len(truth) or j < len(found):
        if i < len(truth) and j < len(found) and abs(truth[i][0] - found[j][0]) <= 54:
            cm[truth[i][1], found[j][1]] += 1
            i, j = i + 1, j + 1
        elif j >= len(found) or (i < len(truth) and truth[i][0] < found[j][0]):
            cm[truth[i][1], 5] += 1
            i += 1
        else:
            false[found[j][1]] += 1
            j += 1

hit = cm[:, :5].diagonal()
recall = hit / np.maximum(cm.sum(1), 1)
precision = hit / np.maximum(cm[:, :5].sum(0) + false, 1)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
lines = [f"end-to-end accuracy: {hit.sum() / cm.sum():.3f}",
         f"end-to-end macro F1 (N,S,V,F): {f1[:4].mean():.3f}",
         f"median delay after R-peak: {np.median(delays):.0f} ms", "",
         "class  precision  recall     F1  missed"]
lines += [f"{c:<5}  {precision[k]:9.3f}  {recall[k]:6.3f}  {f1[k]:5.3f}  {cm[k, 5]:6d}"
          for k, c in enumerate(CLASSES)]
text = "\n".join(lines)
print("\n" + text)
Path("results/end_to_end.txt").write_text(text + "\n")
