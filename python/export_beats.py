"""Save test beats and Python's INT8 predictions for C++. Run: python python/export_beats.py"""
from pathlib import Path

import numpy as np
import onnxruntime as ort

x = np.load("data/processed/test.npz")["x"].astype("<f4")
session = ort.InferenceSession("models/ecg_int8.onnx", providers=["CPUExecutionProvider"])
pred = [int(session.run(None, {"beat": b.reshape(1, 1, 180)})[0].argmax()) for b in x]

Path("data/ref").mkdir(parents=True, exist_ok=True)
x.tofile("data/ref/beats.bin")
np.savetxt("data/ref/predictions.txt", pred, fmt="%d")
print("saved", len(pred), "beats and predictions")
