"""Time the same work as cpp/benchmark.cpp. Run: python python/benchmark.py"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import sosfilt

from ecg.filters import design_sos

beats = np.fromfile("data/ref/beats.bin", dtype="<f4").reshape(-1, 180)[:5000]
signal = np.loadtxt("data/ref/input.txt")
lines = []

for name in ["fp32", "int8"]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(f"models/ecg_{name}.onnx", options,
                                   providers=["CPUExecutionProvider"])
    times = []
    for i, raw in enumerate(np.concatenate([beats[:200], beats])):
        start = time.perf_counter()
        beat = (raw - raw.mean()) / (raw.std() + 1e-8)
        session.run(None, {"beat": beat.reshape(1, 1, 180)})[0].argmax()
        if i >= 200:                      # first 200 are warm-up
            times.append((time.perf_counter() - start) * 1000)
    lines.append(f"Python {name}: median {np.median(times):.4f} ms, "
                 f"95th percentile {np.percentile(times, 95):.4f} ms per beat")

sos = design_sos()
runs = []
for _ in range(7):
    start = time.perf_counter()
    sosfilt(sos, signal)
    runs.append((time.perf_counter() - start) * 1e9 / len(signal))
lines.append(f"Python filter (SciPy, whole signal at once): {np.median(runs):.1f} ns per sample")

text = "\n".join(lines)
print(text)
Path("results/benchmark_python.txt").write_text(text + "\n")
