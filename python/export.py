"""Export the CNN to ONNX, quantize to INT8 and compare. Run: python python/export.py"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn

from train import make_model, report

FP32 = "models/ecg_fp32.onnx"
PREP = "models/ecg_prep.onnx"
INT8 = "models/ecg_int8.onnx"


class FixedPool(nn.Module):
    """Same result as AdaptiveAvgPool1d(8) on length 22, written as a matrix multiply
    so it converts to ONNX cleanly."""

    def __init__(self):
        super().__init__()
        eye = torch.eye(22).unsqueeze(0)
        self.register_buffer("m", nn.functional.adaptive_avg_pool1d(eye, 8)[0])

    def forward(self, x):
        return x @ self.m


def export():
    model = make_model()
    model.load_state_dict(torch.load("models/ecg_cnn.pt", weights_only=True))
    model[3] = FixedPool()
    model.eval()
    torch.onnx.export(model, (torch.zeros(1, 1, 180),), FP32, input_names=["beat"],
                      output_names=["scores"], external_data=False)


class Beats(CalibrationDataReader):
    """Real training beats, used to measure the value ranges needed for INT8."""

    def __init__(self, x):
        self.items = iter({"beat": b.reshape(1, 1, 180)} for b in x)

    def get_next(self):
        return next(self.items, None)


def evaluate(path, x, y):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    pred, times = [], []
    for beat in x:
        feed = {"beat": beat.reshape(1, 1, 180)}
        start = time.perf_counter()
        scores = session.run(None, feed)[0]
        times.append(time.perf_counter() - start)
        pred.append(scores.argmax())
    cm, _, _, f1 = report(y, np.array(pred))
    return (f"{cm.diagonal().sum() / cm.sum():.3f}", f"{f1[:4].mean():.3f}",
            f"{Path(path).stat().st_size / 1024:.1f} KB", f"{np.median(times) * 1000:.3f} ms")


def main():
    export()
    train, test = np.load("data/processed/train.npz"), np.load("data/processed/test.npz")
    picks = np.random.default_rng(0).choice(len(train["x"]), 1000, replace=False)
    quant_pre_process(FP32, PREP, skip_symbolic_shape=True)
    quantize_static(PREP, INT8, Beats(train["x"][picks]), per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    Path(PREP).unlink()

    lines = ["model  accuracy  macro_F1     size  median time per beat"]
    for name, path in [("FP32", FP32), ("INT8", INT8)]:
        acc, f1, size, ms = evaluate(path, test["x"], test["y"])
        lines.append(f"{name:<5}  {acc:>8}  {f1:>8}  {size:>8}  {ms}")
    text = "\n".join(lines)
    print(text)
    Path("results/quantization.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()