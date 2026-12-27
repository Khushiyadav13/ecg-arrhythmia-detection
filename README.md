# Real-Time ECG Arrhythmia Detection

Classifies heartbeats from the MIT-BIH Arrhythmia Database, with the live pipeline planned in C++17.
This is a learning project, **not a medical device**.

```
ECG samples -> causal biquad filters -> R-peak detector -> 180-sample beat -> 1D-CNN (ONNX INT8) -> class + latency
```

## Status
- [x] Data download, filtering, beat segmentation, inter-patient split, tests
- [x] 1D-CNN training and per-class report
- [x] ONNX export and static INT8 quantization
- [x] C++ filters, checked against Python output (650,000 samples, difference 0)
- [x] C++ inference with ONNX Runtime (49,698/49,698 predictions match Python)
- [x] C++ streaming R-peak detector (simplified Pan-Tompkins): sensitivity 99.22%, precision 99.17% on 100,733 beats from 44 records, 150 ms tolerance
- [ ] Two-thread real-time engine
- [ ] Latency benchmarks and live dashboard

![Replay of the C++ pipeline's output](results/demo.gif)


## Results (test patients, one training run)
| Class | Precision | Recall | F1 |
|---|---|---|---|
| N | 0.942 | 0.936 | 0.939 |
| S | 0.059 | 0.046 | 0.051 |
| V | 0.948 | 0.775 | 0.853 |
| F | 0.002 | 0.010 | 0.004 |

Accuracy 0.886, macro F1 (N,S,V,F) 0.462. The model detects V beats reasonably well and largely misses S and F.

## End-to-end results (C++ live pipeline, 22 test recordings)
| Accuracy | Macro F1 | N F1 | V F1 | S F1 | F F1 |
|---|---|---|---|---|---|
| 0.888 | 0.459 | 0.942 | 0.822 | 0.070 | 0.004 |

Compute time is about 0.06 ms per beat (full-speed run). Median delay after the R-peak is 336 ms.
369 of 49,698 beats were not detected. S and F beats are largely missed by the model.

## Experiment: beat timing (RR intervals)
Tried after seeing the first test results. One test run gave macro F1 0.443. Over 3 seeds on validation patients,
mean F1 (N,S,V) was 0.469 without timing and 0.464 with it, with overlapping ranges, so the simpler model is kept.
Reproduce with `python python/compare.py`; output is in `results/timing_experiment.txt`.

## Quantization (ONNX Runtime, Python, 1 thread)
| Model | Accuracy | Macro F1 | Size |
|---|---|---|---|
| FP32 | 0.886 | 0.462 | 98.9 KB |
| INT8 | 0.882 | 0.460 | 41.8 KB |

## Speed (my laptop, 1 CPU thread, median per beat: normalisation + inference)
| Model | Python | C++ |
|---|---|---|
| FP32 | 0.114 ms | 0.063 ms |
| INT8 | 0.107 ms | 0.053 ms |

Filtering: 6.5 ns per sample in C++ (one sample at a time) and 12.9 ns in Python (SciPy, whole signal at once).

## C++ build (Windows, MSYS2 UCRT64)
Uses the `onnxruntime.dll` from the Python venv, because the MSYS2 one failed on an Abseil version mismatch.

    cmake -S cpp -B cpp/build -G Ninja -DORT_DLL="$(cygpath -m "$PWD")/venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
    cmake --build cpp/build
    ./cpp/build/check_model.exe

## Run
```bash
pip install -r requirements.txt
pytest
python python/prepare_data.py
python python/train.py
```

## Known limitations
- Beat windows currently use the database's R-peak annotations.
- Records 201 and 202 come from the same person and fall on different sides of the standard split.
