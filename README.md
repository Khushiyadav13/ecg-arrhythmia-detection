# Real-Time ECG Arrhythmia Detection

Finds heartbeats in an ECG stream and classifies each one into the five AAMI classes (N, S, V, F, Q), using a
C++17 pipeline and a small 1D-CNN trained on the MIT-BIH Arrhythmia Database.
This is a learning project, **not a medical device**.

![Replay of the C++ pipeline's output](results/demo.gif)

*Replay of results saved by the C++ engine.*

## Architecture
```mermaid
flowchart LR
    A[Thread 1: ECG source, 360 Hz] --> Q[(Queue)]
    Q --> D[R-peak detector<br>simplified Pan-Tompkins]
    Q --> F[Causal biquad filters<br>60 Hz notch + 0.5-40 Hz]
    D --> W[180-sample beat window]
    F --> W
    W --> M[1D-CNN, INT8<br>ONNX Runtime]
    M --> O[CSV / terminal output]
```
Everything after the queue runs on thread 2.

## Results
Inter-patient split (de Chazal DS1/DS2), 22 test recordings, one training run.

**End to end** (C++ pipeline with its own beat detector):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| N | 0.941 | 0.942 | 0.942 |
| S | 0.088 | 0.058 | 0.070 |
| V | 0.956 | 0.721 | 0.822 |
| F | 0.003 | 0.010 | 0.004 |

Macro F1 (N,S,V,F) is **0.459** and accuracy 0.888. Accuracy is not a useful score here: about 89% of test beats
are normal, so always answering "N" would score about the same.

**R-peak detector:** sensitivity 99.22%, precision 99.17% on 100,733 beats from 44 recordings (150 ms tolerance).

**C++ matches Python:** filter output differs by 0 over 650,000 samples; 49,698 of 49,698 model predictions agree.

**Quantization** (beat positions from annotations):

| Model | Accuracy | Macro F1 | Size |
|---|---|---|---|
| FP32 | 0.886 | 0.462 | 98.9 KB |
| INT8 | 0.882 | 0.460 | 41.8 KB |

**Speed** (laptop, 1 CPU thread, median per beat: normalisation + inference):

| Model | Python | C++ |
|---|---|---|
| FP32 | 0.114 ms | 0.063 ms |
| INT8 | 0.107 ms | 0.053 ms |

The live engine reports a result a median 336 ms after the R-peak. Most of that is waiting to confirm the peak,
not computing.

## Experiment: beat timing (RR intervals)
Tried after seeing the first test results. Over 3 seeds on validation patients, mean F1 (N,S,V) was 0.469 without
timing and 0.464 with it, with overlapping ranges, so the simpler model was kept.
See `python/compare.py` and `results/timing_experiment.txt`.

## Limitations
- S and F beats are largely missed.
- Validation uses only 4 patients.
- Records 201 and 202 come from the same person and fall on different sides of the standard split.
- The input is a recorded database, not a sensor, and the dashboard is a replay.

## Run
Python (from the project folder):
```bash
pip install -r requirements.txt -r requirements-model.txt
pytest
python python/prepare_data.py
python python/train.py
python python/export.py
python python/export_filter.py
python python/export_beats.py
python python/export_records.py
```

C++ on Windows (MSYS2 UCRT64 with gcc, cmake, ninja and onnxruntime; the Python venv in `venv/`):
```bash
cmake -S cpp -B cpp/build -G Ninja -DORT_DLL="$(cygpath -m "$PWD")/venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
cmake --build cpp/build
./cpp/build/check_filter.exe
./cpp/build/check_model.exe
./cpp/build/check_detector.exe
./cpp/build/ecg_live.exe 100
./cpp/build/benchmark.exe
```
The venv's `onnxruntime.dll` is used because the MSYS2 one failed on an Abseil version mismatch.

Evaluation, speed test and dashboard:
```bash
python python/eval_live.py
python python/benchmark.py
python python/dashboard.py 233
```
