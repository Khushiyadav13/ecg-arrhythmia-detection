# Real-Time ECG Arrhythmia Detection

Classifies heartbeats from the MIT-BIH Arrhythmia Database, with the live pipeline planned in C++17.
This is a learning project, **not a medical device**.

```
ECG samples -> causal biquad filters -> R-peak detector -> 180-sample beat -> 1D-CNN (ONNX INT8) -> class + latency
```

## Status
- [x] Data download, filtering, beat segmentation, inter-patient split, tests
- [ ] 1D-CNN training and per-class report
- [ ] ONNX export and static INT8 quantization
- [ ] C++ filters, checked against Python output
- [ ] C++ Pan-Tompkins R-peak detector
- [ ] Two-thread real-time engine
- [ ] Latency benchmarks and live dashboard

## Run
```bash
pip install -r requirements.txt
pytest
python python/prepare_data.py
```

## Known limitations
- Beat windows currently use the database's R-peak annotations.
- Records 201 and 202 come from the same person and fall on different sides of the standard split.
