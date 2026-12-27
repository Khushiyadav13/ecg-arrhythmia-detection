// Loads the ONNX model and classifies one 180-sample beat (classes: N, S, V, F, Q).
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>

#include <onnxruntime_cxx_api.h>

constexpr int BEAT_LEN = 180;

class Classifier {
public:
    explicit Classifier(const std::filesystem::path& model)
        : env_(ORT_LOGGING_LEVEL_WARNING, "ecg"), session_(env_, model.c_str(), options()) {}

    int predict(const std::array<float, BEAT_LEN>& beat) {
        const std::array<std::int64_t, 3> shape{1, 1, BEAT_LEN};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input = Ort::Value::CreateTensor<float>(
            memory, const_cast<float*>(beat.data()), beat.size(), shape.data(), shape.size());
        const char* in_names[] = {"beat"};
        const char* out_names[] = {"scores"};
        auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
        const float* scores = out[0].GetTensorData<float>();
        return static_cast<int>(std::max_element(scores, scores + 5) - scores);
    }

private:
    static Ort::SessionOptions options() {
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(1);   // same setting as the Python benchmark
        return o;
    }

    Ort::Env env_;
    Ort::Session session_;
};
