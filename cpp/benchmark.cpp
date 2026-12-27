// Time the same work as python/benchmark.py.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include "classifier.hpp"
#include "filter.hpp"

using Clock = std::chrono::steady_clock;

int main() {
    std::ifstream bin("data/ref/beats.bin", std::ios::binary), txt("data/ref/input.txt");
    std::vector<std::array<float, BEAT_LEN>> beats;
    std::array<float, BEAT_LEN> b;
    while (beats.size() < 5000 && bin.read(reinterpret_cast<char*>(b.data()), sizeof b)) beats.push_back(b);
    std::vector<double> signal;
    for (double x; txt >> x;) signal.push_back(x);
    std::FILE* out = std::fopen("results/benchmark_cpp.txt", "w");
    if (beats.empty() || signal.empty() || !out) {
        std::puts("Missing files. Run from the project folder.");
        return 1;
    }
    try {
        for (const char* name : {"fp32", "int8"}) {
            Classifier model(std::string("models/ecg_") + name + ".onnx");
            std::vector<double> times;
            long sink = 0;
            for (std::size_t i = 0; i < beats.size() + 200; ++i) {
                const auto& raw = beats[i < 200 ? i % beats.size() : i - 200];
                const auto start = Clock::now();
                double mean = 0, var = 0;
                for (float v : raw) mean += v;
                mean /= BEAT_LEN;
                for (float v : raw) var += (v - mean) * (v - mean);
                const double sd = std::sqrt(var / BEAT_LEN) + 1e-8;
                std::array<float, BEAT_LEN> beat;
                for (int k = 0; k < BEAT_LEN; ++k) beat[k] = static_cast<float>((raw[k] - mean) / sd);
                sink += model.predict(beat);
                if (i >= 200)                 // first 200 are warm-up
                    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            }
            std::sort(times.begin(), times.end());
            for (std::FILE* f : {stdout, out})
                std::fprintf(f, "C++ %s: median %.4f ms, 95th percentile %.4f ms per beat\n",
                             name, times[times.size() / 2], times[times.size() * 95 / 100]);
            if (sink < 0) return 1;          // keeps the compiler from skipping the work
        }
        std::vector<double> runs;
        double check = 0;
        for (int r = 0; r < 7; ++r) {
            Filter filter;
            const auto start = Clock::now();
            for (double x : signal) check += filter.step(x);
            runs.push_back(std::chrono::duration<double, std::nano>(Clock::now() - start).count() / signal.size());
        }
        std::sort(runs.begin(), runs.end());
        for (std::FILE* f : {stdout, out})
            std::fprintf(f, "C++ filter (one sample at a time): %.1f ns per sample\n", runs[3]);
        if (std::isnan(check)) return 1;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
    std::fclose(out);
}
