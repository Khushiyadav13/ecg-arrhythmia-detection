// Live pipeline: one thread plays the ECG, another filters, finds and classifies beats.
// Usage (from the project folder): ecg_live <record> [--fast]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <queue>
#include <string>
#include <thread>

#include "classifier.hpp"
#include "detector.hpp"
#include "filter.hpp"

using Clock = std::chrono::steady_clock;
constexpr int FS = 360, HALF = BEAT_LEN / 2;
constexpr long RING = 4096;

struct SampleQueue {
    std::queue<double> items;
    std::mutex lock;
    std::condition_variable ready;
    bool done = false;

    void push(double x) {
        { std::lock_guard<std::mutex> g(lock); items.push(x); }
        ready.notify_one();
    }
    void close() {
        { std::lock_guard<std::mutex> g(lock); done = true; }
        ready.notify_one();
    }
    bool pop(double& x) {                      // false when the stream has ended
        std::unique_lock<std::mutex> g(lock);
        ready.wait(g, [this] { return done || !items.empty(); });
        if (items.empty()) return false;
        x = items.front();
        items.pop();
        return true;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::puts("Usage: ecg_live <record> [--fast]   (live mode plays the first 60 seconds)");
        return 1;
    }
    const std::string id = argv[1];
    const bool fast = argc > 2 && std::string(argv[2]) == "--fast";
    std::ifstream sig("data/ref/records/" + id + ".sig", std::ios::binary);
    if (!sig) {
        std::puts("Record not found. Run from the project folder.");
        return 1;
    }
    try {
        Classifier model("models/ecg_int8.onnx");
        std::filesystem::create_directories("results/live");
        std::ofstream csv("results/live/" + id + ".csv");
        csv << "sample,class,bpm,compute_ms,delay_ms\n";

        SampleQueue queue;
        std::thread source([&] {               // Thread 1: the "sensor"
            const auto start = Clock::now();
            double x;
            for (long i = 0; sig.read(reinterpret_cast<char*>(&x), sizeof x); ++i) {
                if (!fast) {
                    if (i >= 60 * FS) break;
                    std::this_thread::sleep_until(
                        start + std::chrono::microseconds(i * 1000000LL / FS));
                }
                queue.push(x);
            }
            queue.close();
        });

        Filter filter;                         // Thread 2 (this one): processing
        RPeakDetector detector;
        double clean[RING] = {}, x, gap = 0, total_ms = 0;
        std::deque<long> pending;              // beats waiting for their second half
        long n = 0, last = -1, beats = 0;

        while (queue.pop(x)) {
            clean[n % RING] = filter.step(x);
            if (auto r = detector.push(x)) pending.push_back(*r);
            ++n;
            while (!pending.empty() && pending.front() + HALF <= n) {
                const long r = pending.front();
                pending.pop_front();
                if (r < HALF) continue;

                const auto t0 = Clock::now();
                std::array<float, BEAT_LEN> beat;
                double mean = 0, var = 0;
                for (int i = 0; i < BEAT_LEN; ++i) mean += clean[(r - HALF + i) % RING];
                mean /= BEAT_LEN;
                for (int i = 0; i < BEAT_LEN; ++i) {
                    const double d = clean[(r - HALF + i) % RING] - mean;
                    var += d * d;
                }
                const double sd = std::sqrt(var / BEAT_LEN) + 1e-8;
                for (int i = 0; i < BEAT_LEN; ++i)
                    beat[i] = static_cast<float>((clean[(r - HALF + i) % RING] - mean) / sd);
                const char label = "NSVFQ"[model.predict(beat)];
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

                if (last >= 0) gap = gap > 0 ? 0.875 * gap + 0.125 * (r - last) : r - last;
                last = r;
                const double bpm = gap > 0 ? 60.0 * FS / gap : 0;
                const double delay = 1000.0 * (n - r) / FS;   // wait after the R-peak
                csv << r << ',' << label << ',' << bpm << ',' << ms << ',' << delay << '\n';
                total_ms += ms;
                ++beats;
                if (!fast) {
                    std::printf("t=%6.1f s  beat %c  %3.0f BPM  compute %.3f ms  delay %.0f ms\n",
                                double(r) / FS, label, bpm, ms, delay);
                    std::fflush(stdout);
                }
            }
        }
        source.join();
        std::printf("record %s: %ld beats, mean compute %.3f ms per beat\n",
                    id.c_str(), beats, beats ? total_ms / beats : 0.0);
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
