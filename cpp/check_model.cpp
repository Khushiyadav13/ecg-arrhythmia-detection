// Classify the test beats in C++ and compare with Python's answers.
#include <cstdio>
#include <exception>
#include <fstream>

#include "classifier.hpp"

int main() {
    std::ifstream beats("data/ref/beats.bin", std::ios::binary), expected("data/ref/predictions.txt");
    if (!beats || !expected) {
        std::puts("Reference files not found. Run from the project folder.");
        return 1;
    }
    try {
        Classifier model("models/ecg_int8.onnx");
        std::array<float, BEAT_LEN> beat;
        long count = 0, same = 0;
        int want;
        while (beats.read(reinterpret_cast<char*>(beat.data()), sizeof(beat)) && expected >> want) {
            same += model.predict(beat) == want;
            ++count;
        }
        const bool ok = count > 0 && same >= 0.999 * count;
        std::printf("beats: %ld\nsame answer as Python: %ld\n%s\n", count, same, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
