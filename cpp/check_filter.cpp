// Compare the C++ filter with Python's output, sample by sample.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

#include "filter.hpp"

int main() {
    std::ifstream input("data/ref/input.txt"), expected("data/ref/expected.txt");
    if (!input || !expected) {
        std::puts("Reference files not found. Run from the project folder.");
        return 1;
    }
    Filter filter;
    double x, want, worst = 0.0;
    long count = 0;
    while (input >> x && expected >> want) {
        worst = std::max(worst, std::abs(filter.step(x) - want));
        ++count;
    }
    const bool ok = count > 0 && worst < 1e-9;
    std::printf("samples: %ld\nlargest difference: %.3g\n%s\n", count, worst, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
