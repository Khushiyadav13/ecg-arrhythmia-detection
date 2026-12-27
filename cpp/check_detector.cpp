// Compare detected R-peaks with the doctors' marks (a match is within 150 ms).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "detector.hpp"

int main() {
    const std::string dir = "data/ref/records/";
    std::ifstream list(dir + "list.txt");
    if (!list) {
        std::puts("Reference files not found. Run from the project folder.");
        return 1;
    }
    std::FILE* report = std::fopen("results/detector.txt", "w");
    if (!report) return 1;
    long total_hit = 0, total_true = 0, total_found = 0;
    std::string id;
    while (list >> id) {
        std::ifstream sig(dir + id + ".sig", std::ios::binary), ann(dir + id + ".ann");
        std::vector<long> truth, found;
        for (long p; ann >> p;) truth.push_back(p);
        RPeakDetector detector;
        for (double x; sig.read(reinterpret_cast<char*>(&x), sizeof x);)
            if (auto r = detector.push(x)) found.push_back(*r);

        long hit = 0;
        for (std::size_t i = 0, j = 0; i < truth.size() && j < found.size();) {
            if (std::labs(truth[i] - found[j]) <= 54) { ++hit; ++i; ++j; }
            else if (truth[i] < found[j]) ++i;
            else ++j;
        }
        std::fprintf(report, "%s: sensitivity %.4f, precision %.4f\n", id.c_str(),
                     double(hit) / truth.size(), found.empty() ? 0.0 : double(hit) / found.size());
        total_hit += hit;
        total_true += truth.size();
        total_found += found.size();
    }
    const double se = 100.0 * total_hit / total_true, pp = 100.0 * total_hit / total_found;
    std::fprintf(report, "TOTAL: beats %ld, sensitivity %.2f%%, precision %.2f%%\n", total_true, se, pp);
    std::fclose(report);
    std::printf("beats: %ld\nsensitivity: %.2f%%\nprecision: %.2f%%\n", total_true, se, pp);
}
