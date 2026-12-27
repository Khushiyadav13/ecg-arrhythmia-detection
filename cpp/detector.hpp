// Streaming R-peak detector, a simplified Pan-Tompkins (1985). Fs = 360 Hz.
// Give it raw samples one at a time; it returns the sample number of each R-peak.
#pragma once
#include <algorithm>
#include <cmath>
#include <optional>

class RPeakDetector {
public:
    std::optional<long> push(double raw) {
        raw_[n_ % RAW] = raw;
        const double m = energy(raw);
        std::optional<long> found;

        if (m > best_ && m > previous_) {          // climbing towards a peak
            best_ = m;
            best_at_ = n_;
        }
        previous_ = m;
        if (best_ > 0 && n_ - best_at_ >= CONFIRM) {   // nothing bigger for 200 ms
            found = decide({best_, best_at_, locate(best_at_)});
            best_ = 0;
        }
        if (!found) found = search_back();
        if (n_ < LEARN) {                          // first 2 s: learn the signal size
            peak_level_ = std::max(peak_level_, 0.5 * m);
            noise_level_ += 0.5 * m / LEARN;
        }
        ++n_;
        return found;
    }

private:
    struct Peak { double height; long at; long r; };
    static constexpr long RAW = 512, WINDOW = 54, CONFIRM = 72, T_WAVE = 130, LEARN = 720;

    // bandpass 5-15 Hz -> slope -> square -> 150 ms average
    double energy(double x) {
        static constexpr double SOS[2][5] = {
    {0.0067654132571125444, 0.013530826514225089, 0.0067654132571125444, -1.7919338331533654, 0.84122205760775526},
    {1, -2, 1, -1.9193726170801984, 0.92874464520573263},
        };
        for (int i = 0; i < 2; ++i) {
            const double* c = SOS[i];
            const double y = c[0] * x + z_[i][0];
            z_[i][0] = c[1] * x - c[3] * y + z_[i][1];
            z_[i][1] = c[2] * x - c[4] * y;
            x = y;
        }
        const double slope = (2 * x + h_[0] - h_[2] - 2 * h_[3]) / 8;
        h_[3] = h_[2]; h_[2] = h_[1]; h_[1] = h_[0]; h_[0] = x;
        sum_ += slope * slope - square_[n_ % WINDOW];
        square_[n_ % WINDOW] = slope * slope;
        return std::max(sum_, 0.0) / WINDOW;
    }

    // the R-peak is the raw sample furthest from the local average, shortly before the energy peak
    long locate(long at) const {
        const long from = std::max(0L, at - 100);
        double mean = 0;
        for (long i = from; i <= at; ++i) mean += raw_[i % RAW];
        mean /= at - from + 1;
        long r = from;
        for (long i = from; i <= at; ++i)
            if (std::abs(raw_[i % RAW] - mean) > std::abs(raw_[r % RAW] - mean)) r = i;
        return r;
    }

    double threshold() const { return noise_level_ + 0.25 * (peak_level_ - noise_level_); }

    std::optional<long> decide(const Peak& p) {
        const bool t_wave = last_r_ >= 0 && p.r - last_r_ < T_WAVE && p.height < 0.5 * last_height_;
        if (p.height > threshold() && !t_wave && (last_r_ < 0 || p.r - last_r_ > CONFIRM))
            return accept(p, 0.125);
        noise_level_ = 0.125 * p.height + 0.875 * noise_level_;
        if (!t_wave && p.r > last_r_ + T_WAVE && p.height > missed_.height) missed_ = p;
        return std::nullopt;
    }

    // a long silence usually means a small beat was skipped: retry with half the threshold
    std::optional<long> search_back() {
        if (usual_gap_ <= 0 || n_ - last_r_ < 1.66 * usual_gap_) return std::nullopt;
        if (missed_.height > 0.5 * threshold()) return accept(missed_, 0.25);
        return std::nullopt;
    }

    long accept(const Peak& p, double weight) {
        peak_level_ = weight * p.height + (1 - weight) * peak_level_;
        if (last_r_ >= 0) {
            const double gap = p.r - last_r_;
            usual_gap_ = usual_gap_ > 0 ? 0.875 * usual_gap_ + 0.125 * gap : gap;
        }
        last_r_ = p.r;
        last_height_ = p.height;
        missed_ = {0, 0, 0};
        return p.r;
    }

    long n_ = 0, best_at_ = 0, last_r_ = -1;
    double raw_[RAW] = {}, z_[2][2] = {}, h_[4] = {}, square_[WINDOW] = {};
    double sum_ = 0, best_ = 0, previous_ = 0, peak_level_ = 0, noise_level_ = 0;
    double usual_gap_ = 0, last_height_ = 0;
    Peak missed_{0, 0, 0};
};
