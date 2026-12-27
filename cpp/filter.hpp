// Causal biquad cascade: handles one sample at a time, like a live system.
#pragma once
#include <cstddef>
#include <iterator>

#include "coeffs.hpp"

class Filter {
public:
    double step(double x) {
        for (std::size_t i = 0; i < std::size(SOS); ++i) {
            const double* c = SOS[i];              // b0 b1 b2 a1 a2
            const double y = c[0] * x + state_[i][0];
            state_[i][0] = c[1] * x - c[3] * y + state_[i][1];
            state_[i][1] = c[2] * x - c[4] * y;
            x = y;                                 // output feeds the next stage
        }
        return x;
    }

private:
    double state_[std::size(SOS)][2] = {};
};
