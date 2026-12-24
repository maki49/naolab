#pragma once

#include "input.h"

namespace mbpt {

// All q of a contiguous slice of auxiliary rows. The inverse transform
// is local and the row partition does not depend on the atom sizes.
struct StaticScreening {
    std::shared_ptr<Input> owner;
    int first, rows;
    std::vector<Complex> local;
    std::vector<std::array<double, 3>> qfrac;

    StaticScreening(std::shared_ptr<Input> input, int nfreq, double minimax_emax);
    Array<Complex> dense() const;
    void inverse(const Cell& cell, std::vector<Complex>& result) const;
    void gather_cell(const std::vector<Complex>& slice, std::vector<Complex>& matrix) const;
};
} // namespace mbpt
