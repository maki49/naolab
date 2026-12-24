#pragma once

#include "../librpa/input.h"
#include <mpi/base_blacs.h>

namespace mbpt {
py::tuple solve_distributed(const Input& in, librpa_int::ArrayDesc& desc,
                            const py::tuple& blocks, const py::tuple& opposite,
                            const Array<double>& gaps, const Array<double>& opposite_gaps,
                            int factor, bool tda, bool both, int nstates);
}
