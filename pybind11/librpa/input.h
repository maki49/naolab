#pragma once

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <librpa.h>
#include <algorithm>
#include <climits>
#include <memory>
#include <numeric>

namespace mbpt {
namespace py = pybind11;
using Complex = std::complex<double>;
using Cell = std::array<int, 3>;
using Key = std::tuple<int, int, Cell>;
template<class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template<class T>
Array<T> checked(py::handle obj, const std::vector<py::ssize_t>& shape, const char* name) {
    auto a = Array<T>::ensure(obj);
    if (!a || a.ndim() != static_cast<py::ssize_t>(shape.size())
        || !std::equal(shape.begin(), shape.end(), a.shape()))
        throw py::value_error(std::string("Invalid dimensions for ") + name);
    return a;
}

// One fresh dataset per operation. The global MPI environment belongs to mpi4py.
struct Input {
    std::unique_ptr<LibrpaHandler, decltype(&librpa_destroy_handler)> handler{nullptr, librpa_destroy_handler};
    std::vector<int> ao, aux, indices;
    int nk, nb, no;
    double gap, span;
    int naux() const { return std::accumulate(aux.begin(), aux.end(), 0); }
    LibrpaOptions configure_screening(const Array<Complex>& v, int nfreq, double minimax_emax);
    explicit Input(const py::dict& data, const py::dict& cs);
};

void bind_screening(py::module_& module);

#ifdef PYLRI_BSE
void bind_bse(py::module_& module);
#endif
} // namespace mbpt
