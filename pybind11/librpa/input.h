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

// The handler owns a fixed KS + RI snapshot. mpi4py owns the MPI session.
struct Input {
    std::unique_ptr<LibrpaHandler, decltype(&librpa_destroy_handler)> handler{nullptr, librpa_destroy_handler};
    std::vector<int> ao, aux, aux_offsets, indices;
    int nk, nb, no;
    double gap, span;
    int rank, size;
    bool partitioned;
    // Dynamic results are released after GW. We keep the grid parameters
    // so that a matching static calculation can reuse the native setup.
    int grid_nfreq = 0;
    double grid_emax = 0.;

    Input(const py::dict& data, const py::dict& cs, py::array vq);
    Input(const py::dict& data, const py::dict& cs);
    int naux() const { return aux_offsets.back(); }
    LibrpaOptions options(int nfreq, double minimax_emax) const;
    void sum_tiles(Array<Complex>& array) const;

    // A malformed local dictionary must fail on all ranks before the next
    // collective. The remaining KS metadata is replicated on COMM_WORLD.
    template<class Read>
    void read_blocks(Read read) const {
        if (size == 1) return read();
        std::string message;
        try { read(); }
        catch (const std::exception& e) { message = e.what(); }
        int failed = message.empty() ? size : rank, owner;
        MPI_Allreduce(&failed, &owner, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (owner == size) return;
        int length = static_cast<int>(message.size());
        MPI_Bcast(&length, 1, MPI_INT, owner, MPI_COMM_WORLD);
        message.resize(length);
        MPI_Bcast(message.data(), length, MPI_CHAR, owner, MPI_COMM_WORLD);
        throw py::value_error("rank " + std::to_string(owner) + ": " + message);
    }
};

using DatasetClass = py::class_<Input, std::shared_ptr<Input>>;
void bind_screening(py::module_& module, DatasetClass& dataset);

#ifdef PYLRI_BSE
void bind_bse(py::module_& module, DatasetClass& dataset);
#endif
} // namespace mbpt
