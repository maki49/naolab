#include "solver.h"
#include <api/instance_manager.h>
#include <bse/elpa_solver.h>
#include <interface/librpa_api.h>
#include <math/scalapack_connector.h>
#include <cmath>

namespace mbpt {
namespace {
using Desc = librpa_int::ArrayDesc;
using Tile = std::vector<Complex>;

size_t local_size(const Desc& d) { return size_t(d.lld()) * d.n_loc(); }

// Cached kernels and quasiparticle gaps are in Ha. LibBSE uses Ry.
Tile assemble(const py::tuple& blocks, int offset, int factor, const Desc& d,
              const Array<double>* gaps = nullptr) {
    auto direct = checked<Complex>(blocks[offset + 1], {py::ssize_t(local_size(d))}, "direct tile");
    Tile matrix(direct.size());
    for (size_t i = 0; i < matrix.size(); ++i) matrix[i] = -2. * direct.data()[i];
    if (factor) {
        auto exchange = checked<Complex>(blocks[offset], {direct.size()}, "exchange tile");
        for (size_t i = 0; i < matrix.size(); ++i) matrix[i] += (2. * factor) * exchange.data()[i];
    }
    if (gaps) {
        if (gaps->ndim() != 1 || gaps->size() != d.m())
            throw py::value_error("Invalid BSE transition energies");
        for (int j = 0; j < d.n_loc(); ++j) {
            const int column = d.indx_l2g_c(j);
            const int i = d.indx_g2l_r(column);
            if (i >= 0) matrix[i + size_t(j) * d.lld()] += 2. * gaps->data()[column];
        }
    }
    return matrix;
}

// Match the in-memory solver's tolerance in Ha. Check B(Q) against B(-Q)^T
// without assuming either block is symmetric at a general momentum.
void check_pair(Tile& a, const Tile& other, const Desc& d, bool hermitian) {
    Tile transposed(std::max<size_t>(1, local_size(d)));
    Complex dummy{};
    // The full-tile and panel-based LibBSE interfaces use these same PBLAS calls.
    using Sca = librpa_int::ScalapackConnector;
    const auto transpose = hermitian ? Sca::ptranc_f : Sca::ptranu_f;
    transpose(d.m(), d.n(), 1., other.empty() ? &dummy : other.data(), 1, 1, d.desc,
              0., transposed.data(), 1, 1, d.desc);
    int valid = 1;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(std::abs(a[i] - transposed[i]) <= 2.e-9 + 1.e-9 * std::abs(transposed[i])))
            valid = 0;
        if (hermitian) a[i] = 0.5 * (a[i] + transposed[i]);
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, d.comm());
    if (!valid) throw py::value_error(hermitian ? "BSE A is not Hermitian" : "B(Q) != B(-Q).T");
}

struct Hamiltonian {
    Tile a, am, b;
};

// Compute ||H z - omega z|| before replicating the requested amplitudes.
// Both branches use the original Q equation, with signed eigenvalues.
py::tuple states(const Input& in, const Hamiltonian& h, const Desc& pair, const Desc& vectors,
                 const Desc& out, const libbse::EigenSolution& solution,
                 const std::vector<double>& energies, bool tda, bool reverse) {
    const int n = out.m(), count = out.n();
    const int first = tda ? 1 : (reverse ? n - count + 1 : n + 1);
    const auto size = std::max<size_t>(1, local_size(out));
    Tile x(size), y(size), residual(size);
    Complex dummy{};
    const Complex* z = solution.vectors_local.empty() ? &dummy : solution.vectors_local.data();
    LibRPA_API::redistribute(n, count, z, 1, first, vectors, x.data(), 1, 1, out);
    if (!tda) LibRPA_API::redistribute(n, count, z, n + 1, first, vectors, y.data(), 1, 1, out);

    Array<double> omega(count), norms(count);
    std::fill_n(norms.mutable_data(), count, 0.);
    for (int i = 0; i < count; ++i) omega.mutable_data()[i] = energies[i] * .5;
    auto product = [&](char op, double scale, const Tile& mat, const Tile& v, double beta) {
        LibRPA_API::multiply(op, 'N', n, count, n, Complex(scale),
                             mat.empty() ? &dummy : mat.data(), pair, v.data(), out,
                             Complex(beta), residual.data(), out);
    };
    auto index = [&](int j) {
        const int k = out.indx_l2g_c(j);
        return reverse ? count - 1 - k : k;
    };
    auto accumulate = [&](const Tile& v) {
        for (int j = 0; j < out.n_loc(); ++j) {
            const int k = index(j);
            const double e = reverse ? -energies[k] : energies[k];
            for (int i = 0; i < out.m_loc(); ++i) {
                const size_t p = i + size_t(j) * out.lld();
                norms.mutable_data()[k] += std::norm(residual[p] - e * v[p]);
            }
        }
    };
    product('N', 1., h.a, x, 0.);
    if (!tda) product('N', 1., h.b, y, 1.);
    accumulate(x);
    if (!tda) {
        product('C', -1., h.b, x, 0.);
        product('T', -1., h.am, y, 1.);  // A(-Q)^T = conj(A(-Q))
        accumulate(y);
    }
    MPI_Allreduce(MPI_IN_PLACE, norms.mutable_data(), count, MPI_DOUBLE, MPI_SUM, out.comm());
    for (int i = 0; i < count; ++i)
        norms.mutable_data()[i] = .5 * std::sqrt(norms.data()[i]);

    Array<Complex> result_x({n, count}), result_y({n, count});
    std::fill_n(result_x.mutable_data(), result_x.size(), Complex{});
    std::fill_n(result_y.mutable_data(), result_y.size(), Complex{});
    auto rx = result_x.mutable_unchecked<2>(), ry = result_y.mutable_unchecked<2>();
    for (int j = 0; j < out.n_loc(); ++j) {
        const int k = index(j);
        for (int i = 0; i < out.m_loc(); ++i) {
            const size_t p = i + size_t(j) * out.lld();
            const int row = out.indx_l2g_r(i);
            rx(row, k) = reverse ? std::conj(y[p]) : x[p];
            ry(row, k) = reverse ? std::conj(x[p]) : y[p];
        }
    }
    in.sum_tiles(result_x);
    if (!tda) in.sum_tiles(result_y);
    return py::make_tuple(omega, result_x, result_y, norms);
}
} // namespace

py::tuple solve_distributed(const Input& in, Desc& pair,
                            const py::tuple& blocks, const py::tuple& opposite,
                            const Array<double>& gaps, const Array<double>& opposite_gaps,
                            int factor, bool tda, bool both, int nstates) {
    const int n = pair.m(), block = pair.mb();
    if (nstates == -1) nstates = n;
    Hamiltonian h;
    Tile bm;
    in.read_blocks([&] {
        if (nstates <= 0 || nstates > n || (!tda && n > INT_MAX / 2))
            throw py::value_error("Invalid BSE state count or dimension");
        if (blocks.size() != 4 || opposite.size() != 4 || factor < 0 || factor > 2 || (tda && both))
            throw py::value_error("Invalid BSE kernel selection");
        h.a = assemble(blocks, 0, factor, pair, &gaps);
        if (!tda) {
            h.am = assemble(opposite, 0, factor, pair, &opposite_gaps);
            h.b = assemble(blocks, 2, factor, pair);
            bm = assemble(opposite, 2, factor, pair);
        }
    });
    check_pair(h.a, h.a, pair, true);
    if (!tda) {
        check_pair(h.am, h.am, pair, true);
        check_pair(h.b, bm, pair, false);
        Tile().swap(bm);
    }
    auto ds = librpa_int::api::get_dataset_instance(in.handler.get());
    Desc full(ds->blacs_h), out(ds->blacs_h);
    if (out.init(n, nstates, block, block, 0, 0) != 0 ||
        (!tda && full.init(2*n, 2*n, block, block, 0, 0) != 0))
        throw std::runtime_error("Failed to initialize ELPA matrix descriptors");
    libbse::EigenSolution solution;
    std::vector<double> negative;
    {
        // The native routines consume their input. Retain the local matrices
        // for residuals without touching the cached single-channel kernels.
        auto work = h;
        solution = tda ? libbse::solve_tda_elpa(work.a, pair, nstates)
                       : libbse::solve_full_finite_q_elpa(work.a, work.am, work.b, pair, full,
                                                           nstates, both ? &negative : nullptr);
    }
    auto positive = states(in, h, pair, tda ? pair : full, out, solution, solution.energies_ry,
                           tda, false);
    if (!both) return py::make_tuple(positive);
    return py::make_tuple(positive, states(in, h, pair, full, out, solution, negative, false, true));
}
} // namespace mbpt
