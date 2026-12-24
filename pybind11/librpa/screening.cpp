#include "screening.h"
#include <cmath>
#include <api/dataset_helper.h>
#include <api/instance_manager.h>
#include <core/epsilon.h>

namespace mbpt {
namespace {

int first_row(const Input& in, int rank) {
    const int n = in.naux();
    return (n / in.size) * rank + std::min(rank, n % in.size);
}

// Bound each reduction buffer to 16 MiB (or one row) and keep MPI
// counts and displacements in range even for a large auxiliary basis.
template<class Visit>
void row_panels(const Input& in, Visit visit) {
    const int n = in.naux(), height = std::max(1, (1 << 20) / n);
    std::vector<int> counts(in.size), offsets(in.size);
    for (int begin = 0; begin < n;) {
        const int end = begin + std::min(height, n - begin);
        int row = begin;
        for (int r = 0; r < in.size; ++r) {
            const int next = std::clamp(first_row(in, r+1), begin, end);
            counts[r] = n * (next - row);
            offsets[r] = n * (row - begin);
            row = next;
        }
        const size_t pos = counts[in.rank] ? size_t(std::max(0, begin - first_row(in, in.rank))) * n : 0;
        visit(begin, end, pos, counts, offsets);
        begin = end;
    }
}

void gather_rows(const Input& in, const Complex* slice, Complex* out) {
    row_panels(in, [&](int begin, int, size_t pos, const auto& counts, const auto& offsets) {
        MPI_Allgatherv(counts[in.rank] ? slice + pos : nullptr, counts[in.rank], MPI_C_DOUBLE_COMPLEX,
                       out + size_t(begin)*in.naux(), counts.data(), offsets.data(),
                       MPI_C_DOUBLE_COMPLEX, MPI_COMM_WORLD);
    });
}

} // namespace

StaticScreening::StaticScreening(std::shared_ptr<Input> input, int nfreq, double minimax_emax)
    : owner(std::move(input)) {
    auto& in = *owner;
    const int n = in.naux();
    auto opts = in.options(nfreq, minimax_emax);
    auto ds = librpa_int::api::get_dataset_instance(in.handler.get());
    if (!in.grid_nfreq) {
        librpa_int::initialize_ds_global_ddla(*ds, opts);
        librpa_int::initialize_ds_atpairs_local(*ds, opts.parallel_routing);
    }
    if (in.grid_nfreq != nfreq || in.grid_emax != opts.minimax_emax) {
        in.grid_nfreq = 0;
        librpa_int::initialize_ds_tfgrids(*ds, opts);
        in.grid_nfreq = nfreq;
        in.grid_emax = opts.minimax_emax;
    }

    // Use LibRPA's static time integral, as in output_chi0_static, without
    // going through its export, file reader or dynamic self-energy path.
    librpa_int::TFGrids grid;
    grid.generate_static_export(ds->tfg);
    auto chi = librpa_int::create_ds_chi0(*ds, opts, false, ds->basis_aux, grid);
    chi->build(opts.parallel_routing, LIBRPA_METHOD_SPACE_TIME, ds->cs_data, ds->atpairs_local,
               ds->basis_aux, ds->sinvS, ds->blacs_h);

    // Only row zero of the static transform is meaningful. Chi0 borrows
    // grid, so restrict it to the single zero node before screening.
    const auto nodes = grid.get_freq_nodes();
    auto responses = chi->take_chi0_q();
    if (nodes.at(0) != 0. || !responses.count(0.) ||
        responses.at(0.).size() != static_cast<size_t>(in.nk))
        throw std::runtime_error("LibRPA did not produce a zero-frequency response");
    for (double omega : nodes)
        if (omega != 0.) responses.erase(omega);
    chi->swap_chi0_q(responses);
    // TFGrids::reset value-initializes its frequency nodes to zero.
    grid.reset(1);
    if (grid.get_freq_nodes().at(0) != 0.)
        throw std::runtime_error("Expected LibRPA's single zero-frequency grid");

    // Same truncated interaction in the dielectric matrix and both outer
    // factors. Wc is returned as real Gamma or complex multi-k BLACS tiles.
    auto wc = librpa_int::compute_Wc_freq_q(*chi, ds->vq_cut, ds->vq_cut,
        opts.sqrt_coulomb_threshold, false, opts.option_dielect_func, {}, nullptr,
        ds->blacs_h, ds->desc_abf);
    const auto& desc = ds->desc_abf;
    // Each q mixes BLACS Wc tiles and upper-triangular atom blocks of V.
    // Reduce them to the same row owners without replicating the q mesh.
    first = first_row(in, in.rank);
    rows = first_row(in, in.rank + 1) - first;
    const size_t stride = size_t(rows) * n;
    local.resize(stride * in.nk);
    std::vector<int> row(desc.m_loc()), col(desc.n_loc());
    for (int i = 0; i < desc.m_loc(); ++i) row[i] = desc.indx_l2g_r(i);
    for (int j = 0; j < desc.n_loc(); ++j) col[j] = desc.indx_l2g_c(j);
    std::vector<Complex> buffer, adjoint;
    int valid = 1;
    for (int k : in.indices) {
        const auto& q = ds->pbc.klist.at(k);
        const auto& f = ds->pbc.kfrac_list.at(k);
        qfrac.push_back({f.x, f.y, f.z});
        row_panels(in, [&](int begin, int end, size_t pos, const auto& counts, const auto&) {
            const int count = counts[in.rank];
            adjoint.resize(std::max(1, count));
            Complex* slice = count ? local.data() + k*stride + pos : adjoint.data();
            // Pack the transpose from the source tiles too. This checks
            // Hermiticity without exchanging whole rows between owners.
            for (bool transpose : {false, true}) {
                buffer.assign(size_t(end-begin)*n, Complex{});
                const auto restore = [&](const auto& blocks) {
                    const auto& tile = blocks.at(0.).at(q);
                    const auto& x = transpose ? col : row;
                    const auto& y = transpose ? row : col;
                    auto it = std::lower_bound(x.begin(), x.end(), begin);
                    for (; it != x.end() && *it < end; ++it) {
                        const int i = it - x.begin();
                        auto* dst = buffer.data() + size_t(*it-begin)*n;
                        for (size_t j = 0; j < y.size(); ++j)
                            dst[y[j]] = transpose ? tile(j, i) : tile(i, j);
                    }
                };
                if (!wc.real_q.empty()) restore(wc.real_q);
                else restore(wc.complex_q);
                for (const auto& pair : ds->atpairs_local) {
                    const int a = pair.first, b = pair.second;
                    const auto& block = *ds->vq_cut.at(a).at(b).at(q);
                    // The lower atom triangle is the adjoint of the upper.
                    const auto add = [&](bool lower) {
                        const bool flip = transpose != lower;
                        const int x = flip ? b : a, y = flip ? a : b;
                        const int start = std::max(begin, in.aux_offsets[x]);
                        const int stop = std::min(end, in.aux_offsets[x+1]);
                        for (int r = start; r < stop; ++r) {
                            auto* dst = buffer.data() + size_t(r-begin)*n + in.aux_offsets[y];
                            const int i = r - in.aux_offsets[x];
                            for (int j = 0; j < in.aux[y]; ++j) {
                                const auto value = flip ? block(j, i) : block(i, j);
                                dst[j] += lower ? std::conj(value) : value;
                            }
                        }
                    };
                    add(false);
                    if (a != b) add(true);
                }
                MPI_Reduce_scatter(buffer.data(), transpose ? adjoint.data() : slice, counts.data(),
                                   MPI_C_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD);
            }
            for (int i = 0; i < count; ++i) {
                const auto other = std::conj(adjoint[i]);
                if (!(std::abs(slice[i] - other) <= 1.e-9 * (1. + std::abs(other)))) valid = 0;
                slice[i] = .5 * (slice[i] + other);
            }
        });
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!valid) throw py::value_error("LibRPA W(q,0) is not Hermitian");
}

void StaticScreening::inverse(const Cell& cell, std::vector<Complex>& result) const {
    const size_t stride = size_t(rows) * owner->naux();
    result.assign(stride, Complex{});
    if (!stride) return;
    for (int k : owner->indices) {
        const auto& q = qfrac[k];
        const double dot = q[0]*cell[0] + q[1]*cell[1] + q[2]*cell[2];
        const auto phase = std::polar(1./owner->nk, -2.*std::acos(-1.)*dot);
        const auto* src = local.data() + k*stride;
        for (size_t i = 0; i < stride; ++i) result[i] += phase * src[i];
    }
}

void StaticScreening::gather_cell(const std::vector<Complex>& slice,
                                  std::vector<Complex>& matrix) const {
    const int n = owner->naux();
    matrix.resize(size_t(n)*n);
    gather_rows(*owner, slice.data(), matrix.data());
}

Array<Complex> StaticScreening::dense() const {
    const int n = owner->naux();
    const size_t stride = size_t(rows) * owner->naux();
    Array<Complex> w({owner->nk, n, n});
    for (int k : owner->indices)
        gather_rows(*owner, stride ? local.data()+k*stride : nullptr, w.mutable_data(k, 0, 0));
    return w;
}

void bind_screening(py::module_& m, DatasetClass& dataset) {
    py::class_<StaticScreening, std::shared_ptr<StaticScreening>>(m, "StaticScreening")
        .def("dense", &StaticScreening::dense, "Collectively materialize W(q,0) in Ha.")
        .def_readonly("first_row", &StaticScreening::first)
        .def_readonly("local_rows", &StaticScreening::rows);
    dataset.def("static_screening", [](std::shared_ptr<Input> in, int nfreq, double emax) {
        return std::make_shared<StaticScreening>(std::move(in), nfreq, emax);
    }, py::arg("nfreq")=16, py::arg("minimax_emax")=-1.,
       "Compute static screening and retain only this rank's auxiliary rows.");
    dataset.def("static_wq", [](std::shared_ptr<Input> in, int nfreq, double emax) {
        return StaticScreening(std::move(in), nfreq, emax).dense();
    }, py::arg("nfreq")=16, py::arg("minimax_emax")=-1.);
    m.def("static_wq", [](const py::dict& data, const py::dict& cs, py::array vq, int nfreq, double emax) {
        return StaticScreening(std::make_shared<Input>(data, cs, vq), nfreq, emax).dense();
    }, py::arg("data"), py::arg("cs"), py::arg("vq"),
          py::arg("nfreq")=16, py::arg("minimax_emax")=-1.,
          "Static W(q,0)=V(q)+Wc(q,0) in Ha, shape (nq,naux,naux) in input mesh order. "
          "nfreq sets the minimax quadrature size for the zero-frequency time integral.");
}

} // namespace mbpt
