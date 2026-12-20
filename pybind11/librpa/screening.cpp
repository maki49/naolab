#include "input.h"
#include <api/dataset_helper.h>
#include <api/instance_manager.h>
#include <core/epsilon.h>

namespace mbpt {

static Array<Complex> static_wq(Input& in, int nfreq, double minimax_emax) {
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
    Array<Complex> w({in.nk, n, n});
    auto out = w.mutable_unchecked<3>();
    const auto restore = [&](const auto& blocks) {
        const auto& at_zero = blocks.at(0.);
        for (int k : in.indices) {
            const auto& tile = at_zero.at(ds->pbc.klist.at(k));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    out(k, i, j) = tile(i, j);
        }
    };
    if (!wc.real_q.empty()) restore(wc.real_q);
    else restore(wc.complex_q);
    // Restore V from the same owned blocks used for screening. No Python
    // buffer is borrowed, and callers may discard the original dense V(q).
    int row = 0;
    for (size_t a = 0; a < in.aux.size(); ++a) {
        int col = 0;
        for (size_t b = 0; b < in.aux.size(); ++b) {
            const auto& bare = ds->vq_cut.at(a).at(b);
            for (int k : in.indices) {
                const auto& block = *bare.at(ds->pbc.klist.at(k));
                for (int i = 0; i < in.aux[a]; ++i)
                    for (int j = 0; j < in.aux[b]; ++j)
                        out(k, row + i, col + j) += block(i, j);
            }
            col += in.aux[b];
        }
        row += in.aux[a];
    }
    return w;
}

void bind_screening(py::module_& m, DatasetClass& dataset) {
    dataset.def("static_wq", &static_wq, py::arg("nfreq")=16, py::arg("minimax_emax")=-1.);
    m.def("static_wq", [](const py::dict& data, const py::dict& cs, py::array vq, int nfreq, double emax) {
        Input in(data, cs, vq);
        return static_wq(in, nfreq, emax);
    }, py::arg("data"), py::arg("cs"), py::arg("vq"),
          py::arg("nfreq")=16, py::arg("minimax_emax")=-1.,
          "Static W(q,0)=V(q)+Wc(q,0) in Ha, shape (nq,naux,naux) in input mesh order. "
          "nfreq sets the minimax quadrature size for the zero-frequency time integral.");
}

} // namespace mbpt
