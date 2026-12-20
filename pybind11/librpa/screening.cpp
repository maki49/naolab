#include "input.h"
#include <api/dataset_helper.h>
#include <api/instance_manager.h>
#include <core/epsilon.h>

namespace mbpt {

static Array<Complex> static_wq(const py::dict& data, const py::dict& cs, py::array vq,
                                int nfreq, double minimax_emax) {
    Input in(data, cs);
    const int n = in.naux();
    auto v = checked<Complex>(vq, {in.nk, n, n}, "V(q)");
    auto opts = in.configure_screening(v, nfreq, minimax_emax);
    auto ds = librpa_int::api::get_dataset_instance(in.handler.get());
    librpa_int::initialize_ds_global_ddla(*ds, opts);
    librpa_int::initialize_ds_tfgrids(*ds, opts);
    librpa_int::initialize_ds_atpairs_local(*ds, opts.parallel_routing);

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
    const auto bare = v.unchecked<3>();
    auto out = w.mutable_unchecked<3>();
    const auto restore = [&](const auto& blocks) {
        const auto& at_zero = blocks.at(0.);
        for (int k : in.indices) {
            const auto& tile = at_zero.at(ds->pbc.klist.at(k));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    out(k, i, j) = bare(k, i, j) + tile(i, j);
        }
    };
    if (!wc.real_q.empty()) restore(wc.real_q);
    else restore(wc.complex_q);
    return w;
}

void bind_screening(py::module_& m) {
    m.def("static_wq", &static_wq, py::arg("data"), py::arg("cs"), py::arg("vq"),
          py::arg("nfreq")=16, py::arg("minimax_emax")=-1.,
          "Static W(q,0)=V(q)+Wc(q,0) in Ha, shape (nq,naux,naux) in input mesh order. "
          "nfreq sets the minimax quadrature size for the zero-frequency time integral.");
}

} // namespace mbpt
