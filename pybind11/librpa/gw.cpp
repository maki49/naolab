#include "input.h"
#include <api/instance_manager.h>

namespace mbpt {
using namespace pybind11::literals;

static void initialize() {
    int initialized, finalized, size;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (!initialized || finalized) throw std::runtime_error("An active MPI session is required");
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 1) throw std::runtime_error("The dense GW/BSE bindings require one MPI rank");
    int threading;
    MPI_Query_thread(&threading);
    if (threading < MPI_THREAD_MULTIPLE)
        throw std::runtime_error("LibRI requires MPI_THREAD_MULTIPLE");
    static bool active = false;
    if (!active) {
        librpa_set_output_level(LIBRPA_VERBOSE_SILENT);
        librpa_init_global(LIBRPA_SWITCH_OFF, "stdout", LIBRPA_SWITCH_OFF);
        py::module_::import("atexit").attr("register")(py::cpp_function([] {
            int done;
            MPI_Finalized(&done);
            if (!done) librpa_finalize_global();
        }));
        active = true;
    }
}

Input::Input(const py::dict& data, const py::dict& cs) {
    ao = data["ao"].cast<std::vector<int>>();
    aux = data["aux"].cast<std::vector<int>>();
    const int nat = ao.size();
    const auto mesh = data["mesh"].cast<Cell>();
    const auto energies = data["energies"].cast<Array<double>>();
    no = data["nocc"].cast<int>();
    if (energies.ndim() != 2 || no < 1 || no >= energies.shape(1)
        || nat == 0 || ao.size() != aux.size() || cs.empty()
        || *std::min_element(ao.begin(), ao.end()) < 1
        || *std::min_element(aux.begin(), aux.end()) < 1)
        throw py::value_error("Invalid occupied, band, AO or auxiliary sizes");
    nk = energies.shape(0);
    nb = energies.shape(1);
    const auto total = std::accumulate(ao.begin(), ao.end(), 0LL);
    if (total > INT_MAX || std::accumulate(aux.begin(), aux.end(), 0LL) > INT_MAX
        || 1LL * nk * nb > INT_MAX)
        throw py::value_error("Too many basis functions or states for LibRPA");
    const int nao = static_cast<int>(total);
    if (nk < 1 || nb > nao || *std::min_element(mesh.begin(), mesh.end()) < 1
        || 1LL * mesh[0] * mesh[1] > nk || 1LL * mesh[0] * mesh[1] * mesh[2] != nk)
        throw py::value_error("Expected a full k mesh and nbands <= nao");
    const auto lattice = checked<double>(data["lattice"], {3, 3}, "lattice");
    const auto recip = checked<double>(data["reciprocal"], {3, 3}, "reciprocal");
    const auto k = checked<double>(data["kcart"], {nk, 3}, "kcart");
    const auto sites = checked<double>(data["sites"], {nat, 3}, "sites");
    const auto species = checked<int>(data["species"], {nat}, "species");
    const auto wfc = checked<Complex>(data["wfc"], {nk, nb, nao}, "wfc");
    indices.resize(nk);
    std::iota(indices.begin(), indices.end(), 0);
    std::vector<double> occ(nk * nb, 0.);
    double homo = energies.at(0, no - 1), lumo = energies.at(0, no);
    for (int ik : indices) {
        std::fill_n(occ.begin() + ik * nb, no, 2.);
        homo = std::max(homo, energies.at(ik, no - 1));
        lumo = std::min(lumo, energies.at(ik, no));
    }
    const auto bounds = std::minmax_element(energies.data(), energies.data() + energies.size());
    span = *bounds.second - *bounds.first;
    gap = lumo - homo;
    if (!(gap > 0) || !std::isfinite(span)) throw py::value_error("LibRPA needs insulating bands");
    initialize();
    handler.reset(librpa_create_handler(MPI_COMM_WORLD));
    auto* h = handler.get();
    librpa_set_scf_dimension(h, 1, nk, nb, nao);
    librpa_set_wg_ekb_efermi(h, 1, nk, nb, occ.data(), energies.data(), (homo + lumo) / 2);
    librpa_set_latvec_and_G(h, lattice.data(), recip.data());
    librpa_set_atoms(h, nat, species.data(), sites.data());
    librpa_set_kgrids_kvec(h, mesh[0], mesh[1], mesh[2], nk, k.data(), nullptr);
    librpa_set_kq_mapping(h, nk, indices.data());
    const std::vector<size_t> nao_i(ao.begin(), ao.end()), naux_i(aux.begin(), aux.end());
    librpa_set_ao_basis_wfc(h, nat, nao_i.data());
    librpa_set_ao_basis_aux(h, nat, naux_i.data());
    for (int ik : indices)
        librpa_set_wfc_packed(h, 0, ik, nb, nao, reinterpret_cast<const double*>(wfc.data(ik)));
    for (auto item : cs) {
        auto [i, j, cell] = item.first.cast<Key>();
        const auto c = checked<double>(item.second, {aux.at(i), ao.at(i), ao.at(j)}, "C");
        // pyabacus stores (mu,i,j), LibRPA's C input expects (i,j,mu).
        const auto ijm = c.attr("transpose")(1, 2, 0).cast<Array<double>>();
        librpa_set_lri_coeff(h, LIBRPA_ROUTING_LIBRI, i, j, ao[i], ao[j], aux[i], cell.data(), ijm.data());
    }
}

Input::Input(const py::dict& data, const py::dict& cs, py::array vq) : Input(data, cs) {
    const auto v = checked<Complex>(vq, {nk, naux(), naux()}, "V(q)");
    auto* h = handler.get();
    for (int k : indices) {
        int row = 0;
        for (size_t i = 0; i < aux.size(); ++i) {
            int col = 0;
            for (size_t j = 0; j < aux.size(); ++j) {
                const int m = aux[i], n = aux[j];
                std::vector<Complex> block(size_t(m) * n);
                for (int a = 0; a < m; ++a)
                    std::copy_n(v.data(k, row + a, col), n, block.data() + size_t(a) * n);
                librpa_set_aux_cut_coulomb_k_atom_pair_packed(h, k, i, j, m, n,
                    reinterpret_cast<const double*>(block.data()), 0.);
                col += n;
            }
            row += aux[i];
        }
    }
}

LibrpaOptions Input::options(int nfreq, double minimax_emax) const {
    if (nfreq < 6 || nfreq > 34 || nfreq % 2)
        throw py::value_error("Expected an even minimax grid size from 6 to 34");
    LibrpaOptions opts;
    librpa_init_options(&opts);
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
    opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
    opts.nfreq = nfreq;
    // A single transition collapses the default GreenX fit interval to a point.
    // Give narrow spectra room for the time/frequency transform and W poles.
    opts.minimax_emax = minimax_emax > 0 ? minimax_emax : std::max(span, 16 * gap);
    if (!std::isfinite(opts.minimax_emax) || opts.minimax_emax < span || opts.minimax_emax <= gap)
        throw py::value_error("The minimax upper bound must span the spectrum and exceed the gap");
    opts.use_fullcoul_eps = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_wc = LIBRPA_SWITCH_OFF;
    return opts;
}

static py::dict g0w0(Input& in, py::array vxc, int nfreq, double minimax_emax) {
    auto* h = in.handler.get();
    const int nk = in.nk, nb = in.nb;
    auto xc = checked<double>(vxc, {nk, nb}, "vxc");
    auto opts = in.options(nfreq, minimax_emax);
    opts.n_params_anacon = nfreq;
    opts.qpe_solver_thres = 1.e-9;
    Array<double> exx({nk, nb}), re({nk, nb}), im({nk, nb}), qp({nk, nb});
    // Dynamic response and self-energy objects borrow the grid. Release them
    // before the next (possibly different) grid, even on a failed GW solve.
    struct Cleanup {
        librpa_int::Dataset& ds;
        ~Cleanup() { ds.invalidate_compute_objects(); }
    } cleanup{*librpa_int::api::get_dataset_instance(h)};
    in.grid_nfreq = 0;
    librpa_build_exx(h, &opts);
    librpa_get_exx_pot_kgrid(h, &opts, 1, nk, in.indices.data(), 0, nb, exx.mutable_data());
    librpa_build_g0w0_sigma(h, &opts);
    librpa_get_g0w0_qpe_kgrid(h, &opts, 1, nk, in.indices.data(), 0, nb, xc.data(), exx.data(),
                               re.mutable_data(), im.mutable_data(), qp.mutable_data());
    in.grid_nfreq = nfreq;
    in.grid_emax = opts.minimax_emax;
    return py::dict("exx"_a=exx, "sigc_re"_a=re, "sigc_im"_a=im, "qp"_a=qp);
}

PYBIND11_MODULE(mbpt, m) {
    DatasetClass dataset(m, "Dataset", "Fixed KS, RI and Coulomb input shared by GW, screening and BSE.");
    dataset.def(py::init<const py::dict&, const py::dict&, py::array>(), "data"_a, "cs"_a, "vq"_a)
           .def("g0w0", &g0w0, "vxc"_a, "nfreq"_a=16, "minimax_emax"_a=-1.);
    bind_screening(m, dataset);
    m.def("g0w0", [](const py::dict& data, const py::dict& cs, py::array vq, py::array vxc,
                      int nfreq, double emax) {
        Input in(data, cs, vq);
        return g0w0(in, vxc, nfreq, emax);
    }, "data"_a, "cs"_a, "vq"_a, "vxc"_a, "nfreq"_a=16, "minimax_emax"_a=-1.,
          "Diagonal one-shot GW on a full mesh. All energies in Hartree.");
#ifdef PYLRI_BSE
    bind_bse(m, dataset);
#endif
}
} // namespace mbpt
