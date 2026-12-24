#include "input.h"
#include <api/instance_manager.h>
#include <mpi/base_mpi.h>
#include <cstring>
#include <limits>

namespace mbpt {
using namespace pybind11::literals;

static void initialize() {
    int initialized, finalized;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (!initialized || finalized) throw std::runtime_error("An active MPI session is required");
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
    initialize();
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    partitioned = data.contains("partitioned") && data["partitioned"].cast<bool>();
    ao = data["ao"].cast<std::vector<int>>();
    aux = data["aux"].cast<std::vector<int>>();
    const int nat = ao.size();
    const auto mesh = data["mesh"].cast<Cell>();
    const auto energies = data["energies"].cast<Array<double>>();
    no = data["nocc"].cast<int>();
    if (energies.ndim() != 2 || no < 1 || no >= energies.shape(1)
        || nat == 0 || ao.size() != aux.size()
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
    const auto coefficients = data["wfc"].cast<py::array>();
    const bool spinor = coefficients.ndim() == 4;
    const int components = spinor ? 2 : 1;
    if (nk < 1 || nb > components * total || *std::min_element(mesh.begin(), mesh.end()) < 1
        || 1LL * mesh[0] * mesh[1] > nk || 1LL * mesh[0] * mesh[1] * mesh[2] != nk)
        throw py::value_error("Expected a full k mesh and nbands <= components * nao");
    const auto lattice = checked<double>(data["lattice"], {3, 3}, "lattice");
    const auto recip = checked<double>(data["reciprocal"], {3, 3}, "reciprocal");
    const auto k = checked<double>(data["kcart"], {nk, 3}, "kcart");
    const auto sites = checked<double>(data["sites"], {nat, 3}, "sites");
    const auto species = checked<int>(data["species"], {nat}, "species");
    const auto wfc = spinor ? checked<Complex>(coefficients, {nk, 2, nb, nao}, "wfc")
                            : checked<Complex>(coefficients, {nk, nb, nao}, "wfc");
    indices.resize(nk);
    std::iota(indices.begin(), indices.end(), 0);
    std::vector<double> occ(nk * nb, 0.);
    double homo = energies.at(0, no - 1), lumo = energies.at(0, no);
    for (int ik : indices) {
        std::fill_n(occ.begin() + ik * nb, no, spinor ? 1. : 2.);
        homo = std::max(homo, energies.at(ik, no - 1));
        lumo = std::min(lumo, energies.at(ik, no));
    }
    const auto bounds = std::minmax_element(energies.data(), energies.data() + energies.size());
    span = *bounds.second - *bounds.first;
    gap = lumo - homo;
    if (!(gap > 0) || !std::isfinite(span)) throw py::value_error("LibRPA needs insulating bands");
    aux_offsets.resize(nat + 1);
    std::partial_sum(aux.begin(), aux.end(), aux_offsets.begin() + 1);
    handler.reset(librpa_create_handler(MPI_COMM_WORLD));
    auto* h = handler.get();
    // Both spinor components share the band energies, occupations and spatial RI basis.
    librpa_set_scf_dimension(h, 1, nk, nb, nao, components);
    librpa_set_wg_ekb_efermi(h, 1, nk, nb, occ.data(), energies.data(), (homo + lumo) / 2);
    librpa_set_latvec_and_G(h, lattice.data(), recip.data());
    librpa_set_atoms(h, nat, species.data(), sites.data());
    librpa_set_kgrids_kvec(h, mesh[0], mesh[1], mesh[2], nk, k.data(), nullptr);
    librpa_set_kq_mapping(h, nk, indices.data());
    const std::vector<size_t> nao_i(ao.begin(), ao.end()), naux_i(aux.begin(), aux.end());
    librpa_set_ao_basis_wfc(h, nat, nao_i.data());
    librpa_set_ao_basis_aux(h, nat, naux_i.data());
    for (int ik : indices) {
        if (spinor)
            librpa_set_wfc_spinor_packed(h, ik, nb, nao,
                reinterpret_cast<const double*>(wfc.data(ik, 0)),
                reinterpret_cast<const double*>(wfc.data(ik, 1)));
        else
            librpa_set_wfc_packed(h, 0, ik, nb, nao, reinterpret_cast<const double*>(wfc.data(ik)));
    }
    read_blocks([&] {
        if (cs.empty() && (!partitioned || size == 1))
            throw py::value_error("Missing RI coefficients");
        for (auto item : cs) {
            auto [i, j, cell] = item.first.cast<Key>();
            const auto c = checked<double>(item.second, {aux.at(i), ao.at(i), ao.at(j)}, "C");
            // LibRI redistributes uniquely owned C blocks to each contraction.
            if (!partitioned && i % size != rank) continue;
            // pyabacus stores (mu,i,j), LibRPA's C input expects (i,j,mu).
            const auto ijm = c.attr("transpose")(1, 2, 0).cast<Array<double>>();
            librpa_set_lri_coeff(h, LIBRPA_ROUTING_LIBRI, i, j, ao[i], ao[j], aux[i], cell.data(), ijm.data());
        }
    });
}

Input::Input(const py::dict& data, const py::dict& cs, py::array vq) : Input(data, cs) {
    const auto v = checked<Complex>(vq, {nk, naux(), naux()}, "V(q)");
    auto* h = handler.get();
    auto ds = librpa_int::api::get_dataset_instance(h);
    // Use LibRPA's own upper-triangle distribution. Each atom pair owns
    // every q so that the EXX Fourier transform can be done locally.
    // Query the local pairs without the all-rank metadata exchange:
    // GW (or static screening if called first) initializes that table.
    const auto& grid = ds->blacs_h;
    const auto pairs = librpa_int::dispatch_upper_triangular_tasks(
        static_cast<int>(aux.size()), grid.myid, grid.nprows, grid.npcols, grid.myprow, grid.mypcol);
    for (const auto& [i, j] : pairs) {
        const int m = aux[i], n = aux[j];
        std::vector<Complex> block(size_t(m) * n);
        for (int k : indices) {
            for (int a = 0; a < m; ++a)
                std::copy_n(v.data(k, aux_offsets[i] + a, aux_offsets[j]), n, block.data() + size_t(a) * n);
            librpa_set_aux_cut_coulomb_k_atom_pair_packed(h, k, i, j, m, n,
                reinterpret_cast<const double*>(block.data()), 0.);
        }
    }
}

void Input::sum_tiles(Array<Complex>& array) const {
    if (size == 1) return;
    auto* data = array.mutable_data();
    for (py::ssize_t offset = 0; offset < array.size();) {
        const int count = std::min<py::ssize_t>(INT_MAX, array.size() - offset);
        MPI_Allreduce(MPI_IN_PLACE, data + offset, count, MPI_C_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD);
        offset += count;
    }
}

LibrpaOptions Input::options(int nfreq, double minimax_emax) const {
    if (nfreq < 6 || nfreq > 34 || nfreq % 2)
        throw py::value_error("Expected an even minimax grid size from 6 to 34");
    LibrpaOptions opts;
    librpa_init_options(&opts);
#ifdef PYLRI_BSE_ELPA
    // Enabling ELPA in LibRPA also changes its GW default. Keep the same
    // Coulomb eigensolver as static_wq, independent of the BSE solver.
    std::strcpy(opts.eigensolver_method, "scalapack");
#endif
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
    // The native GW builder also prepares exchange. Starting with a
    // separate EXX build would repeat the atom-pair setup and collectives.
    librpa_build_g0w0_sigma(h, &opts);
    // The getters accept a local k list. Do the analytic continuation and
    // quasiparticle iteration only once per state, including when size > nk.
    std::vector<int> counts(in.size), offsets(in.size);
    for (int r = 0; r < in.size; ++r) {
        counts[r] = nb * (nk / in.size + (r < nk % in.size));
        offsets[r] = nb * ((nk / in.size) * r + std::min(r, nk % in.size));
    }
    const int start = offsets[in.rank], local = counts[in.rank] / nb;
    const auto* iks = in.indices.data() + start / nb;
    auto arrays = {&exx, &re, &im, &qp};
    for (auto* a : arrays)
        std::fill_n(a->mutable_data() + start, counts[in.rank], std::numeric_limits<double>::quiet_NaN());
    librpa_get_exx_pot_kgrid(h, &opts, 1, local, iks, 0, nb, exx.mutable_data() + start);
    librpa_get_g0w0_qpe_kgrid(h, &opts, 1, local, iks, 0, nb, xc.data() + start, exx.data() + start,
                             re.mutable_data() + start, im.mutable_data() + start, qp.mutable_data() + start);
    if (in.size > 1)
        for (auto* a : arrays)
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, a->mutable_data(), counts.data(), offsets.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
    in.grid_nfreq = nfreq;
    in.grid_emax = opts.minimax_emax;
    return py::dict("exx"_a=exx, "sigc_re"_a=re, "sigc_im"_a=im, "qp"_a=qp);
}

PYBIND11_MODULE(mbpt, m) {
    m.attr("mpi") = true;
    m.attr("spinor_gw") = true;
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
