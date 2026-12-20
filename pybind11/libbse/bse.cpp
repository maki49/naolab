#include "../librpa/input.h"
#include <api/instance_manager.h>
#include <bse/molecular_lri.h>
#include <RI/ri/Cell_Nearest.h>
#include <optional>

namespace mbpt {
using Nearest = RI::Cell_Nearest<int, int, 3, double, 3>;

static libbse::TensorMap<Complex> interaction(const py::dict& blocks, const std::vector<int>& aux,
                                             const Nearest* nearest = nullptr) {
    if (blocks.empty()) throw py::value_error("Missing interaction blocks");
    libbse::TensorMap<Complex> result;
    for (auto item : blocks) {
        auto [i, j, cell] = item.first.cast<Key>();
        auto v = checked<Complex>(item.second, {aux.at(i), aux.at(j)}, "interaction");
        RI::Tensor<Complex> tensor({size_t(aux[i]), size_t(aux[j])});
        std::copy_n(v.data(), v.size(), tensor.ptr());
        if (nearest) {
            double distance = 0.;
            cell = nearest->cell_nearest_direction(i, j, cell, distance);
        }
        if (!result[i].emplace(libbse::AtomCell{j, cell}, std::move(tensor)).second)
            throw py::value_error("Duplicate W block after minimum-image mapping");
    }
    return result;
}

static py::tuple kernels(Input& in, const py::dict& vs,
                         const py::dict& ws, const std::string& log_dir,
                         std::array<double, 3> q, std::optional<Cell> w_mesh) {
    // This is the same Dataset and SCF-as-band layout used by LibRPA's
    // file_reader.hpp. The C API alone does not expose it to MolecularLri.
    auto ds = librpa_int::api::get_dataset_instance(in.handler.get());
    if (ds->kfrac_band_list.empty()) {
        ds->mf_band = ds->mf;
        ds->kfrac_band_list = ds->pbc.kfrac_list;
    }
    libbse::InputParameters opts;
    opts.nocc = in.no;
    opts.nvirt = in.nb - in.no;
    opts.output_dir = log_dir;
    Nearest nearest;
    if (w_mesh) {
        for (int d = 0; d < 3; ++d)
            if ((*w_mesh)[d] <= 0 || ds->pbc.period_array[d] % (*w_mesh)[d])
                throw py::value_error("w_mesh must divide the fine k mesh along all axes");
        // Match LibBSE's coarse W(R) minimum-image convention. The fine
        // grid still determines the orbitals, RI coefficients and bare V.
        std::map<int, std::array<double, 3>> positions;
        for (const auto& [i, r] : ds->atoms.coords) positions[i] = {r.x, r.y, r.z};
        nearest.init(positions, ds->pbc.latvec_array, *w_mesh);
        opts.bse_w_boundary_average = true;
    }
#if __has_include(<bse/exciton_momentum.h>)
    opts.bse_q = q;
#else
    if (q != std::array<double, 3>{})
        throw py::value_error("This LibBSE checkout lacks finite-Q kernels");
    if (log_dir.empty()) throw py::value_error("This LibBSE checkout requires a log directory");
#endif
    if (1LL * in.nk * opts.nocc * opts.nvirt > INT_MAX)
        throw py::value_error("Too many transitions for a LibBSE matrix descriptor");
    libbse::QuasiparticleBands bands;
    bands.nk = in.nk;
    bands.nbands = in.nb;
    libbse::MolecularLri molecular(*ds, opts, bands);
    if (w_mesh) molecular.set_screened_period(*w_mesh);
    libbse::TensorMap<Complex> coefficients;
    for (const auto& [i, pairs] : ds->cs_data.data_libri)
        for (const auto& [key, c] : pairs)
            coefficients[i][{int(key.first), key.second}] = RI::Global_Func::convert<Complex>(c);
    auto bare = interaction(vs, in.aux);
    auto screened = interaction(ws, in.aux, w_mesh ? &nearest : nullptr);
    molecular.initialize(coefficients, bare, screened);

    const int dim = in.nk * opts.nocc * opts.nvirt;
    librpa_int::ArrayDesc desc(ds->blacs_h);
    if (desc.init(dim, dim, 1, 1, 0, 0) != 0)
        throw std::runtime_error("Failed to create BSE matrix descriptor");
    auto make_matrix = [&](auto add) {
        std::vector<Complex> buffer(size_t(dim) * dim);
        // LibBSE includes 2/Nk (Ry). Return the unweighted spin kernels in Ha.
        (molecular.*add)(buffer, desc, 0.5);
        Array<Complex> matrix({dim, dim});
        for (int j = 0; j < dim; ++j)
            for (int i = 0; i < dim; ++i)
                matrix.mutable_at(i, j) = buffer[i + size_t(j) * dim];
        return matrix;
    };
    using LRI = libbse::MolecularLri;
    auto xa = make_matrix(&LRI::add_hartree_a);
    auto da = make_matrix(&LRI::add_screened_a);
    auto xb = make_matrix(&LRI::add_hartree_b);
    auto db = make_matrix(&LRI::add_screened_b);
    return py::make_tuple(xa, da, xb, db);
}

void bind_bse(py::module_& m, DatasetClass& dataset) {
#if __has_include(<bse/exciton_momentum.h>)
    m.attr("finite_q") = true;
#else
    m.attr("finite_q") = false;
#endif
    dataset.def("bse_kernels", &kernels, py::arg("vs"), py::arg("ws"), py::arg("log_dir")="",
                py::arg("q")=std::array<double, 3>{}, py::arg("w_mesh")=py::none());
    m.def("bse_kernels", [](const py::dict& data, const py::dict& cs, const py::dict& vs,
                            const py::dict& ws, const std::string& log, std::array<double, 3> q,
                            std::optional<Cell> mesh) {
        Input in(data, cs);
        return kernels(in, vs, ws, log, q, mesh);
    }, py::arg("data"), py::arg("cs"), py::arg("vs"),
          py::arg("ws"), py::arg("log_dir") = "", py::arg("q") = std::array<double, 3>{},
          py::arg("w_mesh") = py::none(),
          "LibBSE (exchange A, direct A, exchange B, direct B) in Hartree, indexed by (k,v,c). "
          "Q is fractional. Supply w_mesh for coarse W(R) with boundary phase averaging.");
}
} // namespace mbpt
