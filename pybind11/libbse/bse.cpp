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

using LRI = libbse::MolecularLri;
using Momentum = std::array<double, 3>;
using Components = std::array<bool, 4>;
constexpr Components all_components{true, true, true, true};

// MolecularLri borrows the dataset, options and band layout. Their addresses
// must stay stable until the last kernel has been assembled.
struct BSE {
    std::shared_ptr<Input> owner;
    libbse::InputParameters opts;
    libbse::QuasiparticleBands bands;
    std::unique_ptr<LRI> molecular;
    librpa_int::ArrayDesc desc;
    int dim;

    BSE(std::shared_ptr<Input> input, const py::dict& vs, const py::dict& ws,
        const std::string& log_dir, Momentum q, std::optional<Cell> w_mesh, bool scan);
    BSE(const BSE&) = delete;
    BSE& operator=(const BSE&) = delete;
    py::tuple assemble(Components enabled = all_components);
};

BSE::BSE(std::shared_ptr<Input> input, const py::dict& vs, const py::dict& ws,
         const std::string& log_dir, Momentum q, std::optional<Cell> w_mesh, bool scan)
    : owner(std::move(input)),
      desc(librpa_int::api::get_dataset_instance(owner->handler.get())->blacs_h) {
    const auto& in = *owner;
    // This is the same Dataset and SCF-as-band layout used by LibRPA's
    // file_reader.hpp. The C API alone does not expose it to MolecularLri.
    auto ds = librpa_int::api::get_dataset_instance(in.handler.get());
    if (ds->kfrac_band_list.empty()) {
        ds->mf_band = ds->mf;
        ds->kfrac_band_list = ds->pbc.kfrac_list;
    }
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
    bands.nk = in.nk;
    bands.nbands = in.nb;
#ifdef LIBBSE_HAS_MOMENTUM_REUSE
    const auto scope = scan ? LRI::MomentumScope::all : LRI::MomentumScope::single;
    molecular = std::make_unique<LRI>(*ds, opts, bands, scope);
#else
    molecular = std::make_unique<LRI>(*ds, opts, bands);
#endif
    if (w_mesh) molecular->set_screened_period(*w_mesh);
    libbse::TensorMap<Complex> coefficients;
    for (const auto& [i, pairs] : ds->cs_data.data_libri)
        for (const auto& [key, c] : pairs)
            coefficients[i][{int(key.first), key.second}] = RI::Global_Func::convert<Complex>(c);
    auto bare = interaction(vs, in.aux);
    auto screened = interaction(ws, in.aux, w_mesh ? &nearest : nullptr);
    molecular->initialize(coefficients, bare, screened);

    dim = in.nk * opts.nocc * opts.nvirt;
    if (desc.init(dim, dim, 1, 1, 0, 0) != 0)
        throw std::runtime_error("Failed to create BSE matrix descriptor");
}

py::tuple BSE::assemble(Components enabled) {
    auto make_matrix = [&](bool enabled, auto add) -> py::object {
        if (!enabled) return py::none();
        std::vector<Complex> buffer(size_t(dim) * dim);
        // LibBSE includes 2/Nk (Ry). Return the unweighted spin kernels in Ha.
        (molecular.get()->*add)(buffer, desc, 0.5);
        Array<Complex> matrix({dim, dim});
        for (int j = 0; j < dim; ++j)
            for (int i = 0; i < dim; ++i)
                matrix.mutable_at(i, j) = buffer[i + size_t(j) * dim];
        return matrix;
    };
    auto xa = make_matrix(enabled[0], &LRI::add_hartree_a);
    auto da = make_matrix(enabled[1], &LRI::add_screened_a);
    auto xb = make_matrix(enabled[2], &LRI::add_hartree_b);
    auto db = make_matrix(enabled[3], &LRI::add_screened_b);
    return py::make_tuple(xa, da, xb, db);
}

void bind_bse(py::module_& m, DatasetClass& dataset) {
#if __has_include(<bse/exciton_momentum.h>)
    m.attr("finite_q") = true;
#else
    m.attr("finite_q") = false;
#endif
#ifdef LIBBSE_HAS_MOMENTUM_REUSE
    py::class_<BSE>(m, "BSE")
        .def("kernels", [](BSE& bse, Momentum q, Components components) {
            bse.molecular->set_momentum(q);
            return bse.assemble(components);
        }, py::arg("q")=Momentum{}, py::arg("components")=all_components,
        "Select (exchange A, direct A, exchange B, direct B). Skipped entries are None.");
    dataset.def("prepare_bse", [](std::shared_ptr<Input> in, const py::dict& vs,
                                  const py::dict& ws, std::optional<Cell> mesh) {
        return std::make_unique<BSE>(std::move(in), vs, ws, "", Momentum{}, mesh, true);
    }, py::arg("vs"), py::arg("ws"), py::arg("w_mesh")=py::none(),
       "Transform the RI coefficients once for a scan over exciton momenta.");
#endif
    dataset.def("bse_kernels", [](std::shared_ptr<Input> in, const py::dict& vs,
                                  const py::dict& ws, const std::string& log, Momentum q,
                                  std::optional<Cell> mesh) {
        return BSE(std::move(in), vs, ws, log, q, mesh, false).assemble();
    }, py::arg("vs"), py::arg("ws"), py::arg("log_dir")="",
                py::arg("q")=Momentum{}, py::arg("w_mesh")=py::none());
    m.def("bse_kernels", [](const py::dict& data, const py::dict& cs, const py::dict& vs,
                            const py::dict& ws, const std::string& log, Momentum q,
                            std::optional<Cell> mesh) {
        return BSE(std::make_shared<Input>(data, cs), vs, ws, log, q, mesh, false).assemble();
    }, py::arg("data"), py::arg("cs"), py::arg("vs"),
          py::arg("ws"), py::arg("log_dir") = "", py::arg("q") = Momentum{},
          py::arg("w_mesh") = py::none(),
          "LibBSE (exchange A, direct A, exchange B, direct B) in Hartree, indexed by (k,v,c). "
          "Q is fractional. Supply w_mesh for coarse W(R) with boundary phase averaging.");
}
} // namespace mbpt
