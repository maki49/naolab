#include "../librpa/input.h"
#include <api/instance_manager.h>
#include <bse/molecular_lri.h>

namespace mbpt {

static libbse::TensorMap<Complex> interaction(const py::dict& blocks, const std::vector<int>& aux) {
    if (blocks.empty()) throw py::value_error("Missing interaction blocks");
    libbse::TensorMap<Complex> result;
    for (auto item : blocks) {
        auto [i, j, cell] = item.first.cast<Key>();
        auto v = checked<Complex>(item.second, {aux.at(i), aux.at(j)}, "interaction");
        RI::Tensor<Complex> tensor({size_t(aux[i]), size_t(aux[j])});
        std::copy_n(v.data(), v.size(), tensor.ptr());
        result[i][{j, cell}] = std::move(tensor);
    }
    return result;
}

static py::tuple kernels(const py::dict& data, const py::dict& cs, const py::dict& vs,
                         const py::dict& ws, const std::string& log_dir) {
    Input in(data, cs);
    // This is the same Dataset and SCF-as-band layout used by LibRPA's
    // file_reader.hpp. The C API alone does not expose it to MolecularLri.
    auto ds = librpa_int::api::get_dataset_instance(in.handler.get());
    ds->kfrac_band_list = ds->pbc.kfrac_list;
    ds->mf_band = ds->mf;
    libbse::InputParameters opts;
    opts.nocc = in.no;
    opts.nvirt = in.nb - in.no;
    opts.output_dir = log_dir;
    if (1LL * in.nk * opts.nocc * opts.nvirt > INT_MAX)
        throw py::value_error("Too many transitions for a LibBSE matrix descriptor");
    libbse::QuasiparticleBands bands;
    bands.nk = in.nk;
    bands.nbands = in.nb;
    libbse::MolecularLri molecular(*ds, opts, bands);
    libbse::TensorMap<Complex> coefficients;
    for (const auto& [i, pairs] : ds->cs_data.data_libri)
        for (const auto& [key, c] : pairs)
            coefficients[i][{int(key.first), key.second}] = RI::Global_Func::convert<Complex>(c);
    auto bare = interaction(vs, in.aux);
    auto screened = interaction(ws, in.aux);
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

void bind_bse(py::module_& m) {
    m.def("bse_kernels", &kernels, py::arg("data"), py::arg("cs"), py::arg("vs"),
          py::arg("ws"), py::arg("log_dir"),
          "LibBSE Q=0 (exchange A, direct A, exchange B, direct B) in Hartree, indexed by (k,v,c).");
}
} // namespace mbpt
