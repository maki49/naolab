#include "../librpa/screening.h"
#ifdef PYLRI_BSE_ELPA
#include "solver.h"
#endif
#include <api/instance_manager.h>
#include <math/scalapack_connector.h>
#include <bse/molecular_lri.h>
#include <RI/ri/Cell_Nearest.h>
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <cmath>
#include <optional>
#include <set>

namespace mbpt {
using Nearest = RI::Cell_Nearest<int, int, 3, double, 3>;

static libbse::TensorMap<Complex> interaction(const py::dict& blocks, const Input& in,
                                             bool local_rows, const Nearest* nearest = nullptr) {
    if (blocks.empty() && (!local_rows || in.size == 1))
        throw py::value_error("Missing interaction blocks");
    const auto& aux = in.aux;
    libbse::TensorMap<Complex> result;
    for (auto item : blocks) {
        auto [i, j, cell] = item.first.cast<Key>();
        auto v = checked<Complex>(item.second, {aux.at(i), aux.at(j)}, "interaction");
        if (!local_rows && i % in.size != in.rank) continue;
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

#ifdef LIBBSE_HAS_SHARED_CELL_INPUT
// Fill one node window from distributed auxiliary rows. A single node
// requires no communication after W(q) has been reduced to row owners.
// Otherwise exchange one real-space cell at a time, never the entire mesh.
static void transform_screening(const StaticScreening& w, const Cell& mesh, const LRI& lri,
                                libbse::ScreenedCellStore* cells,
                                libbse::TensorMap<Complex>& blocks) {
    const auto& in = *w.owner;
    const int n = in.naux();
    std::vector<Complex> slice, matrix;
    for (int ix = 0; ix < mesh[0]; ++ix)
        for (int iy = 0; iy < mesh[1]; ++iy)
            for (int iz = 0; iz < mesh[2]; ++iz) {
                const Cell r{ix, iy, iz};
                w.inverse(r, slice);
                if (cells && cells->node_size() == in.size) {
                    cells->store_rows(r, w.first, w.rows, slice.data());
                    continue;
                }
                w.gather_cell(slice, matrix);
                if (cells) {
                    const size_t first = size_t(n)*cells->node_rank()/cells->node_size();
                    const size_t end = size_t(n)*(cells->node_rank()+1)/cells->node_size();
                    cells->store_rows(r, first, end-first, matrix.data()+first*n);
                } else {
                    for (int i : lri.local_i_atoms())
                        for (int j : lri.local_j_atoms()) {
                            RI::Tensor<Complex> block({size_t(in.aux[i]), size_t(in.aux[j])});
                            for (int a = 0; a < in.aux[i]; ++a)
                                std::copy_n(matrix.data()+size_t(in.aux_offsets[i]+a)*n+in.aux_offsets[j],
                                            in.aux[j], block.ptr()+size_t(a)*in.aux[j]);
                            blocks[i][{j, r}] = std::move(block);
                        }
                }
            }
}

// Reuse the existing V(q) array in input order. Integer mesh indices
// identify equivalent momenta at zone boundaries and on permuted meshes.
static LRI::BareLookup bare_lookup(const Array<Complex>& vq, const Cell& mesh,
                                   const std::vector<librpa_int::Vector3_Order<double>>& points) {
    const auto key = [mesh](const Momentum& q) {
        Cell cell{};
        for (int d = 0; d < 3; ++d) {
            const double x = q[d]*mesh[d];
            const int i = int(std::round(x));
            if (std::abs(x-i) > 1.e-8)
                throw py::value_error("Direct V(q) requires a Gamma-centred mesh");
            cell[d] = (i%mesh[d] + mesh[d])%mesh[d];
        }
        return cell;
    };
    std::map<Cell, int> index;
    for (const auto& q : points)
        if (!index.emplace(key({q.x,q.y,q.z}), int(index.size())).second)
            throw py::value_error("Duplicate V(q) point");
    return [index=std::move(index), key, vq](const Momentum& q) {
        return vq.data(index.at(key(q)), 0, 0);
    };
}
#endif

// MolecularLri borrows the dataset, options and band layout. Their addresses
// must stay stable until the last kernel has been assembled.
struct BSE {
    std::shared_ptr<Input> owner;
    libbse::InputParameters opts;
    libbse::QuasiparticleBands bands;
    std::unique_ptr<LRI> molecular;
    librpa_int::ArrayDesc desc, gathered;
    int dim;
    bool direct_v = false;

    BSE(std::shared_ptr<Input> input, const py::dict& vs, const py::dict& ws,
        const std::string& log_dir, Momentum q, std::optional<Cell> w_mesh, bool scan,
        bool partitioned_w = false, const StaticScreening* screening = nullptr,
        py::object vq = py::none());
    BSE(const BSE&) = delete;
    BSE& operator=(const BSE&) = delete;
    void require_open() const {
        if (!molecular) throw std::runtime_error("The prepared LibBSE calculation is closed");
    }
    py::object gather(const Complex* buffer) const;
    py::tuple assemble(Components enabled = all_components, bool root_only = false, bool local = false);
};

BSE::BSE(std::shared_ptr<Input> input, const py::dict& vs, const py::dict& ws,
         const std::string& log_dir, Momentum q, std::optional<Cell> w_mesh, bool scan,
         bool partitioned_w, const StaticScreening* screening, py::object vq)
    : owner(std::move(input)),
      desc(librpa_int::api::get_dataset_instance(owner->handler.get())->blacs_h) {
    const auto& in = *owner;
    // This is the same Dataset and SCF-as-band layout used by LibRPA's
    // file_reader.hpp. The C API alone does not expose it to MolecularLri.
    auto ds = librpa_int::api::get_dataset_instance(in.handler.get());
    if (ds->mf.get_n_spinor() == 2) {
#ifdef LIBBSE_HAS_SPINOR_KERNELS
        opts.bse_spin_types = {"spinor"};
#else
        throw py::value_error("Rebuild pylri with a LibBSE checkout supporting spinor kernels");
#endif
    }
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
#ifdef LIBBSE_HAS_TENSOR_MAP_INPUT
    // initialize() receives all three maps, including V(R) at Gamma.
    molecular = std::make_unique<LRI>(*ds, opts, bands, scope, LRI::InputSource::tensor_maps);
#else
    molecular = std::make_unique<LRI>(*ds, opts, bands, scope);
#endif
#else
    molecular = std::make_unique<LRI>(*ds, opts, bands);
#endif
    if (w_mesh) molecular->set_screened_period(*w_mesh);
    libbse::TensorMap<Complex> coefficients;
    for (const auto& [i, pairs] : ds->cs_data.data_libri)
        for (const auto& [key, c] : pairs)
            coefficients[i][{int(key.first), key.second}] = RI::Global_Func::convert<Complex>(c);
    libbse::TensorMap<Complex> bare, screened;
    in.read_blocks([&] {
#ifdef LIBBSE_HAS_SHARED_CELL_INPUT
        if (screening && (screening->owner.get() != &in || w_mesh || partitioned_w))
            throw py::value_error("Static screening needs its original Dataset and mesh");
        if (molecular->uses_shared_kernel() && !vq.is_none()) {
            const auto v = checked<Complex>(vq, {in.nk, in.naux(), in.naux()}, "V(q)");
            molecular->set_bare_lookup(bare_lookup(v, ds->pbc.period_array, ds->pbc.kfrac_list));
            direct_v = true;
        }
#endif
        if (!direct_v) bare = interaction(vs, in, in.partitioned);
        if (!screening) screened = interaction(ws, in, partitioned_w, w_mesh ? &nearest : nullptr);
    });
    if (in.size > 1) {
        // MolecularLri disables LibRI's automatic communication. Collect
        // the exact atom sets it needs, once per prepared object.
        using RI::Communicate_Tensors_Map_Judge::comm_map2_first;
        const auto& rows = molecular->local_i_atoms();
        const auto& cols = molecular->local_j_atoms();
        const std::set<int> left(rows.begin(), rows.end()), right(cols.begin(), cols.end());
        std::set<int> either = left, all;
        either.insert(right.begin(), right.end());
        for (size_t i = 0; i < in.ao.size(); ++i) all.insert(i);
        const auto comm = ds->comm_h.comm;
        coefficients = comm_map2_first(comm, coefficients, either, all);
        auto bare_rows = left, screened_rows = left;
#ifdef LIBBSE_HAS_SHARED_CELL_INPUT
        if (molecular->uses_shared_kernel()) {
            std::set<int> writers;
            for (int atom : all)
                if (molecular->owns_cell_row(atom)) writers.insert(atom);
            bare_rows = writers;
            if (molecular->shares_screened_cells()) screened_rows = writers;
        }
#endif
        if (!direct_v) bare = comm_map2_first(comm, bare, bare_rows, right);
        if (!screening) screened = comm_map2_first(comm, screened, screened_rows, right);
    }
#ifdef LIBBSE_HAS_SHARED_CELL_INPUT
    LRI::ScreenedWriter write;
    if (screening) {
        if (molecular->shares_screened_cells())
            write = [&](libbse::ScreenedCellStore& cells) {
                transform_screening(*screening, ds->pbc.period_array, *molecular, &cells, screened);
            };
        else
            transform_screening(*screening, ds->pbc.period_array, *molecular, nullptr, screened);
    }
    molecular->initialize(coefficients, bare, screened, write);
#else
    molecular->initialize(coefficients, bare, screened);
#endif

    dim = in.nk * opts.nocc * opts.nvirt;
    gathered.reset_handler(ds->blacs_h);
    const int block = dim > 1000 ? 64 : (dim > 500 ? 32 : 1);
    if (desc.init(dim, dim, block, block, 0, 0) != 0 || gathered.init(dim, dim, dim, dim, 0, 0) != 0)
        throw std::runtime_error("Failed to create BSE matrix descriptor");
}

py::object BSE::gather(const Complex* buffer) const {
    const int n = gathered.is_src() ? dim : 1;
    py::array_t<Complex, py::array::f_style> result({n, n});
    Complex dummy{};
    librpa_int::ScalapackConnector::pgemr2d_f(
        dim, dim, buffer ? buffer : &dummy, 1, 1, desc.desc,
        result.mutable_data(), 1, 1, gathered.desc, desc.ictxt());
    if (!gathered.is_src()) return py::none();
    return result;
}

py::tuple BSE::assemble(Components enabled, bool root_only, bool local) {
    if (local && root_only) throw py::value_error("Choose either local or root_only");
    auto make_matrix = [&](bool enabled, auto add) -> py::object {
        if (!enabled) return py::none();
        std::vector<Complex> buffer(size_t(desc.lld()) * desc.n_loc());
        // LibBSE includes 2/Nk (Ry). Return the unweighted spin kernels in Ha.
        (molecular.get()->*add)(buffer, desc, 0.5);
        if (local) return Array<Complex>(buffer.size(), buffer.data());
        if (root_only && owner->size > 1) return gather(buffer.data());
        Array<Complex> matrix({dim, dim});
        if (owner->size > 1) std::fill_n(matrix.mutable_data(), matrix.size(), Complex{});
        auto out = matrix.mutable_unchecked<2>();
        for (int j = 0; j < desc.n_loc(); ++j)
            for (int i = 0; i < desc.m_loc(); ++i)
                out(desc.indx_l2g_r(i), desc.indx_l2g_c(j)) = buffer[i + size_t(j) * desc.lld()];
        owner->sum_tiles(matrix);
        return matrix;
    };
    auto xa = make_matrix(enabled[0], &LRI::add_hartree_a);
    auto da = make_matrix(enabled[1], &LRI::add_screened_a);
    auto xb = make_matrix(enabled[2], &LRI::add_hartree_b);
    auto db = make_matrix(enabled[3], &LRI::add_screened_b);
    return py::make_tuple(xa, da, xb, db);
}

void bind_bse(py::module_& m, DatasetClass& dataset) {
    m.attr("distributed_bse") = false;
#ifdef LIBBSE_HAS_SPINOR_KERNELS
    m.attr("spinor_bse") = true;
#else
    m.attr("spinor_bse") = false;
#endif
#if __has_include(<bse/exciton_momentum.h>)
    m.attr("finite_q") = true;
#else
    m.attr("finite_q") = false;
#endif
#ifdef LIBBSE_HAS_MOMENTUM_REUSE
    py::class_<BSE> prepared(m, "BSE");
    prepared.def("close", [](BSE& bse) { bse.molecular.reset(); },
                 "Collectively release the node-shared RI coefficients.");
    prepared.def("kernels", [](BSE& bse, Momentum q, Components components, bool root_only, bool local) {
            bse.require_open();
            bse.molecular->set_momentum(q);
            return bse.assemble(components, root_only, local);
        }, py::arg("q")=Momentum{}, py::arg("components")=all_components,
        py::arg("root_only")=false, py::arg("local")=false,
        "Select (exchange A, direct A, exchange B, direct B). Skipped entries are None. "
        "Use local for flat BLACS tiles, or root_only to gather on rank zero.");
#ifdef PYLRI_BSE_ELPA
    m.attr("distributed_bse") = true;
    prepared.def("gather", [](const BSE& bse, const Array<Complex>& tile) {
        bse.require_open();
        bse.owner->read_blocks([&] {
            if (tile.ndim() != 1 || tile.size() != py::ssize_t(bse.desc.lld()) * bse.desc.n_loc())
                throw py::value_error("Invalid local BSE kernel size");
        });
        return bse.gather(tile.data());
    }, py::arg("tile"), "Collect one local kernel on rank zero for inspection.");
    prepared.def("solve", [](BSE& bse, const py::tuple& blocks, const py::tuple& opposite,
                              const Array<double>& gaps, const Array<double>& opposite_gaps,
                              int factor, bool tda, bool both, int nstates) {
        bse.require_open();
        return solve_distributed(*bse.owner, bse.desc, blocks, opposite, gaps, opposite_gaps,
                                 factor, tda, both, nstates);
    }, py::arg("blocks"), py::arg("opposite"), py::arg("gaps"), py::arg("opposite_gaps"),
       py::arg("factor"), py::arg("tda"), py::arg("both"), py::arg("nstates")=-1,
       "Collectively solve from local kernel tiles and replicated transition energies in Ha.");
#endif
#ifdef LIBBSE_HAS_SHARED_CELL_INPUT
    m.attr("shared_bse_input") = true;
    prepared.def_readonly("direct_v", &BSE::direct_v)
        .def_property_readonly("shared_w", [](const BSE& bse) {
            bse.require_open();
            return bse.molecular->shares_screened_cells();
        })
        .def_property_readonly("shared_v", [](const BSE& bse) {
            bse.require_open();
            return bse.molecular->shares_bare_cells();
        });
    dataset.def("prepare_bse", [](std::shared_ptr<Input> in, const py::dict& vs,
                                  py::object ws, std::optional<Cell> mesh, bool partitioned_w,
                                  py::object vq) {
        const auto* screening = py::isinstance<StaticScreening>(ws)
            ? ws.cast<const StaticScreening*>() : nullptr;
        const auto blocks = screening ? py::dict() : ws.cast<py::dict>();
        return std::make_unique<BSE>(std::move(in), vs, blocks, "", Momentum{}, mesh, true,
                                     partitioned_w, screening, std::move(vq));
    }, py::arg("vs"), py::arg("ws"), py::arg("w_mesh")=py::none(), py::arg("partitioned_w")=false,
       py::arg("vq")=py::none(), "Prepare from W(R) blocks or this Dataset's static screening. "
       "Optional V(q) is borrowed on the shared path and must stay unchanged.");
#else
    dataset.def("prepare_bse", [](std::shared_ptr<Input> in, const py::dict& vs,
                                  const py::dict& ws, std::optional<Cell> mesh, bool partitioned_w) {
        return std::make_unique<BSE>(std::move(in), vs, ws, "", Momentum{}, mesh, true, partitioned_w);
    }, py::arg("vs"), py::arg("ws"), py::arg("w_mesh")=py::none(), py::arg("partitioned_w")=false,
       "Transform the RI coefficients once for a scan over exciton momenta.");
#endif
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
