#include "contraction.h"

#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <RI/physics/Exx.h>
#include <RI/ri/Cell_Nearest.h>
#include <mpi.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <valarray>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;

struct LibriContraction final : NativeContraction<RI::Exx<int, int, 3, double>>
{
    Blocks apply(const Blocks& dm) override
    {
        // The density and all derivatives still use the full BvK mesh.
        if (!sectors.empty())
            solver.set_symmetry(true, sectors);
        struct RestoreFilter {
            LibriContraction& owner;
            ~RestoreFilter()
            {
                if (!owner.sectors.empty())
                    owner.solver.set_symmetry(false, owner.sectors);
            }
        } restore{*this};
        solver.set_Ds(dm, 0.);
        solver.cal_Hs();
        return std::move(solver.Hs);
    }

    const Forces& force(const Blocks& outer, const Blocks& inner) override
    {
        solver.set_Ds(inner, 0.);
        solver.post_2D.saves["Ds_"] = solver.post_2D.set_tensors_map2(outer);
        solver.cal_force();
        return solver.force;
    }
};

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Optional interchange with pyabacus.ModuleRI. An ordinary ndarray has no valarray owner.
Tensor geometry_tensor(const Array &data)
{
    const RI::Shape_Vector shape(std::vector<std::size_t>(data.shape(), data.shape() + data.ndim()));
    const double *first = data.data();
    const double *end = first + data.size();
    if (!std::all_of(first, end, [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Nonfinite RI tensor value");

    using Storage = std::shared_ptr<std::valarray<double>>;
    static const char name[] = "pyabacus.ri.valarray.f64.v1." PYBIND11_INTERNALS_ID;
    if (!data.writeable())
    {
        py::object base = data.base();
        while (base && py::isinstance<py::array>(base))
            base = py::reinterpret_borrow<py::array>(base).base();
        if (base && PyCapsule_IsValid(base.ptr(), name))
        {
            const auto &storage = *static_cast<const Storage *>(PyCapsule_GetPointer(base.ptr(), name));
            // A slice can share the capsule but cover only part of the underlying allocation.
            if (storage && storage->size() == static_cast<std::size_t>(data.size()) &&
                data.size() > 0 && std::begin(*storage) == first)
                return Tensor(shape, storage);
        }
    }
    Tensor owned(shape);
    std::copy(first, end, owned.ptr());
    return owned;
}

class Exchange
{
public:
    Exchange(const std::array<Position, 3>& lattice, const std::vector<Position>& positions,
             const std::vector<int>& counts, const py::object& cs, const py::object& vs,
             double c_threshold, double v_threshold, const std::string& device, MPI_Fint handle,
             bool partitioned, const std::array<int, 2>& grid, const Cell& period, const std::string& backend,
             const std::vector<std::tuple<int, int, Cell>>& sectors)
        : partitioned_(partitioned), lattice_(lattice), period_(period), counts_(counts)
    {
        if (device != "cpu" && device != "cuda")
            throw std::invalid_argument("device must be cpu or cuda");
#ifndef __GPU_RI
        if (device == "cuda")
            throw std::invalid_argument("CUDA exchange requires a wheel built with PYLRI_CUDA=ON");
#endif
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (!initialized)
            throw std::runtime_error("mpi4py and pylri must load the same MPI runtime");
        comm_ = MPI_Comm_f2c(handle);
        rank_ = RI::MPI_Wrapper::mpi_get_rank(comm_);
        size_ = RI::MPI_Wrapper::mpi_get_size(comm_);
        if (counts.empty() || counts.size() != positions.size())
            throw std::invalid_argument("Expected one AO count and Cartesian position per atom");
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            if (counts[i] <= 0 || counts[i] > std::numeric_limits<int>::max() - offsets_.back())
                throw std::invalid_argument("Invalid or excessive AO count");
            offsets_.push_back(offsets_.back() + counts[i]);
            atoms_.emplace(i, positions[i]);
        }
        blocked_ = grid[0] > 0;
        // Both solvers consume complete atom pairs. Each pair has one input owner.
        for (int i = 0; i < static_cast<int>(counts.size()); ++i)
        {
            if (!blocked_ || i % grid[0] == rank_ / grid[1])
            {
                row_offsets_[i] = nrow_;
                nrow_ += counts[i];
                row_atoms_.insert(i);
            }
            if (!blocked_ || i % grid[1] == rank_ % grid[1])
            {
                col_offsets_[i] = ncol_;
                ncol_ += counts[i];
                col_atoms_.emplace(i, Cell{0,0,0});
            }
        }
        auxiliary_.resize(counts.size());
        Blocks c;
        Blocks v;
        read_inputs(partitioned_, [&] {
            c = geometry_blocks(cs.cast<py::dict>(), true, auxiliary_);
            v = geometry_blocks(vs.cast<py::dict>(), false, auxiliary_);
        });
        if (size_ > 1 && (partitioned_ || backend == "gdla"))
        {
            auto dims = auxiliary_;
            MPI_Allreduce(MPI_IN_PLACE, dims.data(), counts_.size(), MPI_LONG_LONG_INT, MPI_MAX, comm_);
            read_inputs(true, [&] {
                for (std::size_t i = 0; i < dims.size(); ++i)
                {
                    if (auxiliary_[i] && auxiliary_[i] != dims[i])
                        throw std::invalid_argument("Auxiliary basis dimension differs across ranks");
                    auxiliary_[i] = dims[i];
                }
            });
        }
        for (int n : period)
            if (n <= 0)
                throw std::invalid_argument("BvK periods must be positive");
        if (backend == "libri")
        {
            auto libri = std::make_unique<LibriContraction>();
#ifdef __GPU_RI
            if (device == "cuda")
                libri->solver.lri.cal_mode = RI::LRI_Cal_Mode::GPU;
#endif
            contraction_ = std::move(libri);
        }
        else if (backend == "gdla")
        {
#ifdef PYLRI_GDLA
            contraction_ = make_gdla(counts_, auxiliary_, device == "cuda");
#else
            throw std::invalid_argument("LibGDLA exchange requires a wheel built with PYLRI_GDLA=ON");
#endif
        }
        else
            throw std::invalid_argument("backend must be libri or gdla");
        using namespace RI::Array_Operator;
        for (const auto& [i, j, r] : sectors)
        {
            check_indices(i, j);
            if (!contraction_->sectors[{i, j}].insert(r % period).second)
                throw std::invalid_argument("Duplicate output sector modulo the BvK period");
        }
        contraction_->setup(comm_, atoms_, lattice_, period_, c, v, c_threshold, v_threshold);
    }

    Array apply(const py::object& density)
    {
        Blocks dm;
        read_inputs(blocked_, [&] { dm = density_blocks(density); });
        const auto hs = contraction_->apply(dm);
        Blocks owned;
        if (blocked_)
            owned = RI::Communicate_Tensors_Map_Judge::comm_map2(comm_, hs, row_atoms_, col_atoms_);
        const auto& contributions = blocked_ ? owned : hs;
        Array result({nrow_, ncol_});
        std::fill_n(result.mutable_data(), result.size(), 0.);
        auto h = result.mutable_unchecked<2>();
        for (const auto& ai : contributions)
        {
            const int i = ai.first;
            for (const auto& pair : ai.second)
            {
                const int j = pair.first.first;
                const Tensor& block = pair.second;
                const int row = row_offsets_.at(i);
                const int col = col_offsets_.at(j);
                for (int mu = 0; mu < counts_[i]; ++mu)
                    for (int nu = 0; nu < counts_[j]; ++nu)
                        // ABACUS closed-shell split 1/2 times -2 (exchange in
                        // Ry) times 2 (singlet projection). Alpha is external.
                        h(row + mu, col + nu) -= 2. * block(mu, nu);
            }
        }
        return result;
    }

    Blocks periodic_density(const py::object& density) const
    {
        using namespace RI::Array_Operator;
        Blocks dm;
        read_inputs(partitioned_, [&] {
            for (const auto& entry : density.cast<py::dict>())
            {
                const auto [i, j, r] = py::cast<std::tuple<int, int, Cell>>(entry.first);
                check_pair(i, j);
                const auto raw = py::array::ensure(entry.second);
                if (!raw || std::string("fiu").find(raw.dtype().kind()) == std::string::npos)
                    throw std::invalid_argument("Periodic AO density must be real");
                const Array p = Array::ensure(raw);
                if (p.ndim() != 2 || p.shape(0) != counts_[i] || p.shape(1) != counts_[j])
                    throw std::invalid_argument("Density block shape differs from AO counts");
                // LibRI's final stress dot product uses the raw density keys.
                if (!dm[i].emplace(std::make_pair(j, r % period_), geometry_tensor(p)).second)
                    throw std::invalid_argument("Duplicate periodic density residue");
            }
        });
        return dm;
    }

    py::dict apply_periodic(const py::object& density)
    {
        const auto hs = contraction_->apply(periodic_density(density));

        // Route centred BvK residues from all ranks to the owner of i.
        using namespace RI::Array_Operator;
        const auto& p = period_;
        std::set<int> rows;
        std::set<std::pair<int,Cell>> cols;
        if (!contraction_->sectors.empty())
        {
            for (const auto& [ij, cells] : contraction_->sectors)
                if (owns_row(ij.first))
                {
                    rows.insert(ij.first);
                    for (const auto& r : cells)
                        cols.emplace(ij.second, r);
                }
        }
        else for (int i : row_atoms_)
        {
            if (owns_row(i)) rows.insert(i);
            for (int x = 0; x < p[0]; ++x)
                for (int y = 0; y < p[1]; ++y)
                    for (int z = 0; z < p[2]; ++z)
                        cols.emplace(i, Cell{x,y,z} % p);
        }
        const Blocks owned = RI::Communicate_Tensors_Map_Judge::comm_map2(comm_, hs, rows, cols);
        RI::Cell_Nearest<int,int,3,double,3> nearest;
        nearest.init(atoms_, lattice_, p);
        py::dict result;
        for (const auto& [i, pairs] : owned)
            for (const auto& [key, block] : pairs)
            {
                const int j = key.first;
                const Cell r = nearest.get_cell_nearest_discrete(i, j, key.second);
                Array h({counts_[i], counts_[j]});
                std::transform(block.ptr(), block.ptr() + h.size(), h.mutable_data(),
                               [](double x) { return -2. * x; });
                result[py::make_tuple(i, j, py::make_tuple(r[0], r[1], r[2]))] = std::move(h);
            }
        return result;
    }

    void set_derivatives(const py::object& dcs, const py::object& dvs,
                         double c_threshold, double v_threshold, bool strain)
    {
        Gradient dc, dv;
        Strain dc_r, dv_r;
        read_inputs(partitioned_, [&] {
            auto dimensions = auxiliary_;
            const auto c_arrays = dcs.cast<std::array<py::dict, 3>>();
            const auto v_arrays = dvs.cast<std::array<py::dict, 3>>();
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                dc[axis] = geometry_blocks(c_arrays[axis], true, dimensions);
                dv[axis] = geometry_blocks(v_arrays[axis], false, dimensions);
            }
            if (strain)
            {
                dc_r = strain_derivatives(dc);
                dv_r = strain_derivatives(dv);
            }
        });
        if (strain)
        {
            strain_ = false;
            contraction_->set_strain(dc_r, dv_r, c_threshold, v_threshold);
            strain_ = true;
            return;
        }
        derivatives_ = false;
        contraction_->set_derivatives(dc, dv, c_threshold, v_threshold);
        derivatives_ = true;
    }

    Array exchange_stress(const py::object& density, bool periodic)
    {
        if (!strain_)
            throw std::runtime_error("Call set_stress_derivatives before requesting exchange stress");
        Blocks dm;
        if (periodic)
            dm = periodic_density(density);
        else
            read_inputs(blocked_, [&] { dm = density_blocks(density); });
        const auto stress = contraction_->stress(dm);
        Array result({3, 3});
        std::copy_n(stress.ptr(), 9, result.mutable_data());
        return result;
    }

    Array exchange_force(const py::object& left, const py::object& right, bool periodic)
    {
        if (!derivatives_)
            throw std::runtime_error("Call set_derivatives before requesting exchange forces");
        const int nat = static_cast<int>(counts_.size());
        Array result({nat, 3});
        std::fill_n(result.mutable_data(), result.size(), 0.);
        auto f = result.mutable_unchecked<2>();
        const auto add_force = [&](const Blocks& outer, const Blocks& inner, double scale) {
            const auto& force = contraction_->force(outer, inner);
            for (int axis = 0; axis < 3; ++axis)
                for (const auto& atom : force[axis])
                    f(atom.first, axis) += scale * atom.second;
        };

        if (periodic)
        {
            const auto dm = periodic_density(left);
            // Derivative of 1/2 Tr[P K(P)] for a single spin.
            add_force(dm, dm, -2.);
            return result;
        }

        int same_density = 0;
        Blocks l;
        Blocks r;
        read_inputs(blocked_, [&] {
            l = density_blocks(left);
            same_density = left.is(right);
            if (!same_density)
                r = density_blocks(right);
        });
        // The two contractions contain collectives. Only the input owner's
        // aliasing decision can select how many times every rank enters them.
        if (size_ > 1)
            MPI_Bcast(&same_density, 1, MPI_INT, 0, comm_);
        if (same_density)
        {
            // Identical densities give equal contributions from the two contractions.
            add_force(l, l, -4.);
        }
        else
        {
            add_force(l, r, -2.);
            add_force(r, l, -2.);
        }
        return result;
    }

private:
    // Both solvers sum blocks supplied by different ranks. Feed each input once and
    // let set_* redistribute it. Propagate parsing errors before its collectives.
    template <class Read>
    void read_inputs(bool distributed, Read read) const
    {
        if (size_ == 1)
        {
            read();
            return;
        }
        std::string message;
        if (distributed || rank_ == 0)
        {
            try { read(); }
            catch (const std::exception& error) { message = error.what(); }
        }
        int owner = 0;
        if (distributed)
        {
            int failed = message.empty() ? size_ : rank_;
            MPI_Allreduce(&failed, &owner, 1, MPI_INT, MPI_MIN, comm_);
            if (owner == size_) return;
        }
        int length = static_cast<int>(message.size());
        MPI_Bcast(&length, 1, MPI_INT, owner, comm_);
        if (length)
        {
            message.resize(length);
            MPI_Bcast(message.data(), length, MPI_CHAR, owner, comm_);
            throw std::invalid_argument(message);
        }
    }

    Blocks density_blocks(const py::object& source) const
    {
        const auto raw = py::array::ensure(source);
        if (!raw || std::string("fiu").find(raw.dtype().kind()) == std::string::npos)
            throw std::invalid_argument("density must contain real numbers");
        const Array density = Array::ensure(raw);
        if (density.ndim() != 2 || density.shape(0) != nrow_ || density.shape(1) != ncol_)
            throw std::invalid_argument(blocked_ ? "Unexpected local AO density shape" : "Expected a square AO density of order sum(nao_per_atom)");
        const auto p = density.unchecked<2>();
        Blocks dm;
        const Cell home{0,0,0};
        for (int i : row_atoms_)
        {
            for (const auto& col : col_atoms_)
            {
                const int j = col.first;
                const int row_start = row_offsets_.at(i);
                const int col_start = col_offsets_.at(j);
                Tensor block({size_t(counts_[i]), size_t(counts_[j])});
                for (int mu = 0; mu < counts_[i]; ++mu)
                    for (int nu = 0; nu < counts_[j]; ++nu)
                    {
                        const double value = p(row_start + mu, col_start + nu);
                        if (!std::isfinite(value))
                            throw std::invalid_argument("density must be finite");
                        block(mu, nu) = value;
                    }
                dm[i].emplace(std::make_pair(j, home), std::move(block));
            }
        }
        return dm;
    }

    Strain strain_derivatives(const Gradient& gradient) const
    {
        // Form dM/d(epsilon_ab) = dM/d(r_a) * r_b before BvK folding.
        Strain result;
        for (int a = 0; a < 3; ++a)
            for (const auto& [i, pairs] : gradient[a])
                for (const auto& [key, value] : pairs)
                    for (int b = 0; b < 3; ++b)
                    {
                        double dr = atoms_.at(key.first)[b] - atoms_.at(i)[b];
                        for (int k = 0; k < 3; ++k)
                            dr += key.second[k] * lattice_[k][b];
                        result[a][b][i].emplace(key, value * dr);
                    }
        return result;
    }

    bool owns_row(int i) const
    {
        if (!partitioned_) return true;
        const int nat = counts_.size();
        const int begin = rank_ * (nat / size_) + std::min(rank_, nat % size_);
        return i >= begin && i < begin + nat / size_ + (rank_ < nat % size_);
    }

    void check_indices(int i, int j) const
    {
        if (i < 0 || j < 0 || size_t(i) >= counts_.size() || size_t(j) >= counts_.size())
            throw std::invalid_argument("Atom index outside RI geometry");
    }

    void check_pair(int i, int j) const
    {
        check_indices(i, j);
        if (!owns_row(i))
            throw std::invalid_argument("RI block outside this rank's first-atom partition");
    }

    Blocks geometry_blocks(const py::dict& source, bool coefficients,
                           std::vector<long long>& auxiliary) const
    {
        if (source.empty() && !partitioned_)
            throw std::invalid_argument("Empty RI geometry blocks");
        Blocks blocks;
        const auto set_aux = [&](int i, py::ssize_t n) {
            if (n <= 0 || (auxiliary[i] && auxiliary[i] != n))
                throw std::invalid_argument("Inconsistent auxiliary basis dimension");
            auxiliary[i] = n;
        };
        for (const auto& entry : source)
        {
            const auto key = py::cast<std::tuple<int, int, Cell>>(entry.first);
            const int i = std::get<0>(key);
            const int j = std::get<1>(key);
            check_pair(i, j);
            const py::array raw = py::array::ensure(entry.second);
            if (!raw || std::string("fiu").find(raw.dtype().kind()) == std::string::npos)
                throw std::invalid_argument("RI blocks must contain real numbers");
            const Array data = Array::ensure(raw);
            if (data.ndim() != (coefficients ? 3 : 2))
                throw std::invalid_argument("C requires three axes and V requires two axes");
            set_aux(i, data.shape(0));
            if (coefficients)
            {
                if (data.shape(1) != counts_[i] || data.shape(2) != counts_[j])
                    throw std::invalid_argument("C block shape differs from AO counts");
            }
            else
            {
                set_aux(j, data.shape(1));
            }
            Tensor tensor = geometry_tensor(data);
            blocks[i].emplace(std::make_pair(j, std::get<2>(key)), std::move(tensor));
        }
        return blocks;
    }

    MPI_Comm comm_;
    int rank_;
    int size_;
    bool partitioned_;
    bool blocked_;
    int nrow_ = 0;
    int ncol_ = 0;
    std::map<int,int> row_offsets_;
    std::map<int,int> col_offsets_;
    std::set<int> row_atoms_;
    std::set<std::pair<int,Cell>> col_atoms_;
    Sites atoms_;
    Lattice lattice_;
    Cell period_;
    std::unique_ptr<Contraction> contraction_;
    bool derivatives_ = false;
    bool strain_ = false;
    std::vector<int> counts_;
    std::vector<long long> auxiliary_;
    std::vector<int> offsets_{0};
};

PYBIND11_MODULE(_exchange, m)
{
#ifdef __GPU_RI
    m.attr("cuda_compiled") = true;
#else
    m.attr("cuda_compiled") = false;
#endif
#ifdef PYLRI_GDLA
    m.attr("gdla_compiled") = true;
#else
    m.attr("gdla_compiled") = false;
#endif
    py::class_<Exchange>(m, "_Exchange")
        .def(py::init<const std::array<Position, 3>&, const std::vector<Position>&,
                      const std::vector<int>&, const py::object&, const py::object&, double, double,
                      const std::string&, MPI_Fint, bool, const std::array<int, 2>&, const Cell&,
                      const std::string&, const std::vector<std::tuple<int, int, Cell>>&>())
        .def("apply", &Exchange::apply)
        .def("apply_periodic", &Exchange::apply_periodic)
        .def("set_derivatives", &Exchange::set_derivatives)
        .def("exchange_stress", &Exchange::exchange_stress)
        .def("exchange_force", &Exchange::exchange_force,
             py::arg("left"), py::arg("right"), py::arg("periodic") = false);
}
