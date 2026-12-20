#pragma once

#include <RI/global/Tensor.h>
#include <mpi.h>

#include <array>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

using Cell = std::array<int, 3>;
using Position = std::array<double, 3>;
using Sites = std::map<int, Position>;
using Lattice = std::array<Position, 3>;
using Tensor = RI::Tensor<double>;
using Blocks = std::map<int, std::map<std::pair<int, Cell>, Tensor>>;
using Gradient = std::array<Blocks, 3>;
using Strain = std::array<Gradient, 3>;
using Forces = std::array<std::map<int, double>, 3>;
using Sectors = std::map<std::pair<int, int>, std::set<Cell>>;

// Both libraries consume the same atom-pair tensors. Keep the template-heavy
// solvers in separate translation units and the Python/MPI layout code shared.
struct Contraction
{
    // LibRI's symmetry filter holds a reference for the life of the call.
    Sectors sectors;
    virtual ~Contraction() = default;
    virtual void setup(MPI_Comm, const Sites&, const Lattice&, const Cell&,
                       const Blocks&, const Blocks&, double, double) = 0;
    virtual const Blocks& apply(const Blocks&) = 0;
    virtual void set_derivatives(const Gradient&, const Gradient&, double, double) = 0;
    virtual void set_strain(const Strain&, const Strain&, double, double) = 0;
    virtual Tensor stress(const Blocks&) = 0;
    virtual const Forces& force(const Blocks& outer, const Blocks& inner) = 0;
};

template<class Solver>
struct NativeContraction : Contraction
{
    template<class... Args>
    explicit NativeContraction(Args&&... args) : solver(std::forward<Args>(args)...) {}

    void setup(MPI_Comm comm, const Sites& atoms, const Lattice& lattice, const Cell& period,
               const Blocks& c, const Blocks& v, double ct, double vt) override
    {
        solver.set_parallel(comm, atoms, lattice, period);
        solver.set_Cs(c, ct);
        solver.set_Vs(v, vt);
    }

    const Blocks& apply(const Blocks& dm) override
    {
        // A trial-dependent threshold breaks linearity of the LR operator.
        solver.set_Ds(dm, 0.);
        solver.cal_Hs();
        return solver.Hs;
    }

    void set_derivatives(const Gradient& dc, const Gradient& dv, double ct, double vt) override
    {
        prepare_derivatives();
        solver.set_dCs(dc, ct);
        solver.set_dVs(dv, vt);
    }

    void set_strain(const Strain& dc, const Strain& dv, double ct, double vt) override
    {
        prepare_derivatives();
        solver.set_dCRs(dc, ct);
        solver.set_dVRs(dv, vt);
    }

    Tensor stress(const Blocks& dm) override
    {
        solver.set_Ds(dm, 0.);
        solver.cal_stress();
        return solver.stress;
    }

    virtual void prepare_derivatives() {}
    Solver solver;
};

#ifdef PYLRI_GDLA
std::unique_ptr<Contraction> make_gdla(const std::vector<int>& counts,
                                       const std::vector<long long>& auxiliary, bool cuda, bool reduced);
#endif
