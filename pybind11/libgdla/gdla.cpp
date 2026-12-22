#include "contraction.h"

#include <gdla/contractions/periodic_exx.hpp>
#include <gdla/gdla_config.h>

#include <stdexcept>

#if defined(__GPU_RI) && (!GDLA_HAS_ATOM_PAIR_KERNELS || !DDLA_HAS_GPU)
#error "PYLRI_CUDA with PYLRI_GDLA requires CUDA builds of both LibGDLA and LibDDLA"
#endif

namespace
{
using Solver = gdla::contractions::PeriodicEXX<double>;

struct GdlaContraction final : NativeContraction<Solver>
{
    GdlaContraction(const Solver::Basis& ao, const Solver::Basis& aux, bool cuda)
        : NativeContraction(ao, aux)
    {
        solver.use_gpu(cuda);
    }

    void setup(MPI_Comm comm, const Sites& atoms, const Lattice& lattice, const Cell& period,
               const Blocks& c, const Blocks& v, double ct, double vt) override
    {
        NativeContraction::setup(comm, atoms, lattice, period, c, v, ct, vt);
        // Only matrix applications select sectors. Force and stress use
        // the same C and V with complete output traces.
        if (!sectors.empty())
            solver.set_symmetry(true, sectors);
    }

    Blocks apply(const Blocks& dm) override
    {
        // No energy or SCF density history is needed for an exchange action.
        return solver.apply(dm, 0.);
    }

    const Forces& force(const Blocks& outer, const Blocks& inner) override
    {
        solver.set_Ds(inner, 0.);
        if (&outer == &inner)
            solver.cal_force();
        else
            solver.cal_force(outer);
        return solver.force;
    }
};
}

std::unique_ptr<Contraction> make_gdla(const std::vector<int>& counts,
                                       const std::vector<long long>& auxiliary, bool cuda)
{
    Solver::Basis ao, aux;
    for (std::size_t i = 0; i < counts.size(); ++i)
    {
        if (!auxiliary[i])
            throw std::invalid_argument("LibGDLA needs an auxiliary dimension for every atom in C or V");
        ao.emplace(i, counts[i]);
        aux.emplace(i, auxiliary[i]);
    }
    return std::make_unique<GdlaContraction>(ao, aux, cuda);
}
