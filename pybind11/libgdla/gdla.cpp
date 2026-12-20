#include "contraction.h"

#include <gdla/contractions/periodic_exx.hpp>
#include <gdla/contractions/periodic_gw.hpp>
#include <gdla/gdla_config.h>

#include <functional>
#include <stdexcept>

#if defined(__GPU_RI) && (!GDLA_HAS_ATOM_PAIR_KERNELS || !DDLA_HAS_GPU)
#error "PYLRI_CUDA with PYLRI_GDLA requires CUDA builds of both LibGDLA and LibDDLA"
#endif

namespace
{
using Solver = gdla::contractions::PeriodicEXX<double>;

struct GdlaContraction final : NativeContraction<Solver>
{
    // Both wrappers contract the same four Loop3 patterns C V C P.
    // Only the CWCG wrapper exposes output sectors. W=V and G=P here.
    using Screened = gdla::contractions::PeriodicGW<double>;
    std::unique_ptr<Screened> selected;
    std::function<void()> setup_full;

    GdlaContraction(const Solver::Basis& ao, const Solver::Basis& aux, bool cuda, bool reduced)
        : NativeContraction(ao, aux)
    {
        solver.use_gpu(cuda);
        if (reduced)
        {
            selected = std::make_unique<Screened>(ao, aux);
            selected->use_gpu(cuda);
            selected->prefer_compact_gpu(false);
        }
    }

    void setup(MPI_Comm comm, const Sites& atoms, const Lattice& lattice, const Cell& period,
               const Blocks& c, const Blocks& v, double ct, double vt) override
    {
        if (!selected)
            return NativeContraction::setup(comm, atoms, lattice, period, c, v, ct, vt);
        selected->set_parallel(comm, atoms, lattice, period);
        selected->set_symmetry(true, sectors);
        selected->set_Cs(c, ct);
        selected->set_Ws(v, vt);
        // Defer the unfiltered derivative engine. Tensor copies share storage.
        setup_full = [this, comm, atoms, lattice, period, c, v, ct, vt]() {
            NativeContraction::setup(comm, atoms, lattice, period, c, v, ct, vt);
        };
    }

    void prepare_derivatives() override
    {
        if (setup_full)
        {
            setup_full();
            setup_full = {};
        }
    }

    const Blocks& apply(const Blocks& dm) override
    {
        if (!selected)
            return NativeContraction::apply(dm);
        selected->set_Gs(dm, 0.);
        selected->cal_Sigmas();
        return selected->Sigmas;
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
                                       const std::vector<long long>& auxiliary, bool cuda, bool reduced)
{
    Solver::Basis ao, aux;
    for (std::size_t i = 0; i < counts.size(); ++i)
    {
        if (!auxiliary[i])
            throw std::invalid_argument("LibGDLA needs an auxiliary dimension for every atom in C or V");
        ao.emplace(i, counts[i]);
        aux.emplace(i, auxiliary[i]);
    }
    return std::make_unique<GdlaContraction>(ao, aux, cuda, reduced);
}
