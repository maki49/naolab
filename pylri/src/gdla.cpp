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
    using NativeContraction::NativeContraction;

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
    auto result = std::make_unique<GdlaContraction>(ao, aux);
    result->solver.use_gpu(cuda);
    return result;
}
