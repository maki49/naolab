"""Real-Gamma closed-shell HSE06 TDA Z-vector forces from ground-state orbitals and UPFs."""
import argparse
from pathlib import Path

import numpy as np

from linalg.parallel import get_comm
from ri.options import add_low_rank_argument
from xc import HSE_SIGMA_FLOOR, gga_potential, gga_response, gga_third_response, hse_coefficients
from lr.gamma_force import load_case
from lr.gamma_response import prepare
from lr.solvers import SOLVERS


class SemilocalForce:
    """GS orbital Hessian with raw sigma and the floor-aware third derivative of the TDA kernel."""

    def __init__(self, system, rho, libxc, *, pointwise_floor=False):
        self.system = system
        self.domain = system.domain
        sigma = np.einsum("...i,...i->...", system.grad0, system.grad0)
        args = system.alpha, system.omega, libxc
        coefficients = hse_coefficients(rho, sigma, *args, 1, 1e-10)
        hartree = self.domain.irfftn(.5*system.coulomb*self.domain.rfftn(rho))
        self.gs_potential = hartree + 2*gga_potential(rho, system.grad0, sigma, coefficients, system.divergence)
        raw = hse_coefficients(rho, sigma, *args, 2, 1e-14)[1:]
        # KernelXC::Purpose::GroundStateResponse retries using the LR floor only on nonfinite raw coefficients.
        self.used_hessian_floor = bool(self.domain.sum(int(not all(np.isfinite(a).all() for a in raw))))
        floor = (system.vs, system.rr, system.rs, system.ss)
        if pointwise_floor:
            # Stationary points of the density can have singular Libxc derivatives.
            # Retain the raw GS curvature everywhere else on the Bloch grid.
            finite = (sigma > 1.e-20) & np.logical_and.reduce([np.isfinite(a) for a in raw])
            self.gs_fxc = tuple(np.where(finite, a, b) for a, b in zip(raw, floor))
        else:
            self.gs_fxc = floor if self.used_hessian_floor else raw
        self.kxc = hse_coefficients(rho, np.maximum(sigma, HSE_SIGMA_FLOOR), *args, 3, 1e-14)[5:]
        if self.domain.sum(int(not all(np.isfinite(a).all() for a in self.kxc))):
            raise FloatingPointError('Nonfinite HSE third derivative')
        self.jacobian = sigma > HSE_SIGMA_FLOOR

    def gs_response(self, rho):
        spectrum = self.domain.rfftn(rho)
        grad = self.system.gradient(spectrum)
        hartree = self.domain.irfftn(.5*self.system.coulomb*spectrum)
        return hartree + 2*gga_response(rho, grad, self.system.grad0, self.gs_fxc, self.system.divergence)

    def third(self, density):
        grad = self.system.gradient(self.domain.rfftn(density))
        fxc = self.system.vs, self.system.rr, self.system.rs, self.system.ss
        return 4*gga_third_response(density, grad, self.system.grad0, fxc, self.kxc,
                                    self.jacobian, self.system.divergence)


def force_components(repo, work, libxc=None, *, nvirt=None, nroots=2, device='cpu', comm=None, distributed=False,
                     exchange_device=None, exchange_backend="libri", casida_solver="iterative", z_solver="iterative",
                     low_rank_exchange="off", symmetry_derivatives=False):
    """Return ground, excitation-energy and total forces in eV/Å; ground-state force is unshifted."""
    op = prepare(load_case(repo, work), libxc=libxc, nvirt=nvirt, device=device, comm=comm,
                 distributed=distributed, exchange_device=exchange_device, exchange_backend=exchange_backend,
                 casida_solver=casida_solver, z_solver=z_solver, low_rank_exchange=low_rank_exchange,
                 symmetry_derivatives=symmetry_derivatives)
    return op.legacy_result(nroots)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('--libxc', type=Path)
    cli.add_argument('--nvirt', type=int)
    cli.add_argument('--nroots', type=int, default=2)
    cli.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    cli.add_argument("--exchange-device", choices=("cpu", "cuda"), help="exchange device (defaults to --device)")
    cli.add_argument("--exchange-backend", choices=("libri", "gdla"), default="libri")
    cli.add_argument("--distributed", action="store_true")
    cli.add_argument("--symmetry-derivatives", action="store_true",
                     help="Reduce explicit force contractions in the stabilizer of each selected root")
    cli.add_argument("--casida-solver", choices=SOLVERS, default="iterative")
    cli.add_argument("--z-solver", choices=SOLVERS, default="iterative")
    add_low_rank_argument(cli)
    args = cli.parse_args()
    comm = get_comm()
    result = force_components(args.repo, args.work, args.libxc, nvirt=args.nvirt, nroots=args.nroots,
                              device=args.device, comm=comm, distributed=args.distributed,
                              exchange_device=args.exchange_device, exchange_backend=args.exchange_backend,
                              symmetry_derivatives=args.symmetry_derivatives,
                              casida_solver=args.casida_solver, z_solver=args.z_solver,
                              low_rank_exchange=args.low_rank_exchange)
    if comm.rank == 0:
        for i, (omega, zerr) in enumerate(zip(result.energies, result.z_residuals)):
            print(f'State {i+1}    {omega:.10f} Ry    Z residual {zerr:.2e} Ry')
            print('Excitation-energy force (eV/Angstrom)\n', result.excitation_force[i])
            print('Total excited-state force (eV/Angstrom)\n', result.total_force[i])
