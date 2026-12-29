"""Analytic singlet TDA excitation forces for a closed-shell Gamma LDA calculation."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from linalg.parallel import get_comm
from lr.gamma_force import load_case
from lr.gamma_response import prepare
from lr.solvers import SOLVERS

# Use the output units of the source calculation (source_base/constants.h).
RY_EV = 13.605698
BOHR_ANG = 0.5291770


@dataclass
class ForceResult:
    energies: np.ndarray
    excitation_terms: dict
    ground_force: np.ndarray
    z_residuals: np.ndarray

    @property
    def excitation_force(self):
        return sum(self.excitation_terms.values())

    @property
    def total_force(self):
        return self.ground_force + self.excitation_force


def force_components(repo, work, libxc=None, *, check_two_center=False, comm=None, distributed=False,
                     casida_solver="iterative", z_solver="iterative", symmetry_derivatives=False):
    """Compute Gamma LDA forces collectively and return all roots on each rank."""
    g = load_case(repo, work)
    force = prepare(g, libxc=libxc, comm=comm, distributed=distributed, casida_solver=casida_solver,
                    z_solver=z_solver, symmetry_derivatives=symmetry_derivatives, check_two_center=check_two_center)
    return force.legacy_result(int(g.fields['lr_nstates']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('--libxc', type=Path)
    cli.add_argument("--distributed", action="store_true")
    cli.add_argument("--symmetry-derivatives", action="store_true",
                     help="Reduce explicit force contractions in the stabilizer of each selected root")
    cli.add_argument("--casida-solver", choices=SOLVERS, default="iterative")
    cli.add_argument("--z-solver", choices=SOLVERS, default="iterative")
    args = cli.parse_args()
    comm = get_comm()
    result = force_components(args.repo, args.work, args.libxc, comm=comm, distributed=args.distributed,
                              symmetry_derivatives=args.symmetry_derivatives,
                              casida_solver=args.casida_solver, z_solver=args.z_solver)
    if comm.rank != 0:
        raise SystemExit(0)
    for i, (omega, residual) in enumerate(zip(result.energies, result.z_residuals)):
        print(f'State {i+1}    {omega:.9f} Ry    Z stationarity residual {residual:.2e} Ry')
        print('Excitation-energy force (eV/Angstrom)\n', result.excitation_force[i])
        print('Total excited-state force (eV/Angstrom)\n', result.total_force[i])
