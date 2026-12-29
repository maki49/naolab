"""Analytic singlet TDA excitation forces for a closed-shell Gamma LDA calculation."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from abacus_io import (cell_geometry, read_charge_mesh,
                       read_gamma_wavefunctions, read_input, read_stru, read_upf_header)
from linalg.parallel import get_comm
from lr.gamma_force import GammaOrbitals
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


def load_case(repo, work):
    inp = read_input(work / 'INPUT')
    out = work / ('OUT.' + inp.get('suffix', 'ABACUS'))
    fields = read_input(out / 'INPUT.info')
    if (fields['gamma_only'], fields['nspin'], fields['dft_functional'].lower()) != ('1', '1', 'lda'):
        raise ValueError('Expected a Gamma closed-shell LDA calculation')
    ks = fields['esolver_type'].lower() == 'ksdft'
    if not ks and (fields['lr_target_spin'], fields['xc_kernel'], fields['bse_tda']) != ('singlet', 'lda', 'tda'):
        raise ValueError('Expected a singlet LDA TDA calculation')
    stru = read_stru(work / 'STRU')
    if stru['coord_type'] != 'Cartesian':
        raise ValueError('This driver expects Cartesian positions in units of LATTICE_CONSTANT')
    orbital_dir = work / inp['orbital_dir'] if 'orbital_dir' in inp else repo / 'tests/PP_ORB'
    pp_dir = work / inp['pseudo_dir'] if 'pseudo_dir' in inp else repo / 'tests/PP_ORB'
    orbitals = [str(orbital_dir / el['orb_file']) for el in stru['species']]
    valence = []
    for el in stru['species']:
        head = read_upf_header(pp_dir / el['pp_file'])
        if head.get('core_correction', '').upper() != 'F' or head.get('pseudo_type') != 'NC':
            raise ValueError('This driver requires norm-conserving UPF2 potentials without NLCC')
        valence.append(float(head['z_valence']))
    lattice, sites, species = cell_geometry(stru)
    mesh = read_charge_mesh((out / 'running_scf.log').read_text())
    c, eps, occ = read_gamma_wavefunctions(out / 'wf_nao.txt')
    projectors = [str(pp_dir / el['pp_file']) for el in stru['species']]
    if ks:
        fields.update(nvirt=len(eps)-np.count_nonzero(occ > 1.), nocc="-1")
    return GammaOrbitals(lattice, sites, species, orbitals, projectors, np.array(valence)[species],
                         mesh, c, eps, occ, fields, out=out)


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
