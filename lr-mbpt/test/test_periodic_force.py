"""Force and gauge checks with three k points and a nonzero orbital response."""
from pathlib import Path
import unittest

import numpy as np

from abacus_io import read_input, read_stru
from dft import System, read_system, run_scf
from dft.src.radial import RadialTables
from lr.periodic_force import PeriodicForce
from lr.test.test_gamma_force import LIBXC, require_kxc


H2 = Path(__file__).resolve().parents[2]/"relax/examples/h2"


class PeriodicForceTest(unittest.TestCase):
    def check_force(self, functional, *, symmetric=False):
        require_kxc()
        mesh = read_system(H2)
        structure = read_stru(H2/"STRU")
        atoms = structure["species"][0]["atom"]
        if not symmetric:
            atoms.extend([dict(atoms[0], coord=coord) for coord in ([2.8, 1.8, 1.], [4.18, 1.45, 1.2])])
        inputs = dict(read_input(H2/"INPUT"), nbands=len(atoms), dft_functional=functional, exx_ccp_rmesh_times=1)
        g = System(inputs=inputs, structure=structure, kpoints=(mesh.k, mesh.weights), base=H2)
        delta = np.zeros_like(g.sites)
        delta[1, 0] = .001
        with RadialTables(g) as radial:
            def solve(offset):
                state = run_scf(g.with_positions(g.sites+offset*delta), radial=radial, libxc=LIBXC)
                op = PeriodicForce.from_scf(state, libxc=LIBXC, radial=radial)
                return op, op.solve(2)
            op, roots = solve(0)
            force = op.excitation_forces(roots.amplitudes)
            self.assertLess(force.z_residuals.max(), 1.e-10)
            phased = op.excitation_forces(roots.amplitudes[0]*np.exp(.73j))
            np.testing.assert_allclose(force.forces[:1], phased.forces, atol=1.e-10)
            plus, minus = (solve(i)[1].energies_ry for i in (1, -1))
            np.testing.assert_allclose(force.forces[:, 1, 0], (minus-plus)/.002, atol=5.e-6, rtol=0)

    def test_lda(self):
        self.check_force("lda")

    def test_hse(self):
        self.check_force("hse")

    def test_hse_at_stationary_density(self):
        self.check_force("hse", symmetric=True)
