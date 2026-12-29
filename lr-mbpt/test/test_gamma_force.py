"""Selected real-Gamma gradients from a single in-memory eigensystem."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dft import read_system, run_scf
from lr.gamma_force import GammaForce
from xc import derivatives_lda


ROOT = Path(__file__).resolve().parents[2]
LIBXC = os.environ.get("NAOLAB_LIBXC")


def require_kxc():
    try:
        derivatives_lda(np.array([.1]), LIBXC)
    except ValueError as e:
        if "KXC" in str(e):
            raise unittest.SkipTest(str(e))
        raise


class AnalyticForce(unittest.TestCase):
    def test_lda(self):
        require_kxc()
        g = read_system(ROOT/"relax/examples/water")
        state = run_scf(g, forces=True, libxc=LIBXC)
        op = GammaForce.from_scf(state, nvirt=2, libxc=LIBXC)
        roots = op.solve(2)
        np.testing.assert_allclose(roots.energies_ry, [.61096134, .74777141], atol=2e-8, rtol=0)
        x = roots.amplitudes
        f = op.excitation_forces(x)
        self.assertLess(f.z_residuals.max(), 1e-10)
        mixed = op.excitation_forces(np.stack([x[1], -x[0], 2*x[0]]))
        np.testing.assert_allclose(mixed.forces, [f.forces[1], f.forces[0], 4*f.forces[0]], atol=1e-10)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"scf.npz"
            np.savez(path, **state)
            saved = GammaForce.from_scf(path, nvirt=2, libxc=LIBXC, casida_solver="direct", z_solver="direct")
            np.testing.assert_allclose(saved.excitation_forces(x[0]).forces[0], f.forces[0], atol=1e-10)
        self.check_difference(g, f.forces[0] + state["forces_Ry_per_bohr"], .0005, 4.e-6)

    def test_hse(self):
        require_kxc()
        g = read_system(ROOT/"relax/examples/water-hse")
        state = run_scf(g, forces=True, libxc=LIBXC)
        op = GammaForce.from_scf(state, nvirt=2, libxc=LIBXC)
        roots = op.solve(2)
        np.testing.assert_allclose(roots.energies_ry, [.64448205, .79136266], atol=2e-8, rtol=0.)
        f = op.excitation_forces(roots.amplitudes[0])
        self.assertLess(f.z_residuals.max(), 1e-10)
        self.check_difference(g, f.forces[0]+state["forces_Ry_per_bohr"], 1e-5, 5e-6)

    def check_difference(self, g, expected, step, tol):
        def energy(dx):
            moved = g.sites.copy()
            moved[0, 0] += dx
            state = run_scf(g.with_positions(moved), libxc=LIBXC)
            op = GammaForce.from_scf(state, nvirt=2, libxc=LIBXC)
            return state["energy_Ry"]+op.solve(2).energies_ry[0]
        self.assertAlmostEqual(expected[0, 0], (energy(-step)-energy(step))/(2*step), delta=tol)
