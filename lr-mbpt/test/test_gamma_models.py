"""Compare analytic Gamma derivatives with an independent TDA energy path."""
from pathlib import Path
import unittest

import numpy as np

from abacus_io import read_input, read_stru
from dft import System, run_scf
from lr.finite_q import FiniteQTDA
from lr.gamma_force import GammaForce
from lr.test.test_gamma_force import LIBXC, require_kxc


ROOT = Path(__file__).resolve().parents[2]


def molecule(folder, name, **settings):
    base = ROOT/folder
    inputs = dict(read_input(base/"INPUT"), dft_functional=name, scf_thr=1.e-11, exx_ccp_rmesh_times=1)
    inputs.update(settings)
    return System(inputs=inputs, structure=read_stru(base/"STRU"), base=base)


class GammaModels(unittest.TestCase):
    def check_gradient(self, g, *, dx=1.e-5, tol=5.e-6, **options):
        def energy(point):
            state = run_scf(point, libxc=LIBXC)
            sector = FiniteQTDA.from_scf(state, [0]*3, libxc=LIBXC, **options)
            return state["energy_Ry"] + sector.solve(1).energies_ry[0]

        state = run_scf(g, forces=True, libxc=LIBXC)
        op = GammaForce.from_scf(state, libxc=LIBXC, **options)
        root = op.solve(1)
        result = op.excitation_forces(root.amplitudes[0])
        self.assertLess(result.z_residuals.max(), 1.e-9)
        step = np.zeros_like(g.sites)
        step[0, 0] = dx
        fd = (energy(g.with_positions(g.sites-step))-energy(g.with_positions(g.sites+step)))/(2*dx)
        self.assertAlmostEqual((state["forces_Ry_per_bohr"]+result.forces[0])[0, 0], fd, delta=tol)

    def test_hf(self):
        self.check_gradient(molecule("lr/examples/bse_h2", "hf"), tol=1.e-5)

    def test_scalar_gga(self):
        require_kxc()
        for name in ("pbe", "pbe0", "rsh"):
            with self.subTest(name=name):
                self.check_gradient(molecule("relax/examples/water-hse", name), nvirt=2, dx=1.e-4)
