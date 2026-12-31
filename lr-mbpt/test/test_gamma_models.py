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

    def test_open_hf(self):
        self.check_gradient(molecule("dft/examples/h3", "hf", exx_c_threshold=0, exx_v_threshold=0),
                            dx=1.e-4, tol=4.e-5, nocc=1, nvirt=(1, 1))

    def test_open_gradients(self):
        require_kxc()
        for name in ("lda", "pbe", "pbe0", "hse", "rsh"):
            with self.subTest(name=name):
                g = molecule("dft/examples/h3", name, exx_c_threshold=0, exx_v_threshold=0)
                self.check_gradient(g, dx=1.e-4, tol=4.e-5, nocc=(2, 1), nvirt=(1, 1))

    def test_joint_z(self):
        require_kxc()
        state = run_scf(molecule("dft/examples/h3", "pbe"), libxc=LIBXC)
        a = GammaForce.from_scf(state, libxc=LIBXC, distributed=True)
        b = GammaForce.from_scf(state, libxc=LIBXC, z_solver="direct", casida_solver="direct")
        roots = a.solve(2)
        self.assertEqual(roots.spin_amplitudes[0].shape, (2, 1, 2, 1))
        self.assertEqual(roots.spin_amplitudes[1].shape, (2, 1, 1, 2))
        np.testing.assert_allclose(roots.energies_ry, b.solve(2).energies_ry, atol=1.e-11)
        f = a.excitation_forces(roots.amplitudes)
        np.testing.assert_allclose(f.forces, b.excitation_forces(roots.amplitudes).forces, atol=1.e-10)

    def test_forced_unrestricted_singlet(self):
        require_kxc()
        state = run_scf(molecule("lr/examples/bse_h2", "rsh"), libxc=LIBXC)
        closed = GammaForce.from_scf(state, libxc=LIBXC)
        spin = GammaForce.from_scf(state, libxc=LIBXC, unrestricted=True, low_rank_exchange="all")
        x = closed.solve(1).amplitudes[0]
        y = np.tile(x.ravel(), 2)/np.sqrt(2)
        np.testing.assert_allclose(spin.tda(y), np.tile(closed.tda(x), 2)/np.sqrt(2), atol=1.e-10)
        np.testing.assert_allclose(spin.excitation_forces(y).forces,
                                   closed.excitation_forces(x).forces, atol=1.e-9)
