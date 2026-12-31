"""Collinear magnetic little groups, including an antiferromagnetic half translation."""
from importlib.util import find_spec
import unittest

import numpy as np

from dft import run_scf
from lr.finite_q import FiniteQTDA
from lr.gamma_force import GammaForce
from lr.test.test_gamma_force import LIBXC, require_kxc
from lr.test.test_gamma_models import molecule


def antiferromagnet(nk=1, *, name="lda"):
    g = molecule("lr/examples/bse_h2", name, nspin=2, nx=48, ny=48, nz=48)
    g.initial = np.array([[.9, .1], [.1, .9]])
    if nk == 1:
        g.lattice *= 1.5
        g.sites[:] = [[3.9, 6, 6], [8.1, 6, 6]]
    else:
        g.sites[:, 0] = [2, 6]
        g.k = np.zeros((nk, 3))
        g.k[:, 0] = np.arange(nk)/nk
        g.weights = np.ones(nk)/nk
    return g


@unittest.skipUnless(find_spec("stateid") and find_spec("spgrep"), "requires stateid[symmetry]")
class MagneticGroup(unittest.TestCase):
    def test_antiferromagnetic_translation(self):
        state = run_scf(antiferromagnet(3), symmetry=1, libxc=LIBXC)
        self.assertEqual(len(state["irreducible_indices"]), 2)
        self.assertGreater(abs(np.diff(state["spin_density"], axis=0)).max(), .1)
        op = FiniteQTDA.from_scf(state, [1/3, 0, 0], libxc=LIBXC)
        sym = op.symmetry
        self.assertTrue(any(o.flip and np.array_equal(o.w, np.eye(3)) for o in sym.operations))
        self.assertTrue(sym.anti.flip)
        ref = op.solve(6, solver="direct")
        roots = op.solve(6, symmetry=True, initial_guess=ref.x)
        np.testing.assert_allclose(roots.energies_ry, ref.energies_ry, atol=1.e-10)
        self.assertLess(roots.full_residuals().max(), 1.e-10)
        transformed = sym.anti_transform(roots.x)
        np.testing.assert_allclose(op.apply_block(transformed), roots.energies_ry*transformed, atol=1.e-10)
        label = roots.irrep_indices[0]
        sub = op.solve(1, irreps=[label])
        self.assertAlmostEqual(sub.energies_ry[0], ref.energies_ry[0], places=10)

    def test_conjugate_translation_pair(self):
        # Three copies of a polar basis in a triclinic cell. The translation
        # group C3 has two complex irreps interchanged by conjugation.
        from types import SimpleNamespace
        from linalg.parallel import get_comm
        from lr.irrep import solve_irreps
        from lr.magnetic import MagneticBlock, MagneticSymmetry, real_roots
        from lr.transitions import TransitionSpace
        lattice = np.array([[9., 0., 0.], [.3, 4., 0.], [.4, .8, 5.]])
        frac = np.array([[i/3, .07, .17] for i in range(3)] + [[i/3+.11, .29, .33] for i in range(3)])
        g = SimpleNamespace(lattice=lattice, sites=frac @ lattice, species=[0]*3+[1]*3,
                            mesh=(18, 16, 20), k=np.zeros((1, 3)), weights=np.ones(1), comm=get_comm(),
                            basis=SimpleNamespace(orbital_indices=lambda it: [(0, 0, 0, 0)]),
                            s=np.eye(6)[None], c=np.tile(np.eye(6), (2, 1, 1, 1)),
                            e=np.tile([-1.]*3+[1.]*3, (2, 1, 1)), initial_moments=np.repeat([1., 0.], 3))
        space = TransitionSpace.build([3, 0], 6, 1)
        sym = MagneticSymmetry(g, space, np.zeros(3), np.array([0]))
        def apply(x):
            a = x.reshape(3, 3)
            y = (2+np.arange(3)[:, None]-np.arange(3)[None, :]) % 3
            diagonal = (2+y)*a
            return (diagonal+np.roll(a, 1, (0, 1))+np.roll(a, -1, (0, 1))).ravel()
        op = SimpleNamespace(g=g, symmetry=sym, gaps=2*np.ones(9), apply=apply)
        op.irrep = lambda label: MagneticBlock(op, label)
        energies, x, _, labels = solve_irreps(op, None, 1, 1.e-10, "direct")
        self.assertEqual(len(set(labels)), 2)
        np.testing.assert_allclose(energies, [1., 1.], atol=1.e-10)
        x = real_roots(energies, x, 1.e-10)
        np.testing.assert_allclose(x.T @ x, np.eye(2), atol=1.e-10)
        np.testing.assert_allclose(np.column_stack([apply(v) for v in x.T]), x, atol=1.e-10)

    def test_zone_edge_multiplet(self):
        state = run_scf(antiferromagnet(2), symmetry=1, libxc=LIBXC)
        op = FiniteQTDA.from_scf(state, [.5, 0, 0], libxc=LIBXC)
        roots = op.solve(1, symmetry=True)
        self.assertEqual(len(roots.energies_ry), 2)
        np.testing.assert_allclose(roots.energies_ry, op.solve(2).energies_ry, atol=1.e-10)
        self.assertLess(roots.full_residuals().max(), 1.e-10)

    def test_unequal_windows(self):
        state = run_scf(molecule("dft/examples/h3", "pbe0"), symmetry=1, libxc=LIBXC)
        op = FiniteQTDA.from_scf(state, [0]*3, nocc=(2, 1), nvirt=(1, 1), libxc=LIBXC)
        self.assertFalse(any(o.flip for o in op.symmetry.operations))
        roots = op.solve(2, symmetry=True)
        np.testing.assert_allclose(roots.energies_ry, op.solve(2).energies_ry, atol=1.e-10)
        self.assertLess(roots.full_residuals().max(), 1.e-10)

    def test_gamma(self):
        require_kxc()
        state = run_scf(antiferromagnet(name="pbe"), symmetry=1, libxc=LIBXC)
        self.assertGreater(abs(np.diff(state["spin_density"], axis=0)).max(), .1)
        op = GammaForce.from_scf(state, libxc=LIBXC, symmetry=True, distributed=True)
        full = GammaForce.from_scf(state, libxc=LIBXC)
        a, b = op.solve(2), full.solve(2)
        self.assertTrue(any(o.flip for o in op.symmetry.operations))
        self.assertTrue(np.isrealobj(a.x))
        np.testing.assert_allclose(a.energies_ry, b.energies_ry, atol=1.e-11)
        np.testing.assert_allclose(op.excitation_forces(a.amplitudes).forces,
                                   full.excitation_forces(b.amplitudes).forces, atol=1.e-10)
