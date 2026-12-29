"""Transport across orbital rotations, finite displacements and level crossings."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ao import cross_overlap
from dft import read_system
from dft.src.radial import RadialTables
from lr.solvers import casida_roots, hermitian_eigenpairs
from lr.state_track import Reference, energy_groups, project_amplitudes, select_group


class TrackingTest(unittest.TestCase):
    def test_ordered_overlap(self):
        g = read_system(Path(__file__).resolve().parents[2]/"relax/examples/h2")
        with RadialTables(g) as tables:
            a = g.sites
            b = a + [[.01, 0, 0], [0, 0, 0]]
            s = cross_overlap(tables.ao, g.lattice, a, b, g.species, g.k)
            t = cross_overlap(tables.ao, g.lattice, b, a, g.species, g.k)
            np.testing.assert_allclose(s, t.conj().swapaxes(1, 2), atol=1e-12)
            self.assertGreater(np.max(abs(s-t)), 1e-4)

    def test_projection(self):
        old = np.eye(4)[None]
        o = np.array([[0, 1], [-1, 0.]])
        v = np.array([[1, 1j], [1j, 1]])/np.sqrt(2.)
        new = np.zeros((1, 4, 4), complex)
        new[0, :2, :2], new[0, 2:, 2:] = o, v
        x = np.eye(4)[:, :2]
        y = project_amplitudes(old, new, old*.9, x, 2)
        np.testing.assert_allclose(y[:, 0].reshape(2, 2), .81*o.T @ x[:, 0].reshape(2, 2) @ v.conj())
        ref = Reference(None, old, x, (0,), np.ones(1))
        roots = SimpleNamespace(x=y[:, ::-1]/.81, energies_ry=np.array([1., 2.]))
        i, _, info = select_group(roots, 0, 0., ref, y)
        self.assertEqual(i, 1)
        self.assertAlmostEqual(info["overlap"], .81)

    def test_initial_guess(self):
        gaps = np.arange(1., 101.)
        initial = np.eye(100, 2)*.85
        with patch("lr.solvers.hermitian_eigenpairs", wraps=hermitian_eigenpairs) as spy:
            casida_roots(lambda x: gaps*x, gaps, 2, 1e-10, initial_guess=initial)
        guess = spy.call_args_list[0].kwargs["initial_guess"]
        np.testing.assert_allclose(guess @ guess.T, np.eye(100, 2) @ np.eye(2, 100))
        np.testing.assert_array_equal(initial, np.eye(100, 2)*.85)

    def test_group_rotation_and_splitting(self):
        self.assertEqual(energy_groups(np.array([1.6, 1., 1.3]), .5), [(1, 2), (0,)])
        self.assertEqual(energy_groups(np.ones(2), 0.), [(0,), (1,)])
        old = np.eye(4)[:, :2]
        u = np.array([[1, 1j], [1j, 1]])/np.sqrt(2.)
        ref = Reference(None, None, old, (0, 1), u.conj()[:, 1])
        rotated = np.column_stack((np.eye(4)[:, 2], old@u, np.eye(4)[:, 3]))
        roots = SimpleNamespace(x=rotated, energies_ry=np.array([0., 1., 1., 2.]))
        _, group, info = select_group(roots, 0, 1e-6, ref, old)
        self.assertEqual(group, (1, 2))
        np.testing.assert_allclose(info["singular_values"], [1., 1.])
        self.assertAlmostEqual(info["score"], 1.)
        roots.energies_ry[2] += 1.e-4
        _, group, info = select_group(roots, 0, 1e-6, ref, old)
        self.assertTrue(info["ambiguous"])
        self.assertAlmostEqual(info["old_coverage"], .5)
        self.assertEqual(group, (1,))
        _, _, info = select_group(roots, 0, 1e-6, ref, old, reference_first=True)
        self.assertAlmostEqual(info["score"], 1.)
