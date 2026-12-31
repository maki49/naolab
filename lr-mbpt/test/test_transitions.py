"""Spin-resolved transition indexing and forced unrestricted references."""
from pathlib import Path
import unittest

import numpy as np

from dft import run_scf
from lr.finite_q import FiniteQTDA
from lr.transitions import TransitionSpace


ROOT = Path(__file__).resolve().parents[2]


class Transitions(unittest.TestCase):
    def test_windows(self):
        # Majority and minority orbitals need not start at the same band.
        s = TransitionSpace.build([5, 3], 11, 2, (5, 3), (6, 8))
        self.assertEqual(s.size, 108)
        pair = s.amplitudes(np.arange(2*s.size).reshape(2, -1))
        self.assertEqual(pair[1].shape, (2, 2, 3, 8))
        self.assertEqual(pair[1][1, 0, 0, 0], 168)
        equal = TransitionSpace.build([5, 3], 11, 2, 2, 3)
        self.assertEqual([b.shape for b in equal.blocks], [(2, 2, 3)]*2)
        self.assertEqual(TransitionSpace.build([0, 1], 2, 1).blocks[0].spin, 1)
        for n in ([1, 2, 3], [1, 4], 0, -1, 1.5):
            with self.assertRaises(ValueError):
                TransitionSpace.build([5, 3], 11, 2, n)

    def test_forced(self):
        state = run_scf(ROOT/"lr/examples/bse_h2")
        q = [1/3, 0, 0]
        scalar = FiniteQTDA.from_scf(state, q)
        other = FiniteQTDA.from_scf(state, q, unrestricted=True)
        x = np.array([.7, -.5j, .2])
        np.testing.assert_allclose(other.apply(np.tile(x, 2)), np.tile(scalar.apply(x), 2), atol=1.e-9)
        a = other.solve(2)
        b = other.solve(2, initial_guess=a.x)
        np.testing.assert_allclose(a.energies_ry, b.energies_ry, atol=1.e-10)

    def test_double_input(self):
        state = run_scf(ROOT/"dft/examples/h3")
        a = FiniteQTDA.from_scf(state, [0]*3, nocc=(2, 1), nvirt=(1, 2))
        b = FiniteQTDA.from_scf(dict(state, nocc="2 1", nvirt="1 2"), [0]*3)
        self.assertEqual(a.space, b.space)
        self.assertEqual(a.gaps.size, 12)
        self.assertEqual(FiniteQTDA.from_scf(state, [0]*3, nocc=1, nvirt=1).gaps.size, 6)
