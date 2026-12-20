"""Analytic limits, phases, degeneracies and an independent dense SCF check."""
import unittest

import numpy as np
from scipy.constants import physical_constants

from ste import STEModel, displacements_bohr


def mesh(n):
    return np.arange(n)[:, None]*np.array([[1., 0., 0.]])/n


class SolverTest(unittest.TestCase):
    def test_local_holstein(self):
        # Flat exciton and phonon bands. A phase winding translates the minimum.
        for n in (1, 2, 5):
            q = mesh(n)
            coupling, omega, energy = .06, .02, 1.5
            E = np.full((n, 1), energy)
            w = np.full((n, 1), omega)
            G = np.full((n, 1, n, 1, 1), coupling)
            modes = np.tile(np.eye(3, 1), (n, 1, 1))
            model = STEModel(q, E, w, G, eigenvectors=modes, masses_u=[2.])
            initial = np.exp(-2j*np.pi*q[:, :1])
            s = model.solve(initial)
            gain = coupling**2/omega
            np.testing.assert_allclose(abs(s.a)**2, 1/n, atol=1e-13)
            np.testing.assert_allclose(s.b, initial*coupling/omega, atol=1e-13)
            np.testing.assert_allclose(s.mode_energy_ry, gain/n, atol=1e-13)
            self.assertAlmostEqual(s.formation_ry, -gain)
            self.assertAlmostEqual(s.emission_ry, energy - 2*gain)
            self.assertAlmostEqual(s.stokes_shift_ry(energy+.7), .7 + 2*gain)
            scales = np.array([0., .25, 1., 1.2])
            ground, excited = model.energy_surface(s.b, scales)
            np.testing.assert_allclose(ground, gain*scales**2)
            np.testing.assert_allclose(excited[:, 0], s.energy_ry + gain*(scales-1)**2)
            cells = np.arange(n)[:, None]*np.array([[1, 0, 0]])
            u = displacements_bohr(model, s.b, cells)
            mass = 2*physical_constants["atomic mass constant"][0]/physical_constants["electron mass"][0]
            ref = np.zeros((n, 1, 3))
            ref[1 % n, 0, 0] = -2*coupling/omega/np.sqrt(omega*mass)
            np.testing.assert_allclose(u, ref, atol=1e-13)

    def test_complex_multiband(self):
        # Independently assemble every matrix in the full exciton basis.
        rng = np.random.default_rng(4)
        E = np.array([[1., 1.1], [1.05, 1.3], [1.15, 1.2]])
        w = np.array([[.03, .045], [.02, .02], [.02, .02]])
        G = .01*(rng.normal(size=(3, 2, 3, 2, 2)) + 1j*rng.normal(size=(3, 2, 3, 2, 2)))
        G[0] += G[0].conj().swapaxes(-2, -1)
        G[2] = np.roll(G[1].conj().swapaxes(-2, -1), 1, axis=1)
        full = np.zeros((3, 2, 3, 2, 3, 2), complex)
        for i, Q in np.ndindex(3, 3):
            full[i, :, (i+Q) % 3, :, Q] = G[i, :, Q]
        full = full.reshape(3, 2, 6, 6)
        model = STEModel(mesh(3), E, w, G)
        s = model.solve(mixing=.7, tol=1e-12)
        a = s.a.ravel()
        b = (a.conj() @ full @ a).conj()/w
        np.testing.assert_allclose(s.b, b, atol=1e-12)
        h = np.diag(E.ravel()) - 2/3*np.einsum("qv,qvij->ij", b, full)
        np.testing.assert_allclose(h @ a, s.emission_ry*a, atol=1e-11)
        self.assertAlmostEqual(np.linalg.eigvalsh(h)[0], s.emission_ry)
        self.assertAlmostEqual(s.energy_ry, (abs(a)**2 @ E.ravel()) - np.sum(w*abs(b)**2)/3)
        with self.assertRaisesRegex(RuntimeError, "converge"):
            model.solve(mixing=1e-6, maxiter=1)

        # Rotate a degenerate pair independently at +q and -q, and rephase Gamma.
        U = np.array([np.diag([1j, -1]), np.array([[1, 1j], [1j, 1]])/np.sqrt(2),
                      np.array([[0, 1], [-1j, 0]])])
        modes = np.tile(np.eye(3, 2), (3, 1, 1))
        rotated = np.einsum("qvu,qvimn->quimn", U, G)
        other = STEModel(mesh(3), E, w, rotated, eigenvectors=modes @ U, masses_u=[1.])
        t = other.solve(mixing=.7, tol=1e-12)
        self.assertAlmostEqual(s.energy_ry, t.energy_ry)
        cells = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
        ref = STEModel(mesh(3), E, w, G, eigenvectors=modes, masses_u=[1.])
        np.testing.assert_allclose(displacements_bohr(ref, s.b, cells),
                                   displacements_bohr(other, t.b, cells), atol=1e-10)
        # Change both grid order and the phases of the bare excitons.
        phase = np.exp(1j*rng.normal(size=E.shape))
        rephased = G.copy()
        for i, Q in np.ndindex(3, 3):
            rephased[i, :, Q] *= phase[(Q+i) % 3, :, None].conj()*phase[Q, None, :]
        order = [2, 0, 1]
        shuffled = STEModel(mesh(3)[order], E[order], w[order], rephased[order][:, :, order])
        initial = np.array([[1., 0.]]*3)*phase.conj()
        result = shuffled.solve(initial[order], mixing=.7, tol=1e-12)
        np.testing.assert_allclose(result.b, s.b[order], atol=1e-10)
        self.assertAlmostEqual(result.energy_ry, s.energy_ry)

    def test_zero_and_invalid_inputs(self):
        E = np.array([[1.], [.8]])
        w = np.array([[0.], [.2]])
        G = np.zeros((2, 1, 2, 1, 1))
        model = STEModel(mesh(2), E, w, G)
        s = model.solve()
        np.testing.assert_allclose(s.b, 0.)
        self.assertEqual(s.formation_ry, 0.)
        self.assertEqual(s.stokes_shift_ry(1.), 1.-.8)
        for kwargs in (dict(mixing=0.), dict(initial=E*0), dict(maxiter=0)):
            with self.assertRaises(ValueError):
                model.solve(**kwargs)
        with self.assertRaisesRegex(ValueError, "Complex distortion"):
            model.energy_surface(1j*w, [0., 1.])
        with self.assertRaisesRegex(ValueError, "partner"):
            STEModel(mesh(3)[:2], E, w, G)
        G[1, 0, 0] = 1.
        with self.assertRaisesRegex(ValueError, "reciprocity"):
            STEModel(mesh(2), E, w, G)
        with self.assertRaisesRegex(ValueError, "zero-frequency"):
            STEModel(mesh(2), E, 0*w, G)
