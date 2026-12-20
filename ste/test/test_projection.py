"""One-body scattering and the real-space marginal of a two-particle state."""
from types import SimpleNamespace
import unittest

import numpy as np

from lr.excitons import ExcitonBasis, ExcitonSector
from ste import carrier_densities


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(301)
        def random(shape):
            return rng.normal(size=shape) + 1j*rng.normal(size=shape)

        # Two spin channels with different valence and conduction windows.
        self.k = np.arange(3)[:, None]*np.array([[1/3, 0., 0.]])
        psi = np.linalg.qr(random((2, 3, 4, 3)))[0]
        g = SimpleNamespace(nspin=2, k=self.k, weights=np.ones(3)/3, psi=psi, e=np.zeros((2, 3, 3)))
        self.roots = []
        for i, q in enumerate(self.k):
            blocks = [(s, None, slice(0, n), slice(n, 3), None) for s, n in enumerate((1, 2))]
            sector = SimpleNamespace(g=g, q=q, partner=(np.arange(3)+i) % 3, spin_blocks=blocks)
            x = np.linalg.qr(random((12, 2)))[0].T
            amps = {0: x[:, :6].reshape(2, 3, 1, 2), 1: x[:, 6:].reshape(2, 3, 2, 1)}
            self.roots.append(SimpleNamespace(sector=sector, energies_ry=np.ones(2), spin_amplitudes=amps))
        self.p = random((5, 2, 3, 3, 3))
        a = random((3, 2))
        self.a = a/np.linalg.norm(a)

    def test_batched_scattering(self):
        basis = ExcitonBasis(self.roots)
        blocks = list(basis.scattering(self.k[1], self.p))
        self.assertEqual(len(blocks), 3)
        for j, i, values in blocks:
            self.assertEqual(j, (i+1) % 3)
            ref = np.zeros_like(values)
            for spin, no in enumerate((1, 2)):
                X, Y = (self.roots[t].spin_amplitudes[spin] for t in (i, j))
                for nu, m, n, k in np.ndindex(5, 2, 2, 3):
                    p = self.p[nu, spin]
                    e = X[n, k] @ p[(k+i) % 3, no:, no:].T
                    h = p[k, :no, :no].T @ X[n, (k+1) % 3]
                    ref[nu, m, n] += np.vdot(Y[m, k], e-h)
            np.testing.assert_allclose(values, ref, atol=1e-13)

    def test_trace(self):
        cells = np.arange(3)[:, None]*np.array([[1, 0, 0]])
        electron, hole = carrier_densities(self.roots, self.a, cells)
        # Explicit wavefunction on the entire electron x hole grid.
        phase = np.exp(2j*np.pi*self.k @ cells.T)/np.sqrt(3)
        rho = np.zeros((12, 12))
        for spin, no in enumerate((1, 2)):
            psi = self.roots[0].sector.g.psi[spin]
            phi = (phase[:, :, None, None]*psi[:, None]).reshape(3, 12, 3)
            wave = np.zeros_like(rho, complex)
            for Q, root in enumerate(self.roots):
                for n, k in np.ndindex(2, 3):
                    c = root.spin_amplitudes[spin][n, k]
                    wave += self.a[Q, n]*phi[k, :, :no].conj() @ c @ phi[(k+Q) % 3, :, no:].T
            rho += abs(wave)**2
        self.assertAlmostEqual(rho.sum(), 1.)
        np.testing.assert_allclose(electron.ravel(), rho.sum(axis=0), atol=1e-13)
        np.testing.assert_allclose(hole.ravel(), rho.sum(axis=1), atol=1e-13)

    def test_full_bse_unsupported(self):
        g = SimpleNamespace(nspin=1)
        states = SimpleNamespace(energies=np.ones(1), y=np.full((2, 1), .1))
        with self.assertRaisesRegex(ValueError, "tda=True"):
            ExcitonSector.from_bse(g, states, 1)
