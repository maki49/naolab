"""Fixed-orbital finite differences and two-phonon normalization."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import physical_constants

from ao.test.sampled import density_pair, project_field, sample_bloch
from dfpt.ground import GroundState
from dfpt.response import WaveVector
from dfpt.second_order import FiniteDisplacements, calculate, project_modes
from dft import run_scf


class SecondOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2"
        cls.g = GroundState.from_scf(run_scf(case))

    def test_tiled_basis_motion(self):
        g = self.g
        self.assertFalse(hasattr(g, "grad"))
        chi, grad, dv = sample_bloch(g.grid.integrator, g.k, g.grid.npoints, gradients=True)
        wave = WaveVector(g, g.k[1])
        density, ket = wave._basis_motion
        self.assertFalse(hasattr(g, "chi"))
        for atom, axis in np.ndindex(len(g.sites), 3):
            mask = g.ints.atoms == atom
            eta = -grad[:, axis]*mask
            ref = np.zeros(chi.shape[1], complex)
            for k, K in enumerate(wave.partner):
                ref += g.weights[k]*(density_pair(eta[K], g.p[k], chi[k])
                                    + density_pair(chi[K], g.p[K], eta[k]))
                np.testing.assert_allclose(ket[0, k, axis]*mask,
                                           project_field(chi[k], g.v, eta[k], dv), atol=1e-13)
            np.testing.assert_allclose(density[0, atom, axis], ref, atol=1e-13)

    def test_translated_derivatives(self):
        # A local field in cell R depends on coordinates in cells R and R+1.
        # q and q' need not be opposite. Use shuffled grids, including a Gamma-only phonon mesh.
        g = self.g
        for q in (g.k[[1, 2, 0]], np.array([[.5, 0, 0], [0, 0, 0]]), np.zeros((1, 3), int)):
            k = q if len(q) == 2 else g.k
            with patch.multiple(g, k=k, weights=np.full(len(k), 1/len(k))):
                fd = FiniteDisplacements(g, q)

            def potential(u):
                x, y = u[:, 0, 0], u[:, 1, 0]
                z = np.roll(x, -1)
                local = 2*x + 1.5*x**2 + y*z + 2*x*z
                return (fd.phase.conj() @ local)[:, None, None, None]*np.ones((3, 2, 2))

            with patch.object(fd, "potential_change", potential):
                second, first = fd.cartesian()
            z = np.exp(2j*np.pi*q[:, 0])
            np.testing.assert_allclose(first[:, 0], 2., atol=1e-12)
            np.testing.assert_allclose(second[:, :, 0, 0, 0, 0, 0], 3+2*(z[:, None]+z[None, :]), atol=1e-12)
            np.testing.assert_allclose(second[:, :, 0, 3, 1, 0, 1], np.tile(z[:, None], (1, len(q))), atol=1e-12)
            np.testing.assert_allclose(second, second.transpose(1, 0, 3, 2, 4, 5, 6), atol=1e-12)

    def test_complex_modes(self):
        rng = np.random.default_rng(8)
        e = np.linalg.qr(rng.normal(size=(2, 3, 3))+1j*rng.normal(size=(2, 3, 3)))[0]
        w = np.array([[.01, .02, .03], [.03, .04, 0.]])
        d2 = rng.normal(size=(2, 2, 3, 3, 2, 4, 3, 3))
        g2 = project_modes(d2, [2.], w**2, e, w > 0)
        mass = 2*physical_constants["atomic mass constant"][0]/physical_constants["electron mass"][0]
        for i, j, a, b in np.ndindex(2, 2, 3, 3):
            if w[i, a]*w[j, b] == 0:
                np.testing.assert_array_equal(g2[i, j, a, b], 0.)
            else:
                ref = sum(e[i, x, a]*e[j, y, b]*d2[i, j, x, y] for x, y in np.ndindex(3, 3))
                ref /= 4*mass*np.sqrt(w[i, a]*w[j, b])
                np.testing.assert_allclose(g2[i, j, a, b], ref, atol=1e-14)

    def test_displaced_h2(self):
        g = self.g
        fd = FiniteDisplacements(g, g.k, step=.002)
        second, first = fd.derivative(0, 0, 0)
        self.assertFalse(hasattr(g, "chi"))
        self.assertEqual(fd.scf_count, 3)
        self.assertGreater(np.max(abs(second)), .1)
        for t, q in enumerate(g.k):
            ref = WaveVector(g, q).solve(0, 0).D
            np.testing.assert_allclose(first[t], ref, atol=3e-6, rtol=0)
            reverse = second[-t, fd.partner[t]].conj().swapaxes(-1, -2)
            np.testing.assert_allclose(second[t], reverse, atol=1e-9)
        # Translate the entire perturbation. Both the local field and every KB
        # centre must acquire the same electronic Fourier phase.
        u = np.zeros_like(fd.sites)
        u[1, 0, 0] = fd.step
        change = fd.potential_change(u)
        expected = fd.step*first + .5*fd.step**2*second
        np.testing.assert_allclose(change, fd.phase[:, 1, None, None, None].conj()*expected,
                                   atol=1e-10, rtol=0)

    def test_repeated_projector_shift(self):
        g = self.g
        fd = FiniteDisplacements(g, g.k)
        # Isolate the additive nonlocal projector contribution. The screened
        # field in a real displaced SCF is not additive.
        local = np.zeros((len(g.k), g.nchannels, g.grid.npoints))
        u = np.zeros_like(fd.sites)
        u[0, 0, 0] = fd.step
        with patch.object(fd, "_potentials", return_value=(local, None)):
            one = fd.potential_change(u)
            u[1] = u[0]
            with patch.object(fd, "_overlap", wraps=fd._overlap) as overlap:
                two = fd.potential_change(u)
            self.assertEqual(overlap.call_count, 1)
            np.testing.assert_allclose(two, (1+fd.phase[:, 1].conj())[:, None, None, None]*one,
                                       atol=1.e-12, rtol=0.)

    def test_invalid_mesh(self):
        for q in (self.g.k[:2], self.g.k[[0, 0, 0]], [[.5, 0, 0]], []):
            with self.assertRaises(ValueError):
                FiniteDisplacements(self.g, q)
        with self.assertRaisesRegex(ValueError, "max_cells"):
            FiniteDisplacements(self.g, self.g.k, max_cells=2)
        with self.assertRaisesRegex(ValueError, "partner"):
            FiniteDisplacements(self.g, [[0., 0., 0.], [.5, 0., 0.]])
        with self.assertRaises(ValueError):
            calculate(self.g, [])


if __name__ == "__main__":
    unittest.main()
