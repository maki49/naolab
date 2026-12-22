"""Quadratic exciton-phonon coupling, both stationary equations and mode gauges."""
import unittest

import numpy as np

from ste import STEModel, displacements_bohr


def mesh(n):
    return np.arange(n)[:, None]*np.array([[1., 0., 0.]])/n


class QuadraticTest(unittest.TestCase):
    def test_local_quadratic(self):
        # Translating a localized exciton changes the phases on both phonon legs.
        for n in (1, 2, 5):
            q = mesh(n)
            E, w, g, h = 1.5, .02, .06, .004
            model = STEModel(q, np.full((n, 1), E), np.full((n, 1), w),
                             np.full((n, 1, n, 1, 1), g),
                             quadratic_ry=np.full((n, n, 1, 1, n, 1, 1), h))
            phase = np.exp(-2j*np.pi*q[:, :1])
            s = model.solve(phase)
            b = g/(w+4*h)
            np.testing.assert_allclose(s.b, phase*b, atol=1e-13)
            self.assertAlmostEqual(s.formation_ry, -g*b)
            self.assertAlmostEqual(s.distortion_ry, w*b*b)
            self.assertAlmostEqual(s.emission_ry, E-2*g*b+4*h*b*b)
            self.assertAlmostEqual(s.stokes_shift_ry(E), g*b+w*b*b)
            scales = np.array([0., .25, 1., 1.5])
            ground, excited = model.energy_surface(s.b, scales)
            np.testing.assert_allclose(ground, w*b*b*scales**2)
            np.testing.assert_allclose(excited[:, 0], E-g*b + g*b*(scales-1)**2)

    def test_coupled_modes_and_complex_gauges(self):
        # Use independent +q/-q rotations and a non-real Gamma basis. Compare
        # in a paired gauge to dense operators in all six exciton states.
        rng = np.random.default_rng(49)
        def random(shape):
            return rng.normal(size=shape) + 1j*rng.normal(size=shape)

        E = np.array([[1., 1.1], [1.05, 1.3], [1.15, 1.2]])
        w = np.array([[.03, .03], [.02, .02], [.02, .02]])
        G = .009*random((3, 2, 3, 2, 2))
        G[0] += G[0].conj().swapaxes(-1, -2)
        G[2] = np.roll(G[1].conj().swapaxes(-1, -2), 1, axis=1)
        raw = .0005*random((3, 3, 2, 2, 3, 2, 2))
        raw = raw + raw.transpose(1, 0, 3, 2, 4, 5, 6)
        G2 = np.empty_like(raw)
        for i, j in np.ndindex(3, 3):
            G2[i, j] = raw[i, j] + np.roll(raw[-i, -j].conj().swapaxes(-1, -2), -i-j, axis=2)
        model = STEModel(mesh(3), E, w, G, quadratic_ry=G2)
        s = model.solve(mixing=.7, tol=1e-12)

        # Verify the two equations without using the solver's Hermitian Hessian.
        V = np.zeros((3, 2, 3, 2, 3, 2), complex)
        V2 = np.zeros((3, 2, 3, 2, 3, 2, 3, 2), complex)
        for i, Q in np.ndindex(3, 3):
            V[i, :, (Q+i) % 3, :, Q] = G[i, :, Q]
            for j in range(3):
                V2[i, :, j, :, (Q+i+j) % 3, :, Q] = G2[i, j, :, :, Q]
        V = V.reshape(6, 6, 6)
        V2 = V2.reshape(6, 6, 6, 6)
        a, b = s.a.ravel(), s.b.ravel()
        source = a.conj() @ V @ a
        curvature = a.conj() @ V2 @ a
        np.testing.assert_allclose(w.ravel()*b + 4/3*(curvature @ b).conj(), source.conj(), atol=1e-12)
        h1 = -2/3*np.einsum("i,imn->mn", b, V)
        h2 = 4/9*np.einsum("i,j,ijmn->mn", b, b, V2)
        bare = np.diag(E.ravel())
        np.testing.assert_allclose((bare+h1+h2) @ a, s.emission_ry*a, atol=1e-11)
        scales = [-1., 0., .3, 1.]
        ground, excited = model.energy_surface(s.b, scales, nroots=6)
        for i, x in enumerate(scales):
            ref = np.linalg.eigvalsh(bare + x*h1 + x*x*h2)
            np.testing.assert_allclose(excited[i], ground[i]+ref, atol=1e-12)
        self.assertAlmostEqual(excited[-1, 0], s.energy_ry)

        U = np.linalg.qr(random((3, 2, 2)))[0]
        modes = np.eye(3, 2) @ U
        rotated = np.einsum("qva,qvimn->qaimn", U, G)
        rotated2 = np.einsum("qva,pub,qpvuimn->qpabimn", U, U, G2)
        order = [2, 0, 1]
        other = STEModel(mesh(3)[order], E[order], w[order], rotated[order][:, :, order],
                         quadratic_ry=rotated2[order][:, order][:, :, :, :, order],
                         eigenvectors=modes[order], masses_u=[1.])
        t = other.solve(mixing=.7, tol=1e-12)
        self.assertAlmostEqual(s.energy_ry, t.energy_ry)
        np.testing.assert_allclose(np.einsum("qvu,qu->qv", U[order], t.b), s.b[order], atol=1e-10)
        self.assertTrue(np.isfinite(displacements_bohr(other, t.b, [[1, 0, 0]])).all())

    def test_excluded_and_unstable_modes(self):
        E, w = [[1.]], [[.04, 0.]]
        G = np.zeros((1, 2, 1, 1, 1))
        h = np.zeros((1, 1, 2, 2, 1, 1, 1), complex)
        def model(h):
            return STEModel(mesh(1), E, w, G, quadratic_ry=h)

        for x in (-.01, -.02):
            h[0, 0, 0, 0] = x
            with self.assertRaisesRegex(ValueError, "positive definite"):
                model(h).solve()
        h[0, 0, 0, 0] = -.005
        G[0, 0] = .02
        np.testing.assert_allclose(model(h).solve().b, [[1., 0.]])
        h[0, 0, 0, 0] = 0.
        np.testing.assert_allclose(model(h).solve().b, model(None).solve().b)
        h[0, 0, 0, 1] = .1
        with self.assertRaisesRegex(ValueError, "zero-frequency"):
            model(h)
        w[0][1] = .03
        with self.assertRaisesRegex(ValueError, "exchange"):
            model(h)
        h[0, 0, 0, 1] = 0.
        h[0, 0, 0, 0] = .1j
        with self.assertRaisesRegex(ValueError, "reciprocity"):
            model(h)
        with self.assertRaisesRegex(ValueError, "finite"):
            model(h*np.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            model(h[0])
