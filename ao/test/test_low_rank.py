"""RI matrix/force identities with complex Bloch phases and signed densities."""
import unittest

import numpy as np

from ao.low_rank import RIBlocks, exchange_force, exchange_matrix, factor_density
from ao.products import PairProducts


class DensityFactors(unittest.TestCase):
    def setUp(self):
        rng = self.rng = np.random.default_rng(513)
        self.k = np.array([[0., 0., 0.], [1/3, 0., 0.], [-1/3, 0., 0.]])
        self.counts = [2, 1]
        self.mesh = np.array([3, 1, 1])
        c, v, dc, dv = {}, {}, {}, {}
        # V_ij(R) = V_ji(-R)^T. Its relative-displacement derivative is odd.
        for i, j, r in np.ndindex(2, 2, 3):
            key = (i, j, (r, 0, 0))
            other = (j, i, (-r % 3, 0, 0))
            c[key] = rng.normal(size=(2, self.counts[i], self.counts[j]))
            dc[key] = rng.normal(size=c[key].shape)
            w, dw = rng.normal(size=(2, 2, 2))
            if key == other:
                w, dw = w+w.T, dw-dw.T
            v[key], v[other] = w, w.T
            dv[key], dv[other] = dw, -dw.T
        self.blocks = RIBlocks(self.mesh, self.k, self.counts, c, v, ((dc, {}, {}), (dv, {}, {})))
        self.pp = self.blocks.products()
        self.u = np.array([.23, -.61])

    def random(self):
        x, y = self.rng.normal(size=(2, 3, 3, 3))
        return x+1j*y

    def shifted(self, h):
        def move(blocks, gradient):
            return {key: a+h*(self.u[key[1]]-self.u[key[0]])*gradient[key] for key, a in blocks.items()}
        dc, dv = self.blocks.gradients
        return RIBlocks(self.mesh, self.k, self.counts, move(self.blocks.cs, dc[0]),
                        move(self.blocks.vs, dv[0])).products()

    @staticmethod
    def reference(pp, dm):
        # Small dense four-index reference in the (hole,electron) order.
        out = np.zeros_like(dm, dtype=complex)
        for k, l in np.ndindex(3, 3):
            for rows, matrix in pp.direct(k, l, np.arange(3), slice(None), slice(None)):
                out[k, rows] += (matrix @ dm[l].T.ravel()).reshape(-1, 3)
        return -2./3*out.swapaxes(1, 2)

    def test_directed_action_and_mixed_force(self):
        a, b = self.random(), self.random()
        b[:, :, -1] = b[:, :, 0]
        left, right = [factor_density(x, hermitian=False) for x in (a, b)]
        self.assertTrue(all(len(f.sign) == 2 for f in right))
        expected = self.reference(self.pp, b)
        for width in (1, 32 << 20):
            actual = exchange_matrix(self.pp, right, strip_bytes=width)
            np.testing.assert_allclose(actual, expected, atol=2.e-12, rtol=0.)
        h = 2.e-5
        diff = (self.reference(self.shifted(-h), b)-self.reference(self.shifted(h), b))/(2*h)
        for x, f in ((a, left), (b, right)):
            force = exchange_force(self.pp, f, right, strip_bytes=1)
            np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-12)
            np.testing.assert_allclose(force[:, 1:], 0.)
            np.testing.assert_allclose(self.u @ force[:, 0], np.vdot(x, diff).real/3, rtol=1.e-8)

    def test_finite_q_rectangular_windows(self):
        # Electron and hole factors live in different windows and at different k.
        pp = self.blocks.products(self.random())
        partner = np.array([1, 2, 0])
        for n in (1, 2):
            h, e = slice(0, n), slice(n, 3)
            x = self.random()[:, h, e]
            f = factor_density(x.swapaxes(1, 2), hermitian=False)
            ref = np.zeros_like(x)
            for k, l in np.ndindex(3, 3):
                for rows, matrix in pp.direct(k, l, partner, h, e):
                    ref[k].ravel()[rows] += matrix @ x[l].ravel()
            y = exchange_matrix(pp, f, partner=partner, holes=h, electrons=e, strip_bytes=1)
            np.testing.assert_allclose(y.swapaxes(1, 2), -2./3*ref, atol=2.e-12)

    def test_signed_density_and_operator_tangent(self):
        x = self.random()
        x[0] = 0.
        x[1, :, 1:] = 0.
        p = (x*np.array([-1., 2., 1.])) @ x.conj().swapaxes(1, 2)
        factors = factor_density(p)
        self.assertEqual([len(f.sign) for f in factors], [0, 1, 3])
        np.testing.assert_allclose(exchange_matrix(self.pp, factors), self.reference(self.pp, p), atol=2.e-12)
        f = exchange_force(self.pp, factors)
        np.testing.assert_allclose(f, self.blocks.force(p), atol=2.e-12)
        np.testing.assert_allclose(self.blocks.force(np.zeros_like(p)), 0.)
        def delta(gradient):
            return {key: (self.u[key[1]]-self.u[key[0]])*x for key, x in gradient[0].items()}
        dc, dv = map(delta, self.blocks.gradients)
        deriv = PairProducts(self.mesh, self.k, self.counts, [2, 2], None, dc, dv, None, None)
        dh = exchange_matrix(self.pp, factors, tangent=deriv, strip_bytes=1)
        h = 2.e-5
        finite = (self.reference(self.shifted(h), p)-self.reference(self.shifted(-h), p))/(2*h)
        np.testing.assert_allclose(dh, finite, atol=2.e-7, rtol=2.e-8)
        np.testing.assert_allclose(self.u @ f[:, 0], -np.vdot(p, dh).real/3, atol=1.e-10)


if __name__ == "__main__":
    unittest.main()
