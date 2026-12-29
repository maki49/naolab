"""Force polarization and steepest-branch search in a multiplet."""
from types import SimpleNamespace
import unittest

import numpy as np

from lr.jt import find_direction, force_matrix


class BranchTest(unittest.TestCase):
    def test_polarization(self):
        rng = np.random.default_rng(91)
        ground = rng.normal(size=(2, 3))
        for d, complex_gauge in [(2, False), (3, False), (3, True)]:
            m = rng.normal(size=(2, 3, d, d))
            if complex_gauge:
                m = m + 1j*rng.normal(size=m.shape)
            m = m + m.conj().swapaxes(-2, -1)

            def evaluate(vectors):
                f = [(v.conj() @ m @ v).real for v in vectors]
                return SimpleNamespace(forces=np.stack(f), z_residuals=np.zeros(len(f)))

            x = np.eye(d, dtype=m.dtype)
            mat, residuals = force_matrix(SimpleNamespace(excitation_forces=evaluate), x, ground)
            self.assertEqual(len(residuals), d*d if complex_gauge else d*(d+1)//2)
            np.testing.assert_allclose(mat, m+ground[..., None, None]*np.eye(d), atol=1e-13)
            with self.assertRaisesRegex(ValueError, "orthonormal"):
                force_matrix(None, .9*x, ground)

    def test_branch_and_mask(self):
        mat = np.zeros((1, 3, 2, 2))
        mat[0, 0] = [[1., 0.], [0., -1.]]
        mat[0, 1] = [[0., 2.], [2., 0.]]
        mat[0, 2] = 3.*np.eye(2)
        full = np.ones((1, 3), bool)
        result = find_direction(mat, full)
        np.testing.assert_allclose(abs(result.mixing), np.ones(2)/np.sqrt(2.))
        np.testing.assert_allclose(result.symmetric, [[0., 0., 3.]])
        np.testing.assert_allclose(abs(result.force), [[0., 2., 3.]], atol=1e-12)
        self.assertAlmostEqual(result.slope, np.sqrt(13.))
        self.assertAlmostEqual(np.linalg.norm(result.displacement), 1.)
        self.assertEqual(result.starts, 4)
        constrained = find_direction(mat, np.array([[True, False, False]]))
        np.testing.assert_allclose(constrained.displacement, [[1., 0., 0.]])
        u = np.array([[1., 1.], [1j, -1j]])/np.sqrt(2.)
        rotated = find_direction(u.conj().T @ mat @ u, full)
        self.assertAlmostEqual(result.slope, rotated.slope)
        zero = find_direction(mat*0., full)
        np.testing.assert_array_equal(zero.displacement, 0.)
        np.testing.assert_array_equal(zero.mixing, [1., 0.])
        with self.assertRaises(ValueError):
            find_direction(np.zeros((1, 3, 4, 4)), full)
