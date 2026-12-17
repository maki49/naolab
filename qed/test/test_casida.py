"""Analytic oscillator limit and domain of the real Casida reduction."""
from types import SimpleNamespace
import unittest

import numpy as np

from qed import casida_action, dense_casida


class CasidaTest(unittest.TestCase):
    def setUp(self):
        self.g = SimpleNamespace(k=np.zeros((1, 3)), c=np.eye(2))
        self.sector = SimpleNamespace(g=self.g, q=np.zeros(3), kernel="rpa",
                                      gaps=np.array([1.6]), apply=lambda x: 1.6*x)
        self.d = np.array([[1., 0., 0.]])
        self.lam = np.array([[.08, 0., 0.]])

    def test_resonance(self):
        w = .8
        om, _, _, C = dense_casida(self.sector, self.d, [w], self.lam)
        g = np.sqrt(w/2)*self.lam[0, 0]
        np.testing.assert_allclose(om, np.sqrt(w*w+g*g)+np.array([-g, g]), atol=1e-14)
        vec = np.array([1j, -.5])
        apply = casida_action(self.sector, self.d, [w], self.lam)
        np.testing.assert_allclose(apply(vec), C @ vec, atol=1e-14)

    def test_reduction_limits(self):
        for lam in (1j*self.lam, self.lam.T, self.lam*np.nan):
            with self.assertRaises(ValueError):
                casida_action(self.sector, self.d, [.8], lam)
        self.sector.kernel = "hse"
        with self.assertRaisesRegex(ValueError, "density kernel"):
            casida_action(self.sector, self.d, [.8], self.lam)
        self.sector.kernel = "lda"
        self.sector.q[0] = 1/3
        with self.assertRaisesRegex(ValueError, "Gamma"):
            casida_action(self.sector, self.d, [.8], self.lam)
        self.sector.q[0] = 0
        self.sector.apply = lambda x: -x
        with self.assertRaisesRegex(ValueError, "unstable"):
            dense_casida(self.sector, self.d, [.8], self.lam)
