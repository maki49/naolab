"""Contract the packed spin kernel against two independent GGA variations."""
import unittest

import numpy as np

from lr.test.test_gamma_force import LIBXC, require_kxc
from periodic.bloch import FourierGrid
from xc.fields import _gradient, _divergence
from xc.hybrids import hybrid
from xc.spin_response import SpinKernel


class KernelDerivatives(unittest.TestCase):
    def test_signed_gradient(self):
        from xc.libxc import collinear_xc
        model = hybrid("rsh", {})
        rho = np.array([[.12], [.11]])
        gradients = np.array([[[.1, .0, .0]], [[-.02, .1, .0]]])
        sigma = np.array([[.01, -.002, .0104]])
        f = SpinKernel.build(rho, gradients, model, LIBXC)
        _, _, vs, *fxc = collinear_xc(rho.T, sigma, model, LIBXC, order=2)
        for actual, expected in zip([f.vs, *f.fxc], [vs, *fxc]):
            np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-11)

    def test_third(self):
        require_kxc()
        fft = FourierGrid((8,)*3, np.eye(3)*5, 12., np.zeros(3))
        rng = np.random.default_rng(827)
        rho = rng.uniform(.06, .18, (2, 8, 8, 8))
        x, y = rng.normal(size=(2, *rho.shape))*.025
        gradient = lambda a: _gradient(fft, a).real
        divergence = lambda f: _divergence(fft, f).real
        for name in ("lda", "pbe", "pbe0", "hse", "rsh"):
            model = name if name in ("lda", "pbe") else hybrid(name, {})

            def kernel(r, third=False):
                grad = None if name == "lda" else np.array([gradient(a) for a in r])
                return SpinKernel.build(r, grad, model, LIBXC, third=third)

            def action(d):
                return np.sum(x*kernel(rho+d*y).apply(x, gradient, divergence))

            with self.subTest(name=name):
                k = kernel(rho, True)
                d = 1.e-4
                self.assertAlmostEqual(np.sum(y*k.third(x, gradient, divergence)),
                                       (action(d)-action(-d))/(2*d), delta=1.e-7)


class SpinTDA(unittest.TestCase):
    def test_same_spin_exchange(self):
        from lr.test.test_gamma_models import molecule
        from lr.finite_q import FiniteQTDA
        from dft import run_scf
        for name in ("hf", "pbe0", "hse", "rsh"):
            with self.subTest(name=name):
                state = run_scf(molecule("dft/examples/h3", name), libxc=LIBXC)
                def matrix(mode):
                    a = FiniteQTDA.from_scf(state, [0]*3, libxc=LIBXC, low_rank_exchange=mode)
                    return np.stack([a.apply(v) for v in np.eye(a.gaps.size)])
                h = matrix("off")
                np.testing.assert_allclose(h, h.T.conj(), atol=1.e-11)
                np.testing.assert_allclose(h, matrix("all"), atol=1.e-10)
                self.assertGreater(abs(h[:2, 2:]).max(), 1.e-4)

    def test_finite_q(self):
        from lr.test.test_gamma_models import molecule
        from lr.finite_q import FiniteQTDA
        from dft.src.inputs import read_kpoints
        from dft import run_scf
        from lr.test.test_gamma_force import ROOT
        g = molecule("dft/examples/h3", "pbe0")
        g.k, g.weights = read_kpoints(ROOT/"dft/examples/h3/KPT")
        state = run_scf(g)
        q = [1/3, 0, 0]
        op = FiniteQTDA.from_scf(state, q, nvirt=(1, 2))
        other = FiniteQTDA.from_scf(state, q, nvirt=(1, 2), low_rank_exchange="all")
        v = np.random.default_rng(88).normal(size=(2, op.gaps.size))
        x = v[0]+1j*v[1]
        np.testing.assert_allclose(op.apply(x), other.apply(x), atol=1.e-10)
