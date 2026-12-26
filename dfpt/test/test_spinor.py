"""Time-reversal invariant phonon response in a spinor AO basis."""
from pathlib import Path
import unittest

import numpy as np

from ao.spinor import spin_diagonal
from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse
from dfpt.response import WaveVector
from dfpt.run import calculate
from dft import run_scf


ROOT = Path(__file__).resolve().parents[2]


class SpinorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scalar = run_scf(ROOT/"lr-mbpt/examples/bse_h2")
        c = cls.scalar["coefficients"]
        nk, nao, nb = c.shape
        # Give every spin-degenerate band its own complex spin frame.
        rng = np.random.default_rng(91)
        shape = (nk, nb, 2, 2)
        cls.u, _ = np.linalg.qr(rng.normal(size=shape) + 1j*rng.normal(size=shape))
        spinors = np.einsum("kab,kbst->ksabt", c, cls.u).reshape(nk, 2, nao, 2*nb)
        cls.spinor = dict(cls.scalar, nspin=4, coefficients=spinors,
                          occupations=cls.scalar["occupations"].repeat(2, axis=1)/2,
                          eigenvalues_Ry=cls.scalar["eigenvalues_Ry"].repeat(2, axis=1))

    def test_scalar_limit(self):
        q = [1/3, 0, 0]
        a, b = [WaveVector(GroundState.from_scf(s), q) for s in (self.scalar, self.spinor)]
        x, y = a.solve(0, 0), b.solve(0, 0)
        self.assertEqual(b.g.no, 2*a.g.no)
        self.assertEqual(b.g.xc.nspin, 1)
        for name in ("dp", "dw"):
            np.testing.assert_allclose(getattr(y, name), spin_diagonal(getattr(x, name))/2, atol=1e-9)
        for name in ("density", "field"):
            np.testing.assert_allclose(getattr(y, name), getattr(x, name), atol=1e-9)
        expected = np.einsum("kmsu,kmn,knsv->kmunv", self.u[b.partner].conj(), x.D, self.u)
        np.testing.assert_allclose(y.D, expected.reshape(y.D.shape), atol=1e-9)
        np.testing.assert_allclose(ForceResponse(a).column(0, 0, x, 1e-3),
                                   ForceResponse(b).column(0, 0, y, 1e-3), atol=1e-9)

    def test_spinor_restrictions(self):
        state = self.spinor
        mag = np.zeros((3, *state["mesh"]))
        mag[1, 0, 0, :2] = [.01, -.01]  # Zero total moment, finite local magnetization.
        with self.assertRaisesRegex(ValueError, "nonmagnetic"):
            GroundState.from_scf(dict(state, magnetization_density=mag))
        with self.assertRaisesRegex(ValueError, "all LCAO bands"):
            GroundState.from_scf(dict(state, coefficients=state["coefficients"][..., :-1],
                                      eigenvalues_Ry=state["eigenvalues_Ry"][:, :-1],
                                      occupations=state["occupations"][:, :-1]))
        with self.assertRaisesRegex(ValueError, "-k partner"):
            GroundState.from_scf(dict(state, weights=[.3, .3, .4]))
        c = state["coefficients"].copy()
        c[1] = c[1][..., [0, 2, 1, 3]]
        with self.assertRaisesRegex(ValueError, "time-reversal"):
            GroundState.from_scf(dict(state, coefficients=c))

    def test_soc_silicon(self):
        state = run_scf(ROOT/"dfpt/examples/si-soc")
        g = GroundState.from_scf(state)
        self.assertLess(g.ks_error, 1e-8)
        np.testing.assert_allclose(g.rho, state["density"].ravel(), atol=1e-11)
        q = g.k[1]
        result = calculate(g, q)
        self.assertEqual((result["nspin"], result["nocc"]), (4, 8))
        self.assertEqual(result["D_Ry_per_bohr"].shape, (2, 3, 3, 52, 52))
        self.assertEqual(result["g_Ry"].shape, (6, 3, 52, 52))
        self.assertTrue(np.isfinite(result["g_Ry"]).all())
        self.assertLess(result["hermiticity_error"], 1e-6)
        self.assertLess(max(result["sternheimer_residual"]), 1e-8)
        reverse = WaveVector(g, -q)
        r = reverse.solve(1, 0)
        self.assertGreater(np.max(abs(r.dp[:, :26, 26:])), 1e-5)
        np.testing.assert_allclose(result["D_Ry_per_bohr"][1, 0, reverse.partner],
                                   r.D.conj().swapaxes(-1, -2), atol=1e-9)
        np.testing.assert_allclose(result["phi_raw_Ry_per_bohr2"][:, 3],
                                   ForceResponse(reverse).column(1, 0, r, 1e-3).conj(), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
