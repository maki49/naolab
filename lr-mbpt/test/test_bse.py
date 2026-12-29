"""Scalar BSE kernel selection with optional native bindings."""
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dft import run_scf
from lr.bse import GWScreening


@unittest.skipUnless(find_spec("pyabacus.ModuleRI"), "needs RI fitting")
class BSEFallbackTest(unittest.TestCase):
    def test_scalar_gamma_without_libbse(self):
        gw = GWScreening(run_scf(Path(__file__).resolve().parents[1]/"examples/bse_h2"))
        gw.wq = gw.dense_wq
        xa, da, _, _ = gw.dense_kernels(np.zeros(3))
        gaps = gw.e[:, 1] - gw.e[:, 0]
        expected = np.linalg.eigvalsh(np.diag(gaps) + 2*xa - da)
        for bindings in (None, SimpleNamespace(finite_q=True)):
            with self.subTest(bindings=bindings), patch("lr.bse._optional_mbpt", return_value=bindings):
                result = gw.solve(gw.e, tda=True)
                self.assertEqual(result.backend, "dense RI")
                np.testing.assert_allclose(result.energies, expected, atol=1.e-11, rtol=0.)
                # A supplied screening mesh requires native interpolation.
                with self.assertRaisesRegex(RuntimeError, "PYLRI_BSE"):
                    gw.solve(gw.e, screened=(gw.mesh, gw.real_space(gw.wq)), tda=True)
