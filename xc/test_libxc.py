"""Compare grid partitioning with a single Libxc call on the same points."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from xc.libxc import collinear_xc, ground_state_xc, hse_coefficients


class LibxcBlocks(unittest.TestCase):
    def setUp(self):
        self.lib = os.getenv("LIBXC")
        rng = np.random.default_rng(419)
        # Non-contiguous, uneven grid. Some blocks are almost entirely vacuum.
        self.rho = rng.uniform(.02, .5, (39, 33, 41)).transpose(1, 0, 2)
        self.rho[:13] *= 1.e-16
        self.sigma = .003*self.rho**2

    def compare(self, run):
        with patch("xc.libxc.cpu_workers", return_value=1):
            reference = run()
        with patch("xc.libxc.cpu_workers", return_value=3):
            parallel = run()
        self.assertEqual(len(reference), len(parallel))
        for x, y in zip(reference, parallel):
            if x is None:  # LDA has no sigma derivative.
                self.assertIsNone(y)
                continue
            self.assertTrue(np.isfinite(x).all())
            np.testing.assert_allclose(x, y, atol=1e-13, rtol=1e-13)

    def test_scalar_and_spin(self):
        self.compare(lambda: ground_state_xc(self.rho, None, "lda", self.lib))
        self.compare(lambda: ground_state_xc(self.rho, self.sigma, "pbe", self.lib))
        rho = np.moveaxis(np.array([self.rho, self.rho*.3]), 0, -1)
        sigma = np.moveaxis(np.array([self.sigma, .1*self.sigma, .25*self.sigma]), 0, -1)
        self.compare(lambda: collinear_xc(rho, None, "lda", self.lib, order=2))
        self.compare(lambda: collinear_xc(rho, sigma, "pbe0", self.lib, order=2, alpha=.32))

    def test_hse_derivatives(self):
        def run(order):
            return hse_coefficients(self.rho, np.maximum(self.sigma, 1e-6), .25, .11, self.lib, order, 1e-14)
        self.compare(lambda: run(2))
        try:
            self.compare(lambda: run(3))
        except ValueError as exc:
            if "KXC enabled" not in str(exc):
                raise
            self.skipTest(str(exc))


if __name__ == "__main__":
    unittest.main()
