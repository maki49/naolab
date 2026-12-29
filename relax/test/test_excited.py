from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from lr.test.test_gamma_force import LIBXC, require_kxc
from relax import LRSurface


ROOT = Path(__file__).resolve().parents[2]


class ExcitedTest(unittest.TestCase):
    def test_follow(self):
        from lr.gamma_force import casida_roots
        require_kxc()
        surface = LRSurface(ROOT/"relax/examples/water", target=0, nroots=2, nvirt=2, libxc=LIBXC)
        self.addCleanup(surface.close)
        point = surface.evaluate(surface.initial_sites())
        surface.commit(point)
        trial = point.sites.copy()
        trial[0, 0] += 1.e-3
        with patch("lr.gamma_force.casida_roots", wraps=casida_roots) as solve:
            moved = surface.evaluate(trial)
            self.assertEqual(solve.call_args.kwargs["initial_guess"].shape, (8, 2))
        self.assertGreater(moved.info["overlap"], .999)
        self.assertIs(surface.accepted, point)
        np.testing.assert_array_equal(point.sites, surface.system.sites)
        self.assertLess(abs((moved.energy-point.energy)/.001+point.forces[0, 0]), 1.e-3)
