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

    def test_average_beh2(self):
        from relax import run_relax
        require_kxc()
        result = run_relax(ROOT/"relax/examples/beh2", target=0, nroots=2, nvirt=14,
                           degen_mode="average", libxc=LIBXC, steps=1, fmax=1.e-9, maxstep=.003)
        a, b = result.history
        self.assertGreater(a["nroots"], 2)
        self.assertEqual((a["dimension"], b["dimension"]), (2, 2))
        self.assertGreater(min(b["singular_values"]), .99)
        self.assertLess(b["energy_eV"], a["energy_eV"])
        self.assertLess(b["spread_Ry"], 1.e-9)

    def test_periodic_average(self):
        from relax import run_relax
        require_kxc()
        case = ROOT/"relax/examples/h2"
        options = dict(target=0, degen_mode="average", libxc=LIBXC, steps=1, maxstep=.005)
        a = run_relax(case, symmetry=1, **options)
        b = run_relax(case, symmetry=-1, **options)
        self.assertEqual([h["nk"] for h in a.history], [2, 2])
        self.assertEqual([h["nk"] for h in b.history], [3, 3])
        self.assertGreater(a.history[-1]["score"], .99)
        np.testing.assert_allclose(a.atoms.get_forces(), b.atoms.get_forces(), atol=1.e-8)
        self.assertAlmostEqual(a.atoms.get_potential_energy(), b.atoms.get_potential_energy(), places=9)
