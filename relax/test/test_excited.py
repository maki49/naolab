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
        for unrestricted in (False, True):
            with self.subTest(unrestricted=unrestricted):
                result = run_relax(ROOT/"relax/examples/beh2", target=0, nroots=2, nvirt=14,
                                   degen_mode="average", unrestricted=unrestricted, libxc=LIBXC,
                                   steps=1, fmax=1.e-9, maxstep=.003)
                a, b = result.history
                self.assertGreater(a["nroots"], 2)
                self.assertEqual((a["dimension"], b["dimension"]), (2, 2))
                self.assertGreater(min(b["singular_values"]), .99)
                self.assertLess(b["energy_eV"], a["energy_eV"])
                self.assertLess(b["spread_Ry"], 1.e-9)

    def test_periodic_average(self):
        from relax import run_relax
        require_kxc()
        from abacus_io import read_input, read_stru
        from dft import System
        folder = ROOT/"relax/examples/h2"
        # Fourfold rotations in the yz plane reduce the mesh beyond time reversal.
        k = np.indices((1, 3, 3)).reshape(3, -1).T/3.
        case = System(inputs=read_input(folder/"INPUT"), structure=read_stru(folder/"STRU"),
                      kpoints=(k, np.ones(len(k))), base=folder)
        options = dict(target=0, degen_mode="average", libxc=LIBXC, steps=1, maxstep=.004)
        a = run_relax(case, symmetry=1, **options)
        b = run_relax(case, symmetry=-1, **options)
        self.assertEqual([h["nk"] for h in a.history], [3, 3])
        self.assertEqual([h["nk"] for h in b.history], [9, 9])
        self.assertEqual([h["dimension"] for h in a.history], [2, 2])
        self.assertGreater(a.history[-1]["score"], .99)
        np.testing.assert_allclose(a.atoms.get_forces(), b.atoms.get_forces(), atol=1.e-8)
        self.assertAlmostEqual(a.atoms.get_potential_energy(), b.atoms.get_potential_energy(), places=9)

    def test_jt_ch4(self):
        from relax import optimize
        require_kxc()
        surface = LRSurface(ROOT/"relax/examples/ch4", target=0, nroots=6, nvirt=29,
                            degen_mode="average", symmetry=1, libxc=LIBXC, casida_solver="direct")
        self.addCleanup(surface.close)
        average = optimize(surface, steps=0)
        surface.start_jt()
        result = optimize(surface, steps=1, fmax=1.e-9, maxstep=.003)
        a, b = result.history
        self.assertAlmostEqual(a["energy_eV"], average.history[0]["energy_eV"], places=7)
        self.assertEqual((a["dimension"], b["dimension"]), (3, 1))
        self.assertGreater(a["jt_force"], .01)
        self.assertEqual(a["jt_starts"], 7)
        self.assertAlmostEqual(np.linalg.norm(a["jt_mixing"]), 1.)
        self.assertGreater(b["overlap"], .99)
        self.assertGreater(b["score"], .99)
        self.assertLess(b["subspace_score"], .34)
        self.assertTrue(b["optimizer_reset"])
        self.assertLess(b["energy_eV"], a["energy_eV"])
        self.assertIsNone(surface.accepted.symmetry)
        step = result.atoms.positions-average.atoms.positions
        np.testing.assert_allclose(step/np.linalg.norm(step), a["jt_direction"], atol=1.e-10)

    def test_forced_unrestricted(self):
        from lr.test.test_gamma_models import molecule
        from relax import run_relax
        g = molecule("lr/examples/bse_h2", "hf", exx_c_threshold=0, exx_v_threshold=0)
        result = run_relax(g, steps=1, target=0, nroots=2, unrestricted=True,
                           nocc=1, nvirt=(1, 1), maxstep=.002, fmax=1.e-10)
        self.assertGreater(result.history[1]["overlap"], .999)

    def test_magnetic_average(self):
        from lr.test.test_magnetic import antiferromagnet
        from relax import run_relax
        require_kxc()
        g = antiferromagnet()
        result = run_relax(g, target=0, degen_mode="average", libxc=LIBXC, nroots=2,
                           symmetry=1, steps=1, maxstep=.002, fmax=1.e-10)
        for info in result.history:
            self.assertGreater(info["lr_spin_swaps"], 0)
            self.assertEqual(info["lr_blocks"], 2)
        self.assertGreater(result.history[-1]["score"], .99)
        np.testing.assert_allclose(result.atoms.get_forces().sum(axis=0), 0., atol=1.e-10)
