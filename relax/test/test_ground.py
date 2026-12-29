from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from abacus_io import read_input, read_stru
from dft import System, read_system, run_scf
from relax import DFTSurface

ROOT = Path(__file__).resolve().parents[2]
H2 = ROOT/"relax/examples/h2"


class GroundTest(unittest.TestCase):
    def test_inputs(self):
        g = read_system(H2)
        k = g.k.copy()
        memory = System(inputs=read_input(H2/"INPUT"), structure=read_stru(H2/"STRU"),
                        kpoints=(k, g.weights), base=H2)
        state = run_scf(memory, forces=True)
        np.testing.assert_array_equal(k, memory.k)
        self.assertEqual(len(state["irreducible_indices"]), 2)
        self.assertAlmostEqual(state["energy_Ry"], run_scf(g, symmetry=-1)["energy_Ry"], places=9)
        with self.assertRaises(ValueError):
            memory.with_positions([[np.nan, 0, 0]])

    def test_change(self):
        s = DFTSurface(H2)
        self.addCleanup(s.close)
        a = s.evaluate(s.initial_sites())
        s.commit(a)
        sites = a.sites.copy()
        sites[0, 1] += .01
        b = s.evaluate(sites)
        self.assertIs(s.accepted, a)
        check = self.assertWarnsRegex(RuntimeWarning, "Space group changed") if not s.comm.rank else nullcontext()
        with check:
            s.commit(b)
        self.assertNotEqual(a.info["operations"], b.info["operations"])

    def test_ri(self):
        from ri.integrals import ri_tables
        from dft.src.radial import TwoCenter
        s = DFTSurface(ROOT/"dfpt/examples/h2-ddh")
        self.addCleanup(s.close)
        with patch("dft.src.radial.TwoCenter", wraps=TwoCenter) as ao, \
                patch("dft.src.radial.ri_tables", wraps=ri_tables) as ri:
            a = s.evaluate(s.initial_sites())
            b = s.evaluate(a.sites + np.array([[0., 0., 0.], [.02, 0., 0.]]))
            self.assertNotEqual(a.energy, b.energy)
            self.assertEqual(ri.call_count, 1)
            self.assertEqual(ao.call_count, int(not s.comm.rank))
            ref = run_scf(s.system.with_positions(b.sites), forces=True)
            np.testing.assert_allclose(b.forces, ref["forces_Ry_per_bohr"], atol=1e-10)


@unittest.skipUnless(find_spec("ase"), "requires ASE")
class CalculatorTest(unittest.TestCase):
    def test_relax(self):
        from relax import run_relax
        result = run_relax(H2, fmax=.02, steps=9)
        self.assertTrue(result.converged)
        self.assertGreater(result.steps, 0)
        self.assertLess(result.history[-1]["energy_eV"], result.history[0]["energy_eV"])
        self.assertTrue(all(h["nk"] == 2 and h["operations"] == 32 for h in result.history))
        np.testing.assert_allclose(result.atoms.positions.mean(axis=0), result.atoms.cell.sum(0)/2, atol=1e-12)

    def test_cache_and_frozen(self):
        from ase.units import Bohr, Ry
        from relax import NaolabCalculator
        g = read_system(H2)
        g.movable[0, 0] = False
        s = DFTSurface(g, symmetry=-1)
        self.addCleanup(s.close)
        calc = NaolabCalculator(s)
        atoms = calc.make_atoms()
        with patch.object(s, "evaluate", wraps=s.evaluate) as evaluate:
            e = atoms.get_potential_energy(force_consistent=True)
            f = atoms.get_forces()
            a = calc.commit(atoms)
            self.assertEqual(e, a.energy*Ry)
            self.assertEqual(f[0, 0], 0.)
            self.assertEqual(f[1, 0], a.forces[1, 0]*(Ry/Bohr))
            self.assertEqual(evaluate.call_count, 1)
            atoms.set_positions(atoms.positions+.01)
            self.assertAlmostEqual(atoms.positions[0, 0], g.sites[0, 0]*Bohr)
            atoms.get_forces()
            trial = calc.evaluate(atoms)
            self.assertIsNot(trial, a)
            self.assertIs(s.accepted, a)
            self.assertEqual(evaluate.call_count, 2)
            atoms.set_cell(atoms.cell*1.01)
            with self.assertRaisesRegex(ValueError, "fixed cell"):
                atoms.get_forces()
