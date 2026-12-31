"""Range-separated exchange uses one signed interaction in the RI metric and in LR."""
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from abacus_io import read_input, read_stru
from abacus_io.scf import SCFBands
from dft import System, run_scf
from lr.finite_q import FiniteQTDA
from ri.options import ri_options
from xc.hybrids import hybrid, RSH


class RangeSeparated(unittest.TestCase):
    def test_coefficients(self):
        for name in RSH:
            h = hybrid(name, {})
            self.assertAlmostEqual(h.full, h.scale*h.ri_kernel["fock_weight"])
            self.assertAlmostEqual(h.erfc, h.scale*h.ri_kernel["erfc_weight"])
        for inp in (dict(exx_erfc_omega=0), dict(exx_fock_alpha=.2, exx_erfc_alpha=-.5),
                    dict(exx_erfc_alpha=.1), dict(exx_fock_alpha=float("nan"))):
            with self.assertRaises(ValueError):
                hybrid("rsh", inp)

    @unittest.skipUnless(find_spec("pylri") and find_spec("pyabacus.ModuleRI"), "needs RI")
    def test_long_range_force(self):
        base = Path(__file__).resolve().parents[2]/"lr/examples/bse_h2"
        inp = dict(read_input(base/"INPUT"), dft_functional="rsh", exx_fock_alpha=.8, exx_erfc_alpha=-.6)
        g = System(inputs=inp, structure=read_stru(base/"STRU"), base=base)
        state = run_scf(g, forces=True)
        bands = SCFBands(state)
        self.assertEqual(ri_options(bands.exchange, g.functional, bands.auxiliary), g.ri)
        self.assertEqual(state["exx_erfc_alpha"], -.6)
        step = np.zeros_like(g.sites)
        step[1, 0] = 1e-4
        e = [run_scf(g.with_positions(g.sites+d))["energy_Ry"] for d in (-step, step)]
        self.assertAlmostEqual(state["forces_Ry_per_bohr"][1, 0], (e[0]-e[1])/2e-4, delta=1e-5)
        roots = FiniteQTDA.from_scf(state, [0, 0, 0]).solve(1)
        self.assertLess(roots.full_residuals()[0], 1.e-10)
