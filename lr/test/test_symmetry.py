"""Compare symmetry reductions with the same unreduced finite-Q TDA operator."""
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from lr.finite_q import FiniteQTDA, PeriodicOrbitals


ROOT = Path(__file__).resolve().parents[2]
SYMMETRY = find_spec("stateid") and find_spec("spgrep")


@unittest.skipUnless(SYMMETRY and find_spec("pylri") and find_spec("pyabacus.ModuleRI"),
                     "requires stateid[symmetry] and periodic RI")
class DirectedExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dft import run_scf
        cls.g = PeriodicOrbitals.from_scf(run_scf(ROOT/"dfpt/examples/h2-ddh"))

    def test_translation_phase_and_shared_geometry(self):
        rng = np.random.default_rng(310)
        for q in ([1/3, 0, 0], [-1/3, 0, 0]):
            s = FiniteQTDA(self.g, q, exx_symmetry=True)
            x = rng.normal(size=3)+1j*rng.normal(size=3)
            ref = FiniteQTDA(self.g, q)
            y = ref.apply(x)
            np.testing.assert_allclose(s.apply(x), y, atol=2e-11, rtol=0.)
            self.assertEqual((len(s.exchange_stars.sectors), s.exchange_stars.count), (12, 36))
            # The shared backend must drop the filter for the next full action.
            np.testing.assert_allclose(ref.apply(x), y, atol=2e-11, rtol=0.)

    def test_probe_line_closed_batch_and_generic_fallback(self):
        s = FiniteQTDA(self.g, np.zeros(3), exx_symmetry=True)
        sym = s.symmetry
        inv = next(i for i, op in enumerate(sym.operations) if np.array_equal(op.w, -np.eye(3)))
        x = np.array([[1j], [1.+2j], [-.5j]])
        y = sym.transform(inv, x)
        full = FiniteQTDA(self.g, s.q).apply_block(np.eye(3))
        for batch, count in ((x, 12), (x+y, 6), (x-y, 6), (np.column_stack([x, 2j*y]), 6),
                             (np.column_stack([x, x]), 12), (x, 12)):
            np.testing.assert_allclose(s.apply_block(batch), full@batch, atol=2e-11, rtol=0.)
            self.assertEqual(len(s.exchange_stars.sectors), count)
        with self.assertRaises(ValueError):
            s.apply_block(x.T)
