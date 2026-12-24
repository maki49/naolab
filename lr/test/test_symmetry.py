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

    def test_hybrid_spectrum_and_selected_blocks(self):
        s = FiniteQTDA(self.g, np.zeros(3))
        ref = s.solve(3, solver="direct")
        roots = s.solve(3, symmetry=True)
        np.testing.assert_allclose(roots.energies_ry, ref.energies_ry, atol=2e-11, rtol=0.)
        np.testing.assert_allclose(roots.x.conj().T @ roots.x, np.eye(3), atol=2e-12)
        np.testing.assert_array_less(roots.full_residuals(), 2e-11)
        np.testing.assert_allclose(roots.to_stateid().data.x, roots.x)
        m = s.symmetry.multiplicities
        self.assertEqual(sorted(m[m > 0]), [1, 2])
        label = np.argmax(m)
        two = s.solve(irreps=[label], solver="direct")
        np.testing.assert_allclose(two.energies_ry, ref.energies_ry[roots.irrep_indices == label], atol=2e-11)
        np.testing.assert_array_equal(two.irrep_indices, [label, label])
        for wrong in ([], [-1], [label, label], [np.argmin(m)], [len(m)]):
            with self.assertRaises(ValueError):
                s.solve(irreps=wrong)
        with self.assertRaises(ValueError):
            s.solve(3, irreps=[label])


@unittest.skipUnless(SYMMETRY, "requires stateid[symmetry]")
class MultiplicitySpace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dft import run_scf
        g = PeriodicOrbitals.from_scf(run_scf(ROOT/"dft/examples/si"))
        cls.sector = FiniteQTDA(g, np.zeros(3), kernel="rpa")

    def test_star_basis_and_adjoint(self):
        s = self.sector
        sym = s.symmetry
        # The shifted MP mesh preserves a subgroup of the crystal group.
        dimensions = np.array([d.shape[-1] for d in sym.irreps])
        self.assertEqual(sym.multiplicities @ dimensions, s.gaps.size)
        rng = np.random.default_rng(180)
        v = rng.normal(size=s.gaps.size)+1j*rng.normal(size=s.gaps.size)
        for label in np.flatnonzero(sym.multiplicities):
            b = s.irrep(label)
            m = len(b.gaps)
            z = rng.normal(size=m)+1j*rng.normal(size=m)
            z /= np.linalg.norm(z)
            x = b.partners(z)
            np.testing.assert_allclose(x.conj().T @ x, np.eye(b.dimension), atol=2e-12)
            for op, d in enumerate(b.irrep):
                np.testing.assert_allclose(sym.transform(op, x), x @ d, atol=2e-12)
            for j, column in enumerate(x.T):
                np.testing.assert_allclose(column, b.expand(z, j), atol=1e-13)
                np.testing.assert_allclose(np.vdot(column, v), np.vdot(z, b.project(v, j)), atol=1e-12)
            np.testing.assert_allclose(b.partners(b.apply(z)), s.apply_block(x), atol=2e-12)
            w = np.column_stack([b.expand(e) for e in np.eye(m)])
            np.testing.assert_allclose(b.gaps, abs(w.T)**2 @ s.gaps.ravel(), atol=2e-12)
        with self.assertRaisesRegex(ValueError, "window"):
            FiniteQTDA(s.g, s.q, nocc=1).solve(1, symmetry=True)

    def test_iterative_keeps_full_doublet(self):
        s = self.sector
        label = next(i for i, d in enumerate(s.symmetry.irreps) if d.shape[-1] == 2)
        two = s.solve(1, irreps=[label])
        ref = s.solve(2, irreps=[label], solver="direct")
        self.assertEqual(two.x.shape, (s.gaps.size, 2))
        np.testing.assert_allclose(two.energies_ry, ref.energies_ry, atol=2e-10, rtol=0.)
        np.testing.assert_array_less(two.full_residuals(), 1.1e-10)
