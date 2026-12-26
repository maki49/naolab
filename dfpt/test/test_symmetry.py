"""DFPT displacement, force and exchange reductions against unreduced actions."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dfpt.exchange import ExchangeSectors
from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse, Supercell, force_repeat
from dfpt.response import WaveVector
from dfpt.run import calculate_many
from dfpt.symmetry import cell_operations, displacement, image_q, stars
from dft import run_scf


@unittest.skipUnless(find_spec("spglib"), "needs space-group operations")
class DisplacementStars(unittest.TestCase):
    def test_hexagonal_mesh(self):
        # Li2O2 Wyckoff positions with one scalar orbital per atom.
        a, b, z = 1/3, 2/3, .15
        lattice = np.array([[1., 0., 0.], [-.5, np.sqrt(.75), 0.], [0., 0., 2.43]])
        sites = np.array([[0, 0, 0], [b, a, .25], [0, 0, .5], [a, b, .75],
                          [a, b, z], [a, b, .5-z], [b, a, .5+z], [b, a, 1-z]]) @ lattice
        period = np.array([4, 4, 2])
        g = SimpleNamespace(lattice=lattice, sites=sites, species=[0]*4+[1]*4, nspin=1, spinor=False,
                            mesh=(40, 40, 96), k=np.indices(period).reshape(3, -1).T/period,
                            weights=np.full(32, 1/32), p=np.tile(np.eye(8), (32, 1, 1)),
                            basis=SimpleNamespace(orbital_indices=lambda it: [(0, 0, 0, 0)]))
        qs = np.indices((2, 2, 1)).reshape(3, -1).T/2
        # Only the representative is evaluated in a force supercell. The
        # diagonal period of the last (reconstructed) point has volume four.
        repeats = [force_repeat(q, 2) for q in qs]
        plan = stars(g, qs, repeats, True)
        self.assertEqual([s.source for s in plan], [0, 2])
        for s, count in zip(plan, (380, 596)):
            np.testing.assert_array_equal(s.seeds, [0, 2, 3, 5, 12, 14])
            q = qs[s.source]
            for i, ops in s.images.items():
                vectors = np.hstack([displacement(op, q)[:, s.seeds] for op in ops])
                self.assertEqual(np.linalg.matrix_rank(vectors, tol=1e-9), 24)
                for op in ops:
                    delta = image_q(op, q)-qs[i]
                    np.testing.assert_allclose(delta, np.rint(delta), atol=1e-12)
            wave = SimpleNamespace(q=q, little_group=s.little, real_gmres=True)
            cell = Supercell(g, repeats[s.source])
            cell.exx = SimpleNamespace(period=period//cell.repeat)
            sector = ExchangeSectors(wave, cell, 0, 0)
            self.assertEqual(len(sector.orbits), count)
            rng = np.random.default_rng(13)
            nat = len(cell.sites)
            raw = {(i, j, tuple(r)): rng.normal(size=(1, 1))
                   for i, j, *r in np.ndindex(nat, nat, *cell.exx.period)}
            projected = sector.project(raw)
            self.assertEqual(len(projected), 2048*len(cell.cells))
            again = sector.project(projected)
            self.assertLess(max(abs(again[k]-v).max() for k, v in projected.items()), 1e-12)

    def test_diagonal_cell_can_exclude_a_little_group_element(self):
        # W maps q to q+G but moves the third lattice vector outside diag(2,2,1).
        op = SimpleNamespace(w=np.array([[-1, 0, 1], [0, -1, 1], [0, 0, 1]]),
                             q=np.diag([-1., -1., 1.]), perm=[0], shift=np.zeros((1, 3), int))
        wave = SimpleNamespace(q=np.array([.5, .5, 0.]), little_group=[op])
        cell = SimpleNamespace(repeat=np.array([2, 2, 1]))
        diff = image_q(op, wave.q)-wave.q
        np.testing.assert_array_equal(diff, np.rint(diff))
        self.assertEqual(list(cell_operations(wave, cell, 0, 0)), [])


@unittest.skipUnless(find_spec("spglib") and find_spec("pylri") and find_spec("pyabacus.ModuleRI"),
                     "needs symmetry and RI exchange")
class HybridStars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        example = Path(__file__).resolve().parents[1]/"examples/h2-ddh"
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            assets = example.parents[2]/"tests/PP_ORB"
            inp = (example/"INPUT").read_text().replace("../../../tests/PP_ORB", str(assets))
            (folder/"INPUT").write_text(inp)
            (folder/"KPT").write_text("K_POINTS\n0\nGamma\n4 1 1 0 0 0\n")
            # Centre the molecule across the cell boundary. Atom permutations
            # now involve nonzero lattice shifts and complex phases at q=1/4.
            stru = (example/"STRU").read_text().replace("3.239579014303", "7.239579014303")
            (folder/"STRU").write_text(stru.replace("4.760420985697", "0.760420985697"))
            state = run_scf(folder)
        c = state["coefficients"]
        phase = np.random.default_rng(27).normal(size=(len(c), c.shape[-1]))
        cls.g = GroundState.from_scf(dict(state, coefficients=c*np.exp(1j*phase[:, None, :])))
        cls.points = np.array([[0., 0., 0.], [.5, 0., 0.], [.25, 0., 0.], [-.25, 0., 0.]])

    def test_full_output_in_the_input_gauge(self):
        g = self.g
        h = 2e-5
        with patch.object(ForceResponse, "force", autospec=True, side_effect=ForceResponse.force) as force:
            results = list(calculate_many(g, self.points, symmetry=True, tol=1e-10, force_step=h))
        # Gamma x needs both signs. All other representatives reverse by a
        # mirror or a translation. The last q is a pure star reconstruction.
        self.assertEqual(force.call_count, 3+2+4)
        np.testing.assert_array_equal(results[3]["representative_q"], self.points[2])
        self.assertFalse(np.any(results[3]["iterations"]))
        for i, d in enumerate(results):
            wave = WaveVector(g, self.points[i], real_gmres=False)
            np.testing.assert_array_equal(d["q"], wave.q)
            np.testing.assert_array_equal(d["k_plus_q"], wave.partner)
            # Compare a rotated direction and a symmetry-related atom with
            # independent complex screening and two explicit force evaluations.
            for atom, axis in ((1, 0), (0, 2)):
                x = wave.solve(atom, axis, 1e-10)
                col = ForceResponse(wave).column(atom, axis, x, h)
                np.testing.assert_allclose(d["D_Ry_per_bohr"][atom, axis], x.D, atol=1e-10, rtol=0)
                np.testing.assert_allclose(d["phi_raw_Ry_per_bohr2"][:, 3*atom+axis], col, atol=1e-8, rtol=0)

    def test_inexact_exchange_is_corrected_with_full_sectors(self):
        g = self.g
        plan = stars(g, self.points[:1], [np.ones(3, int)], True)
        wave = WaveVector(g, self.points[0], little_group=plan[0].little)
        ex = wave.exchange
        with patch.object(ex, "reduced_action", return_value=np.zeros_like), \
                patch.object(ex, "real_induced", wraps=ex.real_induced) as full:
            x = wave.solve(0, 0, 1e-10)
        self.assertGreater(full.call_count, 1)
        reference = WaveVector(g, self.points[0], real_gmres=False).solve(0, 0, 1e-10)
        np.testing.assert_allclose(x.D, reference.D, atol=1e-10, rtol=0)

    def test_sector_action_before_any_residual_correction(self):
        # Check fractional translation characters independently of GMRES
        # refinement, which could otherwise hide an incorrect phase.
        for q in self.points[1:3]:
            plan = stars(self.g, [q], [force_repeat(q, 64)], True)
            wave = WaveVector(self.g, q, little_group=plan[0].little)
            x = WaveVector(self.g, q, real_gmres=False).solve(1, 0, 1e-10)
            reduced = wave.exchange.reduced_action(wave, 1, 0)
            direct = wave.exchange.induced(x.dp)
            self.assertGreater(np.max(abs(direct)), 1e-6)
            np.testing.assert_allclose(reduced(x.dp), direct, atol=1e-10, rtol=0)
            if not wave.self_inverse:
                np.testing.assert_allclose(reduced(1j*x.dp), 1j*direct, atol=1e-10, rtol=0)
