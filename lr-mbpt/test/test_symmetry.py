"""Compare symmetry reductions with the same unreduced finite-Q TDA operator."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lr.finite_q import FiniteQTDA
from lr.periodic_orbitals import PeriodicOrbitals


ROOT = Path(__file__).resolve().parents[2]
SYMMETRY = find_spec("stateid") and find_spec("spgrep")


class AdaptiveSpectrum(unittest.TestCase):
    @staticmethod
    def block(d, low, size=80):
        # A dense unitary makes all rows reachable from one low-gap seed.
        rng = np.random.default_rng(73)
        q, _ = np.linalg.qr(np.eye(size) + .01*(rng.normal(size=(size, size)) +
                                                1j*rng.normal(size=(size, size))))
        energies = np.r_[low, np.linspace(10., 15., size-len(low))]
        a = (q*energies) @ q.conj().T
        return SimpleNamespace(size=size, dimension=d, gaps=energies, apply=a.__matmul__,
                               sector=SimpleNamespace(g=SimpleNamespace(comm=None)),
                               _prepare_grid=lambda: None, _release_grid=lambda: None)

    def test_merge_counts_partners_and_expands_near_ties(self):
        from lr.irrep import _solve_batch
        from lr.solvers import casida_roots
        tol = 1e-8
        blocks = [self.block(3, [1., 2., 3.]), self.block(2, [1.5, 4.]),
                  self.block(1, [2.+tol, 5.]), self.block(1, [6.])]
        # The seventh physical state belongs to the second triplet. A
        # singlet at its edge needs a guard root, a distant one does not.
        with patch("lr.irrep.casida_roots", wraps=casida_roots) as solve:
            found = _solve_batch(blocks, 7, tol, "iterative", True)
        widths = [[c.args[2] for c in solve.call_args_list if c.args[1] is b.gaps] for b in blocks]
        self.assertEqual(widths, [[1, 2, 3], [1, 2], [1, 2], [1]])
        for c in solve.call_args_list[4:]:
            self.assertLess(c.kwargs["previous"].shape[1], c.args[2])
        expected = [1.]*3 + [1.5]*2 + [2.]*3
        for result in (found, _solve_batch(blocks, 7, tol, "iterative", False),
                       _solve_batch(blocks, 7, tol, "direct", True)):
            physical = sorted(e for e, b, _, _ in result for _ in range(b.dimension))
            np.testing.assert_allclose(physical[:8], expected, atol=1e-12, rtol=0.)
            self.assertLess(max(r for _, _, _, r in result), tol)

    def test_single_pass_and_small_block_caps(self):
        from lr.irrep import _solve_batch
        from lr.solvers import casida_roots
        blocks = [self.block(1, [1., 2.]), self.block(2, [3.]), self.block(1, [4.], size=3)]
        for solver, adaptive in (("direct", True), ("iterative", False)):
            with patch("lr.irrep.casida_roots", wraps=casida_roots) as solve:
                _solve_batch(blocks, 5, 1e-8, solver, adaptive)
            self.assertEqual([c.args[2] for c in solve.call_args_list], [5, 3, 3])
        with patch("lr.irrep.casida_roots", wraps=casida_roots) as solve:
            _solve_batch(blocks, 5, 1e-8, "iterative", True)
        self.assertEqual([c.args[2] for c in solve.call_args_list[:3]], [2, 2, 3])


@unittest.skipUnless(SYMMETRY and find_spec("pylri") and find_spec("pyabacus.ModuleRI"),
                     "requires stateid[symmetry] and periodic RI")
class DirectedExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dft import run_scf
        cls.g = PeriodicOrbitals.from_scf(run_scf(ROOT/"dfpt/examples/h2-ddh"))

    def test_signed_phase_and_integral_policies(self):
        for q in ([1/3, 0, 0], [-1/3, 0, 0]):
            ref = FiniteQTDA(self.g, q).solve(2, solver="direct")
            for mode in ("table", "orbitals"):
                s = FiniteQTDA(self.g, q, symmetry_exchange="matrix", symmetry_grid=mode)
                roots = s.solve(2, solver="direct")
                np.testing.assert_allclose(roots.energies_ry, ref.energies_ry, atol=2e-11, rtol=0)
                np.testing.assert_array_less(roots.full_residuals(), 2e-11)
        for kwargs in (dict(symmetry_grid="bad"), dict(symmetry_memory_mib=0),
                       dict(symmetry_exchange="bad")):
            with self.assertRaises(ValueError):
                FiniteQTDA(self.g, q, **kwargs)

    def test_low_rank_primitive_action(self):
        rng = np.random.default_rng(96)
        x = rng.normal(size=3)+1j*rng.normal(size=3)
        for q in ([0., 0., 0.], [1/3, 0., 0.], [-1/3, 0., 0.]):
            ref = FiniteQTDA(self.g, q)
            y = ref.apply(x)
            s = FiniteQTDA(self.g, q, low_rank_exchange="all")
            with patch.object(s.exchange, "_prepare", side_effect=AssertionError("expanded Q cell")):
                np.testing.assert_allclose(s.apply(x), y, atol=1.e-11, rtol=0.)
                roots = s.solve(2, solver="direct", symmetry=True)
                np.testing.assert_array_less(roots.full_residuals(), 2.e-10)
                with self.assertRaisesRegex(MemoryError, "half transforms"):
                    s.exchange.low_rank(x.reshape(s.gaps.shape), s.partner, s.occ, s.virt, 0)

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
            # Slabs for direct kernel projection and matrix-free transport must agree.
            lifted = np.zeros((sym.shape[0], b.dimension, np.prod(sym.shape[1:])), complex)
            for k, columns, w in b.slabs():
                lifted[k] = w @ z[columns]
            np.testing.assert_allclose(lifted.swapaxes(0, 1).reshape(b.dimension, -1).T,
                                       x, atol=2e-13, rtol=0.)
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


@unittest.skipUnless(SYMMETRY and find_spec("pylri") and find_spec("pyabacus.ModuleRI"),
                     "requires stateid[symmetry] and periodic RI")
class PartnerExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dft import run_scf
        from dft.test.verify_scf import si_input
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            state = run_scf(case)
        c = state["coefficients"]
        phases = np.random.default_rng(61).normal(size=(len(c), 1, c.shape[-1]))
        cls.state = dict(state, coefficients=c*np.exp(1j*phases))
        cls.g = PeriodicOrbitals.from_scf(cls.state)

    def test_projected_exchange_against_bse_direct_term(self):
        from lr.bse import GWScreening, _optional_mbpt
        from lr.irrep import _prepared_blocks
        from lr.periodic_exchange import spencer_integrals

        mbpt = _optional_mbpt()
        if not hasattr(getattr(mbpt, "Dataset", None), "prepare_bse") or (
                self.g.comm.size > 1 and not getattr(mbpt, "mpi", False)):
            self.skipTest("requires compatible LibBSE bindings")
        # Use the same interaction for the bare and screened slots. BSE's
        # unscaled direct term is positive in Hartree and includes 1/Nk.
        plan = None
        for q, label in (([0, 0, 0], 8), ([.5, .5, 0], 0)):
            s = FiniteQTDA(self.g, q, symmetry_exchange="matrix")
            if plan is None:
                ex = s.exchange
                comm = self.g.comm
                rows = range(comm.rank, len(self.g.sites), comm.size)
                cs, vs = spencer_integrals(self.g, ex.mesh, rows, ex.options, comm=comm)
                model = GWScreening(self.state, integrals=(cs, vs))
                plan = model.dataset.prepare_bse(model.vs, model.vs, partitioned_w=comm.size > 1)
            direct = plan.kernels(s.q, components=(False, True, False, False))[1]
            b = next(_prepared_blocks([s.irrep(label)]))
            w = np.column_stack([b.expand(e) for e in np.eye(b.size)])
            expected = -2*s.alpha*(w.conj().T @ direct @ w)
            np.testing.assert_allclose(b.exchange_matrix, expected, atol=2.e-11, rtol=0.)

    def test_grid_and_exchange_combinations(self):
        rng = np.random.default_rng(90)
        for q, label in (([0, 0, 0], 8), ([.5, .5, 0], 0)):
            for mode, exchange in (("table", "matrix"), ("orbitals", "matrix"), ("table", "ao")):
                s = FiniteQTDA(self.g, q, symmetry_exchange=exchange, symmetry_grid=mode,
                               exx_symmetry=True)
                b = s.irrep(label)
                z = rng.normal(size=b.size) + 1j*rng.normal(size=b.size)
                x = b.expand(z)
                ref = b.project(s._apply_full(x))
                with patch.object(s, "_scalar_local", side_effect=AssertionError("AO grid")):
                    y = b.apply(z)
                np.testing.assert_allclose(y, ref, atol=2e-11, rtol=0)
                np.testing.assert_allclose(b.grid_map.density(z),
                                           s._density(x.reshape(s.gaps.shape), s.occ, s.virt),
                                           atol=2e-12, rtol=0)
                v = rng.normal(size=s.fft.phase.size)+1j*rng.normal(size=s.fft.phase.size)
                lhs = self.g.domain.sum(np.vdot(b.grid_map.density(z), v))*self.g.dv
                np.testing.assert_allclose(lhs, np.vdot(z, b.grid_map.project(v)), atol=2e-12, rtol=0)

    def test_auxiliary_exchange(self):
        from pyabacus.ModuleRI import RIIntegrator
        if not hasattr(RIIntegrator, "auxiliary_indices"):
            self.skipTest("requires RI auxiliary indices")
        self.check_factorized("ri-aux")

    def test_mixed_auxiliary_orbits(self):
        from itertools import cycle
        from pyabacus.ModuleRI import RIIntegrator
        if not hasattr(RIIntegrator, "auxiliary_indices"):
            self.skipTest("requires RI auxiliary indices")
        s = FiniteQTDA(self.g, [.5, .5, 0.], symmetry_exchange="ri-aux")
        b = s.irrep(0)
        z = np.arange(b.size)+.5j
        ref = b.project(s._apply_full(b.expand(z)))
        with patch("symbasis.auxiliary._prefer_blocks", side_effect=cycle((True, False))) as decision:
            np.testing.assert_allclose(b.apply(z), ref, rtol=0., atol=2.e-11)
            self.assertGreater(len(b.ri_exchange.plans), 0)
            self.assertLess(len(b.ri_exchange.plans), decision.call_count)
        with patch("symbasis.auxiliary._Bands.allowed", side_effect=AssertionError("replanned")):
            np.testing.assert_allclose(b.apply(1j*z), 1j*ref, rtol=0., atol=2.e-11)

    def test_factorized_exchange(self):
        self.check_factorized("ri")

    def check_factorized(self, mode):
        rng = np.random.default_rng(802)
        for q, label in (([0., 0., 0.], 8), ([.5, .5, 0.], 0)):
            s = FiniteQTDA(self.g, q, symmetry_exchange=mode, symmetry_grid="orbitals")
            b = s.irrep(label)
            for _ in range(2):
                z = rng.normal(size=b.size)+1j*rng.normal(size=b.size)
                ref = b.project(s._apply_full(b.expand(z)))
                with (patch("ri.products.PairProducts.direct", side_effect=AssertionError),
                      patch.object(s.exchange, "apply", side_effect=AssertionError),
                      patch.object(b, "slabs", side_effect=AssertionError)):
                    np.testing.assert_allclose(b.apply(z), ref, atol=2.e-11, rtol=0.)
                self.assertIsNone(b.exchange_matrix)
                self.assertIs(b.ri_exchange.products, s.exchange.products)

    def test_auxiliary_budget(self):
        from pyabacus.ModuleRI import RIIntegrator
        if not hasattr(RIIntegrator, "auxiliary_indices"):
            self.skipTest("requires RI auxiliary indices")
        from symbasis.factorized import factorized_exchange
        s = FiniteQTDA(self.g, [.5, .5, 0.], symmetry_exchange="ri-aux")
        p = s.exchange.pair_products(s.occ, s.virt, s.integrals.limit)
        original = p.vq
        with (patch("symbasis.auxiliary._prefer_blocks", return_value=True),
              self.assertRaisesRegex(MemoryError, "symmetry blocks")):
            factorized_exchange(s.integrals, p, s.symmetry.operations, s.partner, s.occ, s.virt,
                                -2*s.alpha/len(s.g.k), s.g.comm, s.integrals.limit-p.nbytes)
        self.assertIs(p.vq, original)

    def test_shared_metrics_across_q(self):
        from pyabacus.ModuleRI import RIIntegrator
        if not hasattr(RIIntegrator, "auxiliary_indices"):
            self.skipTest("requires RI auxiliary indices")
        g = PeriodicOrbitals.from_scf(self.state)
        first = FiniteQTDA(g, [0., 0., 0.], symmetry_exchange="ri-aux")
        p = first.exchange.pair_products(first.occ, first.virt, first.integrals.limit)
        original = {q: p.vq[q].copy() for q in np.ndindex(*p.mesh)}
        b = first.irrep(8)
        x = np.arange(b.size)+.3j
        initial = b.apply(x)
        with patch("ri.products.PairProducts.fit", side_effect=AssertionError("refit")):
            for mode in ("ri-aux", "ri", "matrix"):
                s = FiniteQTDA(g, [.5, .5, 0.], symmetry_exchange=mode)
                other = s.irrep(0)
                z = np.arange(other.size)+.5j
                ref = other.project(s._apply_full(other.expand(z)))
                np.testing.assert_allclose(other.apply(z), ref, rtol=0., atol=2.e-11)
                for q, v in original.items():
                    np.testing.assert_allclose(p.vq[q], v, atol=5.e-13, rtol=5.e-13)
            np.testing.assert_allclose(b.apply(x), initial, rtol=0., atol=2.e-11)

    def test_projected_batch_and_grid_fallback(self):
        from symbasis.options import Integrals
        policy = Integrals(grid="auto", memory_mib=1)
        self.assertEqual(policy.grid_mode(128, 512, 0), "table")
        self.assertEqual(policy.grid_mode(128, 1 << 20, 0), "orbitals")
        self.assertEqual(policy.grid_mode(128, 512, 1 << 20), "ao")
        s = FiniteQTDA(self.g, [.5, .5, 0], symmetry_exchange="auto", symmetry_grid="auto")
        roots = s.solve(2, solver="direct", irreps=[0, 1])
        np.testing.assert_array_less(roots.full_residuals(), 2e-11)

    def test_forced_grid_has_priority_over_auto_exchange(self):
        # Fill the shared cache first. On one rank the requested table plus
        # its orbital samples fit in 1 MiB only without the RI half transforms.
        s = FiniteQTDA(self.g, [0, 0, 0], symmetry_exchange="matrix")
        products = s.exchange.pair_products(s.occ, s.virt, 16 << 20)
        t = FiniteQTDA(self.g, [0, 0, 0], symmetry_exchange="auto",
                       symmetry_grid="table", symmetry_memory_mib=1)
        b = t.irrep(5)
        z = np.arange(1., b.size+1)
        ref = b.project(s._apply_full(b.expand(z)))
        np.testing.assert_allclose(b.apply(z), ref, atol=2.e-11, rtol=0.)
        self.assertEqual(b.grid_map.mode, "table")
        if self.g.comm.size == 1:
            self.assertIsNotNone(products)
            self.assertIsNone(b.exchange_matrix)
            self.assertIsNone(s.exchange.products)

    def test_projected_exchange_and_shared_fit(self):
        rng = np.random.default_rng(67)
        for q, label in (([0, 0, 0], 8), ([.5, .5, 0], 0)):
            s = FiniteQTDA(self.g, q, symmetry_exchange="matrix")
            b = s.irrep(label)
            z = rng.normal(size=b.size)+1j*rng.normal(size=b.size)
            ref = b.project(s._apply_full(b.expand(z)))
            with patch.object(s.exchange, "apply", side_effect=AssertionError("AO exchange")):
                np.testing.assert_allclose(b.apply(z), ref, atol=2e-11, rtol=0)
                np.testing.assert_allclose(b.apply(1j*z), 1j*ref, atol=2e-11, rtol=0)
            if label:
                products = s.exchange.products
            else:
                self.assertIs(s.exchange.products, products)
            np.testing.assert_allclose(b.exchange_matrix, b.exchange_matrix.conj().T, atol=1e-14)
        with patch.object(s.exchange, "pair_products", return_value=None):
            fallback = FiniteQTDA(self.g, q, symmetry_exchange="auto").irrep(label)
            np.testing.assert_allclose(fallback.apply(z), ref, atol=2e-11, rtol=0)
            self.assertIsNone(fallback.exchange_matrix)
            with self.assertRaises(MemoryError):
                s.irrep(label).apply(z)

    def test_full_group_and_line_stabilizer(self):
        rng = np.random.default_rng(278)
        for q, d, total, representatives in (([0, 0, 0], 3, 32, 5), ([.5, .5, 0], 2, 128, 6)):
            ref = FiniteQTDA(self.g, q)
            for mode in ("partners", True):
                s = FiniteQTDA(self.g, q, exx_symmetry=mode)
                sym = s.symmetry
                label = next(i for i, D in enumerate(sym.irreps) if D.shape[-1] == d)
                b = s.irrep(label)
                z = rng.normal(size=len(b.gaps))+1j*rng.normal(size=len(b.gaps))
                x = b.partners(z)
                expected = ref.apply_block(x)
                with patch.object(s, "_scalar_local", wraps=s._scalar_local) as local, \
                     patch.object(s.exchange, "reduced", wraps=s.exchange.reduced) as exchange, \
                     patch.object(sym, "exchange_actions", side_effect=AssertionError("refit D")):
                    y = b.apply(z)
                self.assertEqual(local.call_count, 1)
                self.assertEqual(exchange.call_count, 1)
                self.assertEqual(len(exchange.call_args.args[0]), d if mode == "partners" else 1)
                np.testing.assert_allclose(b.partners(y), expected, rtol=0., atol=2e-11)
                stars = s.exchange_stars
                self.assertEqual(stars.count, total)
                if mode == "partners":
                    self.assertEqual(len(stars.indices), len(sym.operations))
                    self.assertEqual(len(stars.sectors), representatives)
                else:
                    self.assertEqual(d*len(stars.indices), len(sym.operations))
                    self.assertLessEqual(len(stars.sectors), d*representatives)

    def test_zone_boundary_doublet_with_full_exchange_check(self):
        s = FiniteQTDA(self.g, [.5, .5, 0], exx_symmetry="partners")
        # At X all four small irreps are projective doublets.
        np.testing.assert_array_equal([d.shape[-1] for d in s.symmetry.irreps], [2]*4)
        label = np.argmin(s.symmetry.multiplicities)
        roots = s.solve(1, irreps=[label], solver="direct")
        self.assertEqual(roots.x.shape[1], 2)
        np.testing.assert_allclose(roots.x.conj().T @ roots.x, np.eye(2), atol=2e-12)
        np.testing.assert_array_less(roots.full_residuals(), 2e-11)

    def test_auto_uses_mixed_partners_after_basis_change(self):
        s = FiniteQTDA(self.g, [.5, .5, 0], exx_symmetry=True)
        sym = s.symmetry
        # A generic unitary change of small-irrep basis turns permutations
        # into genuine complex linear combinations of the two partners.
        rng = np.random.default_rng(72)
        rotation, _ = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))
        rotated = tuple(rotation.conj().T @ d @ rotation for d in sym.irreps)
        with patch.object(sym, "irreps", rotated):
            b = s.irrep(0)
            z = rng.normal(size=len(b.gaps))+1j*rng.normal(size=len(b.gaps))
            y = b.apply(z)
            self.assertEqual(len(s.exchange_stars.indices), len(sym.operations))
            np.testing.assert_allclose(b.expand(y), s._apply_full(b.expand(z)), rtol=0., atol=2e-11)


class Strips(unittest.TestCase):
    def test_pair_cost_uses_band_areas_and_repeated_strips(self):
        from types import SimpleNamespace
        from symbasis.auxiliary import _prefer_blocks

        products = SimpleNamespace(naux=100, half=[np.empty((1, 100, 2, 12))])
        frames = [SimpleNamespace(z=np.eye(12)) for _ in range(4)]
        small, full = (slice(0, n) for n in (4, 12))
        spectrum = [(np.ones(1), 100, 1)]

        def select(sl):
            blocks = [(sl, sl)]
            return _prefer_blocks(products, frames, [(0, blocks, blocks)], spectrum, True, False)

        self.assertTrue(select(small))
        self.assertFalse(select(full))
        with patch("symbasis.auxiliary._strip_sizes", return_value=(2, 1)):
            self.assertFalse(select(small))

    def test_real_coulomb_fft(self):
        from ri.products import CoulombGrid

        rng = np.random.default_rng(114)
        for mesh in ((1, 1, 1), (2, 3, 4), (5, 4, 3)):
            real = rng.normal(size=(*mesh, 4, 4))
            grid = CoulombGrid.from_real(real)
            self.assertEqual(grid.nbytes, real.nbytes)
            ref = np.fft.ifftn(real, axes=(0, 1, 2), norm="forward")
            for q in np.ndindex(*mesh):
                np.testing.assert_allclose(grid[q], ref[q], rtol=0., atol=3.e-14)

    def test_reversible_and_mixed_metrics(self):
        from scipy import sparse
        from ri.products import CoulombGrid
        from symbasis.auxiliary import _Channel, _compact_metrics, _SchurMetric

        keys = list(np.ndindex(4, 1, 1))
        raw = {keys[i]: np.eye(32)*(i+1.) for i in range(3)}
        raw[keys[2]][1, 1] += 1.e-9  # Above roundoff, below the covariance tolerance.
        grid = CoulombGrid(np.array([4, 1, 1]), raw)
        channels = {q: [_Channel(sparse.eye(32, format="csr"), np.ones(1), 32,
                                 grid[q][:1, :1].copy())] for q in keys}
        packed = _compact_metrics(grid, channels, {keys[3]})
        self.assertLess(packed.nbytes, grid.nbytes)
        self.assertIsInstance(packed.blocks[keys[0]], _SchurMetric)
        for q in keys:
            np.testing.assert_array_equal(packed[q], grid[q])
            if q != keys[0]:
                self.assertIsNone(channels[q][0].metric)

        # A representative can have negative transfer only. Restore its
        # conjugate from the reduced metric when a later Q requests it.
        g = np.array([[2., .5j], [-.5j, 1.]])
        raw[keys[1]] = np.kron(np.eye(16), g.conj())
        z = sparse.eye(32, dtype=complex, format="csr")
        ch = _Channel(z, np.ones(1), 16, g)
        packed = _compact_metrics(grid, {keys[3]: [ch]}, set())
        self.assertNotIn(keys[1], packed.blocks)
        np.testing.assert_array_equal(packed[keys[1]], grid[keys[1]])
        np.testing.assert_array_equal(packed[keys[3]], grid[keys[3]])

    def test_shared_block_panels(self):
        from symbasis.auxiliary import _adjoint, _apply_blocks

        rng = np.random.default_rng(731)

        def rand(*shape):
            return rng.normal(size=shape)+1j*rng.normal(size=shape)

        def split(n, m):
            # Both a repeated input column and a repeated output row.
            v = rand(3, n, m)
            v[:, 1:, 1:] = 0.
            head, tail = slice(0, 1), slice(1, None)
            return v, [(i, j, v[:, i, j]) for i, j in
                       ((head, head), (tail, head), (head, tail))]

        for ni, nj in ((3, 6), (6, 3)):
            l, left = split(ni, nj)
            r, right = split(4, 5)
            x, u = rand(2, nj, 5), rand(2, ni, 4)
            y, v = u.copy(), x.copy()
            _apply_blocks(left, right, x, y, .5)
            _apply_blocks(_adjoint(left), _adjoint(right), u, v, .5)
            ref = np.einsum("pij,pab->iajb", l, r)
            np.testing.assert_allclose(y, u+.5*np.einsum("iajb,djb->dia", ref, x), atol=1.e-12)
            np.testing.assert_allclose(v, x+.5*np.einsum("iajb,dia->djb", ref.conj(), u), atol=1.e-12)

    def test_two_auxiliary_tiles_with_rectangular_windows(self):
        from ri.products import PairProducts
        from symbasis.factorized import add_factors

        rng = np.random.default_rng(33)

        def rand(*shape):
            return rng.normal(size=shape)+1j*rng.normal(size=shape)

        products = PairProducts.__new__(PairProducts)
        products.identity = False
        products.mesh = np.array([2, 1, 1])
        products.indices = np.array([[0, 0, 0], [1, 0, 0]])
        products.ao = (slice(0, 2), slice(2, 5))
        products.aux = (slice(0, 3), slice(3, 7))
        products.coeff = rand(2, 5, 5)
        products.half = [rand(2, 3, 2, 5), rand(2, 4, 3, 5)]
        products.naux = 7
        products.vq = rand(2, 1, 1, 7, 7)
        for n, m in ((1, 3), (4, 3), (2, 3)):
            h, j, e, b = slice(0, n), slice(0, m), slice(n, 5), slice(m, 5)
            ref = np.vstack([t for _, t in products.direct(
                0, 1, np.array([1, 0]), h, e, source=(j, b))])
            x, u = rand(2, m, 5-m), rand(2, n, 5-n)
            y, v = np.zeros_like(u), np.zeros_like(x)
            for left, right in products.factors(0, 1, 1, 0, h, j, e, b, strip_bytes=64):
                add_factors(left, right, x, y, .5, (u, v))
            np.testing.assert_allclose(y.reshape(2, -1), .5*x.reshape(2, -1) @ ref.T, atol=1.e-10)
            np.testing.assert_allclose(v.reshape(2, -1), .5*u.reshape(2, -1) @ ref.conj(), atol=1.e-10)
