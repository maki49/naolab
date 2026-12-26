"""Screening in displacement irreps, including independent full AO checks."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dfpt.adapted import ResponseBlock, prepared_blocks
from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse
from dfpt.response import WaveVector
from dfpt.run import calculate_many
from dft import run_scf
from dft.test.verify_scf import ROOT, si_input


SYMMETRY = find_spec("stateid") and find_spec("spgrep")
HYBRID = find_spec("pylri") and find_spec("pyabacus.ModuleRI")


def ground(case):
    state = run_scf(case, forces=False)
    c = state["coefficients"]
    phases = np.random.default_rng(114).normal(size=(len(c), 1, c.shape[-1]))
    return GroundState.from_scf(dict(state, coefficients=c*np.exp(1j*phases)))


def compare(response, reference):
    for key in ("dp", "dw", "density", "field", "D"):
        np.testing.assert_allclose(getattr(response, key), getattr(reference, key),
                                   atol=3.e-9, rtol=0., err_msg=key)


@unittest.skipUnless(SYMMETRY, "needs stateid[symmetry]")
class AdaptedScreening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = ground(ROOT/"dft/examples/si")

    def test_partners_on_shifted_mesh(self):
        wave = WaveVector(self.g, [0., 0., 0.], symmetry_basis=True)
        space = wave.response_space
        rng = np.random.default_rng(432)
        blocks = list(space.blocks([0, 1, 2]))
        self.assertTrue(any(b.dimension > 1 for b in blocks))
        for block in blocks:
            self.assertEqual(len(block.windows), 2)
            z = rng.normal(size=block.size)+1j*rng.normal(size=block.size)
            first = block.apply(wave, z)
            for a in range(block.dimension):
                x = block.expand(z, a)
                dp = space.unpack(x)
                np.testing.assert_allclose(space.pack(dp), x, atol=1.e-11, rtol=0.)
                for b in range(block.dimension):
                    np.testing.assert_allclose(block.project(x, b), z*(a == b), atol=1.e-11)
                # All partners must give the same reduced operator without
                # relying on the final unprojected correction.
                y = x-space.pack(wave.induced_response(dp))
                np.testing.assert_allclose(y, block.expand(first, a), atol=2.e-10, rtol=0.)

    def test_multiple_sources_and_refinement(self):
        wave = WaveVector(self.g, [0., 0., 0.], symmetry_basis=True)
        directions = [(0, 0), (0, 1), (1, 2)]
        responses = list(wave.solve_many(directions, 1.e-9))
        info = wave.symmetry_info
        self.assertFalse(info["response_refinements"].any())
        self.assertLess(max(info["response_block_sizes"]), self.g.c.size)
        self.assertTrue(np.all(info["response_block_rhs"] == 1))
        ref = WaveVector(self.g, wave.q)
        for x, (a, i) in zip(responses, directions):
            compare(x, ref.solve(a, i))
        with patch.object(ResponseBlock, "apply", lambda self, wave, z: z.copy()):
            corrected = wave.solve(0, 0)
        self.assertGreater(wave.symmetry_info["response_refinements"][0], 0)
        compare(corrected, responses[0])

    def test_shifted_grid_and_budget(self):
        with self.assertRaisesRegex(ValueError, "hybrid functional"):
            WaveVector(self.g, np.zeros(3), symmetry_exchange="matrix")
        q = [.5, 0., 0.]
        ref = WaveVector(self.g, q).solve(0, 0)
        for mode, budget, expected in (("auto", 1, "ao"), ("orbitals", 64, "orbitals")):
            wave = WaveVector(self.g, q, symmetry_grid=mode, symmetry_memory_mib=budget)
            compare(wave.solve(0, 0), ref)
            self.assertEqual(set(wave.symmetry_info["symmetry_grid"]), {expected})
            self.assertFalse(wave.symmetry_info["response_refinements"].any())
        wave = WaveVector(self.g, q, symmetry_grid="table", symmetry_memory_mib=1)
        with self.assertRaisesRegex(MemoryError, "grid"):
            next(prepared_blocks(wave, wave.response_space.blocks([0])))


@unittest.skipUnless(find_spec("spglib") and HYBRID, "needs spglib and periodic RI")
class ExplicitDerivatives(unittest.TestCase):
    def test_directed_k_pair_orbits_and_grid(self):
        from symbasis.force_orbits import derivative_pairs, displacement_line
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            g = ground(case)
        for q in ([0., 0., 0.], [.5, 0., 0.]):
            ref = WaveVector(g, q)
            wave = WaveVector(g, q, symmetry_derivatives=True)
            expected = ref._basis_motion
            with patch.object(g.grid, "basis_density", side_effect=AssertionError("full grid")):
                for a, b in zip(wave._basis_motion, expected):
                    np.testing.assert_allclose(a, b, atol=1.e-10, rtol=0.)
            self.assertLess(wave.symmetry_info["derivative_grid_points"], np.prod(g.mesh))
            for atom, axis in ((0, 0), (1, 2)):
                original = ref.exchange.explicit(atom, axis)
                with patch("dfpt.exchange.Fock.derivative", side_effect=AssertionError("supercell")):
                    reduced = wave.exchange.explicit(atom, axis)
                for a, b in zip(original, reduced):
                    np.testing.assert_allclose(a, b, atol=2.e-11, rtol=0.)
                line = tuple(displacement_line(wave.exchange.operations, wave.q, atom, axis))
                pairs = list(derivative_pairs(line))
                self.assertEqual(len(pairs), wave.exchange.pair_counts[atom, axis])
                self.assertEqual(sum(n for _, _, n in pairs), len(g.k)**2)
                self.assertLess(len(pairs), len(g.k)**2)

    def test_complex_q_and_displaced_forces(self):
        g = ground(ROOT/"dfpt/examples/h2-ddh")
        for q in ([1/3, 0., 0.], [-1/3, 0., 0.]):
            ref = WaveVector(g, q)
            wave = WaveVector(g, q, symmetry_derivatives=True, low_rank_exchange="all")
            x = ref.solve(0, 0)
            expected = ForceResponse(ref).column(0, 0, x, .001)
            with (patch("dfpt.exchange.Fock.derivative", side_effect=AssertionError("supercell")),
                  patch("dfpt.phonons.fvl", side_effect=AssertionError("full grid")),
                  patch("dfpt.exchange.Fock._operator", side_effect=AssertionError("native exchange"))):
                y = wave.solve(0, 0)
                compare(y, x)
                actual = ForceResponse(wave).column(0, 0, y, .001)
            np.testing.assert_allclose(actual, expected, atol=2.e-9, rtol=0.)
            for a, b in zip(wave._basis_motion, ref._basis_motion):
                np.testing.assert_allclose(a, b, atol=1.e-10, rtol=0.)


@unittest.skipUnless(SYMMETRY and HYBRID, "needs stateid[symmetry] and periodic RI")
class HybridScreening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = ground(ROOT/"dfpt/examples/h2-ddh")

    def test_q_star_force_and_vertex(self):
        points = [[1/3, 0., 0.], [-1/3, 0., 0.]]
        ref = list(calculate_many(self.g, points, symmetry=True, tol=1.e-10))
        result = list(calculate_many(self.g, points, symmetry_grid="auto",
                                     symmetry_exchange="auto", symmetry_derivatives=True, tol=1.e-10))
        for a, b in zip(result, ref):
            self.assertTrue(a["symmetry_derivatives"])
            self.assertLess(a["derivative_grid_points"], np.prod(self.g.mesh))
            self.assertTrue(np.all(a["derivative_k_pairs"] <= len(self.g.k)**2))
            self.assertEqual(set(a["symmetry_exchange"]), {"matrix"})
            self.assertEqual(set(a["symmetry_grid"]), {"table"})
            self.assertFalse(a["response_refinements"].any())
            np.testing.assert_allclose(a["D_Ry_per_bohr"], b["D_Ry_per_bohr"], atol=2.e-10)
            np.testing.assert_allclose(a["phi_raw_Ry_per_bohr2"], b["phi_raw_Ry_per_bohr2"], atol=1.e-8)
        self.assertFalse(result[1]["iterations"].any())

    def test_induced_operators_before_refinement(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            g = ground(case)
        rng = np.random.default_rng(1024)
        for q, mode in (([0., 0., 0.], "table"), ([.5, 0., 0.], "orbitals")):
            wave = WaveVector(g, q, symmetry_grid=mode, symmetry_exchange="matrix")
            space = wave.response_space
            dimensions = []
            for b in prepared_blocks(wave, space.blocks([0, 1, 2])):
                dimensions.append(b.dimension)
                z = rng.normal(size=b.size)+1j*rng.normal(size=b.size)
                dp = space.unpack(b.expand(z))
                exact = z-b.project(space.pack(wave.induced_response(dp)))
                ex = b.project(space.potential(wave.exchange.induced(dp)))
                np.testing.assert_allclose(b.grid_map.density(z), wave.density(dp), atol=1.e-11)
                np.testing.assert_allclose(b.exchange_matrix @ z, ex, atol=1.e-11, rtol=0.)
                ov, vo = (w[2] for w in b.windows)
                self.assertGreater(np.linalg.norm(b.exchange_matrix[ov, vo]), 1.e-6)
                with (patch.object(wave, "density", side_effect=AssertionError),
                      patch.object(wave.exchange, "induced", side_effect=AssertionError),
                      patch.object(b, "expand", side_effect=AssertionError)):
                    np.testing.assert_allclose(b.apply(wave, z), exact, atol=1.e-10, rtol=0.)
                for attr in ("grid_map", "exchange_matrix"):
                    with patch.object(b, attr, None):
                        np.testing.assert_allclose(b.apply(wave, z), exact, atol=1.e-10, rtol=0.)
            self.assertGreater(max(dimensions), 1)

    def test_low_rank_source_and_projected_screening(self):
        q = [1/3, 0., 0.]
        ref = WaveVector(self.g, q).solve(0, 0)
        with patch("dfpt.exchange.Fock._operator", side_effect=AssertionError("native exchange")):
            wave = WaveVector(self.g, q, symmetry_exchange="ri", low_rank_exchange="all")
            compare(wave.solve(0, 0), ref)
        self.assertEqual(set(wave.symmetry_info["symmetry_exchange"]), {"ri"})

    def test_complex_q_reuses_supercell_fit(self):
        wave = WaveVector(self.g, [1/3, 0., 0.], symmetry_grid="table", symmetry_exchange="matrix")
        space = wave.response_space
        exchange = wave.exchange
        with (patch("ri.products.fit_periodic", side_effect=AssertionError),
              patch("dfpt.exchange.fit_periodic", side_effect=AssertionError)):
            for b in prepared_blocks(wave, space.blocks([0, 1, 2])):
                z = np.arange(b.size)+1j*np.arange(b.size)[::-1]
                dp = space.unpack(b.expand(z))
                ex = b.project(space.potential(exchange.induced(dp)))
                np.testing.assert_allclose(b.exchange_matrix @ z, ex, atol=1.e-11, rtol=0.)
                exact = z-b.project(space.pack(wave.induced_response(dp)))
                np.testing.assert_allclose(b.apply(wave, z), exact, atol=1.e-10, rtol=0.)

    def test_auxiliary_exchange(self):
        from pyabacus.ModuleRI import RIIntegrator
        if not hasattr(RIIntegrator, "auxiliary_indices"):
            self.skipTest("requires RI auxiliary indices")
        # Keep explicit coverage of both orientations even on tiny band windows.
        with patch("symbasis.auxiliary._prefer_blocks", return_value=True):
            self.check_factorized("ri-aux")

    def test_factorized_exchange(self):
        self.check_factorized("ri")

    def check_factorized(self, mode):
        q = [1/3, 0., 0.]
        wave = WaveVector(self.g, q, symmetry_grid="table", symmetry_exchange=mode)
        space = wave.response_space
        with patch("ri.products.PairProducts.direct", side_effect=AssertionError):
            for b in prepared_blocks(wave, space.blocks([0, 1, 2])):
                z = np.arange(b.size)+1j*np.arange(b.size)[::-1]
                dp = space.unpack(b.expand(z))
                exact = z-b.project(space.pack(wave.induced_response(dp)))
                with patch.object(wave.exchange, "induced", side_effect=AssertionError):
                    np.testing.assert_allclose(b.apply(wave, z), exact, atol=1.e-10, rtol=0.)
                self.assertIsNone(b.exchange_matrix)
            result = wave.solve(0, 0)
        compare(result, WaveVector(self.g, q).solve(0, 0))
        self.assertEqual(set(wave.symmetry_info["symmetry_exchange"]), {mode})

    def test_exchange_budget(self):
        # Simulate RI factors which are too large even for the smallest block.
        q = [1/3, 0., 0.]
        with patch("ri.products.PairProducts.from_blocks", return_value=None):
            wave = WaveVector(self.g, q, symmetry_exchange="auto", symmetry_grid="table")
            for b in prepared_blocks(wave, wave.response_space.blocks([0, 1, 2])):
                self.assertIsNone(b.exchange_matrix)
                self.assertEqual(b.grid_map.mode, "table")
            wave = WaveVector(self.g, q, symmetry_exchange="matrix")
            with self.assertRaisesRegex(MemoryError, "RI half transforms"):
                next(prepared_blocks(wave, wave.response_space.blocks([0, 1, 2])))
