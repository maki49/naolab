"""Screening in displacement irreps, including independent full AO checks."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from dfpt.adapted import ResponseBlock
from dfpt.ground import GroundState
from dfpt.response import WaveVector
from dfpt.run import calculate_many
from dft import run_scf
from dft.test.verify_scf import ROOT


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
            self.assertEqual(len(block.parts), 2)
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


@unittest.skipUnless(SYMMETRY and HYBRID, "needs stateid[symmetry] and periodic RI")
class HybridScreening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = ground(ROOT/"dfpt/examples/h2-ddh")

    def test_q_star_force_and_vertex(self):
        points = [[1/3, 0., 0.], [-1/3, 0., 0.]]
        ref = list(calculate_many(self.g, points, symmetry=True, tol=1.e-10))
        result = list(calculate_many(self.g, points, symmetry_basis=True, tol=1.e-10))
        for a, b in zip(result, ref):
            self.assertFalse(a["response_refinements"].any())
            np.testing.assert_allclose(a["D_Ry_per_bohr"], b["D_Ry_per_bohr"], atol=2.e-10)
            np.testing.assert_allclose(a["phi_raw_Ry_per_bohr2"], b["phi_raw_Ry_per_bohr2"], atol=1.e-8)
        self.assertFalse(result[1]["iterations"].any())
