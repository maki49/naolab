"""Signed Gamma transitions, arbitrary grid fields and directed derivative bonds."""
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

from abacus_io import load_orbitals
from ao import fvl
from ao.domain import GammaGridDomain
from symbasis.force_orbits import BondOrbits, closed_line, density_character
from lr.force_symmetry import GammaDerivatives
from lr.gamma_exchange import GammaExchange


@unittest.skipUnless(find_spec("spglib"), "requires spglib")
class GammaForces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = [str(Path(__file__).resolve().parents[2]/"tests/PP_ORB/H_gga_6au_60Ry_1s.orb")]
        geometry = 8*np.eye(3), np.array([[3.2, 4., 4.], [4.8, 4., 4.]]), [0, 0], files
        comm = MPI.COMM_WORLD
        cls.domain = GammaGridDomain((20, 20, 20), comm if comm.size > 1 else None)
        cls.grid = cls.domain.integrator(*geometry[:3], load_orbitals(files), block_size=1)
        cls.offsets = np.arange(3)
        cls.ground = cls.local(np.array([[1., .4], [.4, 1.]]))
        cls.plan = GammaDerivatives(cls.domain, cls.grid, cls.offsets, cls.ground, geometry=geometry)

    @classmethod
    def local(cls, dm):
        if cls.domain.comm is None:
            return dm
        return dm[np.ix_(cls.grid.rows, cls.grid.cols)]

    def test_signed_transition_with_asymmetric_potential(self):
        rng = np.random.default_rng(14)
        # Return rotations must use the actual potential on each grid point.
        fields = [rng.normal(size=self.domain.mesh)[self.domain.real_slice].copy() for _ in range(4)]
        directed = np.outer([1., 1.], [1., -1.])
        sym = self.local((directed+directed.T)/2)
        broken = self.local(np.diag([1., 2.]))
        with patch("lr.force_symmetry.fvl", wraps=fvl) as native:
            groups, forces = self.plan.forces([(fields[1], self.ground), (fields[2], broken),
                                                (fields[3], self.ground)],
                                               transition=(fields[0], sym, self.local(directed)))
        self.assertEqual(native.call_count, 1)
        self.assertEqual(groups[2], ())
        self.assertLess(self.plan.orbits.count, np.prod(self.domain.mesh))
        line = [density_character(op, self.plan.k, directed[None], signed=True) for op in groups[0]]
        self.assertEqual(set(line), {-1, 1})
        self.assertTrue(closed_line(groups[0], line))
        for force, v, dm in zip(forces, fields, (sym, self.ground, broken, self.ground)):
            ref = fvl(self.grid, v, dm, offsets=self.offsets)
            np.testing.assert_allclose(force, ref, atol=1.e-10, rtol=0.)

    def test_directed_partner_and_bonds(self):
        p = np.array([[0., 1.], [0., 0.]])
        ops, _ = self.plan._line(self.local(p))
        # Swapping atoms preserves the symmetric part but not this transition.
        self.assertTrue(ops)
        self.assertTrue(all(op.perm[0] == 0 for op in ops))
        self.assertIsNone(BondOrbits(ops, False).weights)
        ops = self.plan.operations
        self.assertEqual(BondOrbits(ops, True).weights, {(0, 1): 2})
        self.assertFalse(closed_line(ops, [-1]*len(ops)))

    def test_representative_exchange_forces(self):
        system = SimpleNamespace(grid=None, domain=GammaGridDomain((4, 4, 4)), nao_per_atom=[1, 1],
                                 c_threshold=0., v_threshold=0.,
                                 input=dict(exx_c_grad_threshold=0., exx_v_grad_threshold=0.))
        c, v, dc, dv = {}, {}, {}, {}
        for i, j in np.ndindex(2, 2):
            key = i, j, (0, 0, 0)
            c[key] = np.array([[[1. if i == j else .3]]])
            v[key] = np.array([[1. if i == j else .5]])
            if i != j:
                dc[key] = (j-i)*c[key]
                dv[key] = (j-i)*v[key]
        exchange = GammaExchange(system, c, v, (dc, {}, {}), (dv, {}, {}))
        transition = np.outer([1., 1.], [1., -1.])
        gs = np.array([[1., .2], [.2, 1.]])
        for left, right in ((transition, transition), (np.array([[.3, -.4], [-.4, .3]]), gs)):
            ref = exchange.exchange_force(left, right)
            self.assertGreater(np.max(abs(ref)), 1.e-4)
            reduced = exchange.exchange_force(left, right, operations=self.plan.operations)
            np.testing.assert_allclose(reduced, ref, atol=1.e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
