"""Representative ownership, nonsymmorphic phases and potential back-projection."""
from types import SimpleNamespace
import unittest

import numpy as np

from linalg.parallel import get_comm
from periodic.domain import GridDomain
from symbasis.grid import GridOrbits


class GridRepresentatives(unittest.TestCase):
    def test_glide(self):
        comm = get_comm()
        mesh = (36, 36, 18)
        domain = GridDomain(mesh, comm)
        operations = [
            SimpleNamespace(anti=False, w=np.eye(3, dtype=int), t=np.zeros(3)),
            SimpleNamespace(anti=False, w=np.diag([-1, 1, 1]), t=np.array([0., .5, 0.])),
        ]
        q = np.array([0., .25, 0.])
        orbits = GridOrbits(domain, operations, q)
        self.assertEqual(orbits.count, np.prod(mesh)//2)
        if comm.size == 2:
            # Taking the first x index would put 35 out of 36 parts on rank zero.
            self.assertLess(orbits.max_local, .55*orbits.count)
        x, y, z = np.indices(mesh)[:, domain.real_slice[0]]
        field = ((1+np.cos(2*np.pi*x/mesh[0])) * np.exp(2j*np.pi*q[1]*y/mesh[1])).ravel()
        weights = orbits.weights(np.array([1., np.exp(-1j*np.pi*q[1])])[:, None, None])
        samples = field[orbits.points][None]
        actual = orbits.expand(samples, weights)
        np.testing.assert_allclose(actual, field, atol=1.e-13)
        potential = (z+1j*x).ravel()
        back = orbits.adjoint(potential, weights)
        np.testing.assert_allclose(domain.sum(np.vdot(samples.T, back)),
                                   domain.sum(np.vdot(field, potential)), rtol=1.e-12)
        # Each glide pair supplies exactly one field value in each return column.
        lifted = orbits.by_move(np.ones((len(field), 1)))
        np.testing.assert_array_equal(lifted, np.ones_like(lifted))
