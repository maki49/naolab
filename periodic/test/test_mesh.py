"""Fractional reciprocal coordinates, commensurate cells and real-space images."""
import unittest

import numpy as np

from periodic.images import image_displacements, image_phases
from periodic.mesh import bvk_mesh, fft_indices, folded_kpoints, k_partners, product_mesh, same_q


class MeshTest(unittest.TestCase):
    def test_closed_k_mesh(self):
        k = np.array([[0., 0., 0.], [.5, 0., 0.]])
        np.testing.assert_array_equal(k_partners(k, [0.5, 0.5], np.array([.5, 0., 0.])), [1, 0])
        with self.assertRaises(ValueError):
            k_partners(k, np.array([.4, .6]), np.array([.5, 0., 0.]))
        with self.assertRaises(ValueError):
            k_partners(k, np.array([.5, .5]), np.array([.25, 0., 0.]))

    def test_exchange_requires_full_bvk_mesh(self):
        points = np.array([[.5, 0, .5], [0, 0, .5], [.5, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(bvk_mesh(points, np.full(4, .25)), [2, 1, 2])
        with self.assertRaisesRegex(ValueError, "Gamma-centered"):
            bvk_mesh(points+.25, np.full(4, .25))

    def test_shift_and_folding(self):
        k = np.array([[-.25, 0., 0.], [1.25, 0., 0.]])
        mesh, shift = product_mesh(k, [.5, .5])
        np.testing.assert_array_equal(fft_indices(k, mesh*(1+shift)), [[3, 1], [0, 0], [0, 0]])
        folded, indices = folded_kpoints(k, mesh)
        np.testing.assert_array_equal(indices, [0, 0])
        np.testing.assert_array_equal(same_q(folded[indices], k*mesh), [True, True])
        np.testing.assert_array_equal(same_q(k, k[0]), [True, False])

    def test_skew_cell_images(self):
        lattice = np.array([[2., .4, 0.], [.5, 1.8, .3], [0., 0., 3.]])
        delta = np.array([1.3, .8, -.1])
        reach = 2.4
        shifts, r = image_displacements(lattice, delta, reach)
        candidates = np.indices((7,)*3).reshape(3, -1).T - 3
        expected = candidates[np.linalg.norm(delta + candidates @ lattice, axis=1) <= reach]
        np.testing.assert_array_equal(shifts, expected)
        np.testing.assert_allclose(r, delta + expected @ lattice)
        k = np.array([[0., .25, .5], [1/3, 0., 0.]])
        dr, phase = image_phases(lattice, delta, reach, k)
        np.testing.assert_allclose(dr, r)
        np.testing.assert_allclose(phase, np.exp(2j*np.pi*(k @ expected.T)))
        self.assertIsNone(image_phases(lattice, delta, reach, None)[1])
