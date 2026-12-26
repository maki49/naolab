"""Ordered-pair assembly in a skew cell with unequal shell sizes."""
from pathlib import Path
import unittest

import numpy as np

from abacus_io import load_orbitals
from ao import TwoCenter, plane_wave_matrices


class Rayleigh(unittest.TestCase):
    def test_unfolded_transfer_and_partition(self):
        assets = Path(__file__).resolve().parents[2]/"tests/PP_ORB"
        basis = load_orbitals([assets/"H_gga_6au_60Ry_1s.orb", assets/"Si_dojo_6au_sz.orb"])
        lattice = np.array([[7., 0., 0.], [.7, 7.6, 0.], [.3, -.4, 8.1]])
        sites = np.array([[1.15, -.21, .34], [.28, .53, .86]]) @ lattice
        k = np.array([[.125, .2, 0.], [-.375, .2, 0.]])
        q = np.array([1.25, -.1, .3])
        shift = np.array([.37, -.21, .5])
        with TwoCenter(basis) as tables:
            def blocks(centers, kpoints, transfer, pol, **partition):
                return plane_wave_matrices(tables, lattice, centers, [1, 0], kpoints, transfer, 3,
                                           polarization=pol, **partition)

            for e in (None, np.array([.3j, .7, -.1+.4j])):
                full = blocks(sites, k, q, e)
                self.assertGreater(np.linalg.norm(full), 1.e-3)
                parts = [blocks(sites, k, q, e, rank=r, size=5) for r in range(5)]
                self.assertFalse(parts[-1].any())
                np.testing.assert_allclose(sum(parts), full, atol=2.e-13, rtol=0)
                reverse = blocks(sites, k+q, -q, None if e is None else e.conj())
                np.testing.assert_allclose(reverse.conj().swapaxes(1, 2), full, atol=2.e-13, rtol=0)
                translated = blocks(sites+shift@lattice, k, q, e)
                np.testing.assert_allclose(translated, np.exp(2j*np.pi*(shift@q))*full, atol=2.e-13, rtol=0)
