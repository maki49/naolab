from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from abacus_io import load_orbitals
from ao import TwoCenter, read_nnkp_edges, wannier_overlaps, write_mmn
from linalg.parallel import get_comm


class WannierOverlaps(unittest.TestCase):
    def test_cell_phase_across_boundary_and_spin_sum(self):
        orbital = Path(__file__).resolve().parents[2]/"tests/PP_ORB/H_gga_6au_60Ry_1s.orb"
        lattice = np.diag([12.5, 13., 14.])  # 1s orbitals are disjoint from their periodic images
        sites = np.array([[3., 2., 1.]])
        k = np.array([[.4,0,0], [-.4,0,0]])
        edges = np.array([[0,1,1,0,0], [1,0,-1,0,0], [0,0,0,0,0]])
        c = np.exp(1j*np.array([.2,.8]))[:, None, None]
        with TwoCenter(load_orbitals([orbital])) as tables:
            m = wannier_overlaps(tables, lattice, sites, [0], k, c, edges, lmax=4)[:,0,0]
            distributed = wannier_overlaps(tables, lattice, sites, [0], k, c, edges,
                                          lmax=4, comm=get_comm())
            np.testing.assert_allclose(distributed[:, 0, 0], m)
            spinors = np.stack((c,c*1j), axis=1)/np.sqrt(2)
            ms = wannier_overlaps(tables, lattice, sites, [0], k, spinors, edges, lmax=4)
        # For a spherical orbital the remaining radial form factor is real.
        self.assertAlmostEqual(np.angle(m[0]), .6 - 2*np.pi*.2*3./12.5, places=10)
        np.testing.assert_allclose(m[1], m[0].conj(), atol=1e-12)
        self.assertAlmostEqual(m[2].real, 1., places=5)
        np.testing.assert_allclose(ms[:,0,0], m)
        self.assertLess(abs(m[0]), m[2].real)

    def test_nnkp_retains_images_and_verifies_columns(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"mesh.nnkp"
            path.write_text("begin kpoints\n2\n0 0 0\n0.5 0 0\nend kpoints\n"
                            "begin nnkpts\n1\n1 2 -1 0 0\n2 1 1 0 0\nend nnkpts\n")
            k = np.array([[0., 0, 0], [.5, 0, 0]])
            np.testing.assert_array_equal(read_nnkp_edges(path, k),
                                          [[0, 1, -1, 0, 0], [1, 0, 1, 0, 0]])
            with self.assertRaisesRegex(ValueError, "representatives"):
                read_nnkp_edges(path, -k)

    def test_formatted_band_order_and_failed_write(self):
        edges = [[0,1,0,0,0],[1,0,0,0,0]]
        m = np.arange(8).reshape(2,2,2) + .5j
        with TemporaryDirectory() as temp:
            path = Path(temp)/"x.mmn"
            write_mmn(path, 2, edges, m)
            lines = path.read_text().splitlines()
            self.assertEqual(lines[1:3], ["2 2 1", "1 2 0 0 0"])
            parsed = np.loadtxt(lines[3:7])
            np.testing.assert_array_equal(parsed[:,0]+1j*parsed[:,1], m[0].ravel(order="F"))
            with self.assertRaises(ValueError):
                write_mmn(path, 2, edges[:1], m[:1])
            self.assertEqual(lines, path.read_text().splitlines())
