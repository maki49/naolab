"""Compare distributed real and complex FFTs with full-grid references."""
import unittest

import numpy as np
from mpi4py import MPI

from periodic.domain import GridDomain


class TestSlabFFT(unittest.TestCase):
    def test_real_gamma_matches_full_complex_projection(self):
        comm = MPI.COMM_WORLD
        lattice = np.array([[3., .4, .8], [.1, 3.7, .2], [.7, 0., 4.]])
        rng = np.random.default_rng(11)
        for mesh in [(2*comm.size+1, 3*comm.size+1, 7), (2*comm.size+2, 8, 6)]:
            with self.subTest(mesh=mesh):
                grid = GridDomain(mesh, comm)
                axes = (0, 1, 2)
                rho, flux = rng.normal(size=mesh), rng.normal(size=mesh+(3,))
                for a in (rho, flux):
                    r = grid.rfftn(a[grid.real_slice])
                    np.testing.assert_allclose(r, np.fft.rfftn(a, axes=axes)[grid.reciprocal_slice], atol=1e-11)
                    np.testing.assert_allclose(grid.irfftn(r), a[grid.real_slice], atol=1e-12)
                # With skew axes the cutoff can keep only one of two modes
                # on a Nyquist plane. Compare with the previous full FFT.
                cutoff = 53.
                gv = GridDomain(mesh).miller() @ (2*np.pi*np.linalg.inv(lattice).T)
                g2 = np.sum(gv*gv, axis=-1)
                keep = (g2 > 0.) & (g2 <= cutoff)
                v = np.zeros(mesh)
                v[keep] = 8*np.pi/g2[keep]
                ig = 1j*gv*keep[..., None]
                vp, gp = grid.gamma_kernels(lattice, cutoff, gradient=True)
                rg = np.fft.fftn(rho)
                rp = grid.rfftn(rho[grid.real_slice])
                for full, packed in (
                    (v*rg, vp*rp),
                    (ig*rg[..., None], gp*rp[..., None]),
                    (np.sum(ig*np.fft.fftn(flux, axes=axes), axis=-1),
                     np.einsum("...i,...i->...", gp, grid.rfftn(flux[grid.real_slice]))),
                ):
                    reference = np.fft.ifftn(full, axes=axes).real[grid.real_slice]
                    np.testing.assert_allclose(grid.irfftn(packed), reference, atol=1e-12, rtol=1e-12)

    def test_uneven_scalar_and_vector(self):
        comm = MPI.COMM_WORLD
        mesh = (2*comm.size+1, 3*comm.size+1, 7)
        grid = GridDomain(mesh, comm)
        rng = np.random.default_rng(72)
        for shape in [mesh, (*mesh, 3)]:
            a = rng.normal(size=shape)
            local = a[grid.real_slice]
            result = grid.fftn(local)
            expected = np.fft.fftn(a, axes=(0, 1, 2))[grid.reciprocal_slice]
            np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(grid.ifftn(result), local, rtol=1e-12, atol=1e-12)
