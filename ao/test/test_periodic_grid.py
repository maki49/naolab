"""Primitive quadrature versus explicit Bloch sums with independent phases."""
from pathlib import Path
import unittest

import numpy as np
from pyabacus.ModuleGint import GridIntegrator

from abacus_io import load_orbitals
from ao import PeriodicGrid, transported_projection
from ao.grid import BlochGridBlocks, pack_density
from ao.test.sampled import density_pair, project_field, sample_bloch


class PeriodicGridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets = Path(__file__).resolve().parents[2]/"tests/PP_ORB"
        cls.basis = load_orbitals([assets/"H_gga_6au_60Ry_1s.orb", assets/"Si_dojo_6au_sz.orb"])
        cls.lattice = np.array([[7., 0., 0.], [.7, 7.6, 0.], [.3, -.4, 8.1]])
        # Off-cell atom, different AO widths, a shifted and reordered mesh.
        cls.sites = np.array([[1.15, -.21, .34], [.28, .53, .86]]) @ cls.lattice
        cls.species = [1, 0]
        cls.mesh = (11, 13, 20)
        cls.k = np.array([[.125, .2, 0.], [-.375, .2, 0.], [-.125, .2, 0.], [.375, .2, 0.]])
        cls.w = np.full(4, .25)
        cls.offsets = np.cumsum([0, *[len(cls.basis.orbital_indices(i)) for i in cls.species]])
        cls.args = cls.lattice, cls.sites, cls.species, cls.basis, cls.mesh
        cls.chi, cls.grad, cls.dv = sample_bloch(GridIntegrator(*cls.args), cls.k, np.prod(cls.mesh),
                                                gradients=True)
        rng = np.random.default_rng(71)
        shape = (len(cls.k), cls.offsets[-1], cls.offsets[-1])
        cls.p = rng.normal(size=shape)+1j*rng.normal(size=shape)
        cls.f = rng.normal(size=np.prod(cls.mesh))+1j*rng.normal(size=np.prod(cls.mesh))

    def test_directed_maps_and_adjoint(self):
        grid = PeriodicGrid(GridIntegrator(*self.args), self.mesh, self.k, self.offsets)
        # The last transfer has no commensurate supercell or partner mesh.
        for qx in (0., -.5, .25, -1/3, np.sqrt(2)/7):
            q = np.array([qx, 0., 0.])
            left = sample_bloch(grid.integrator, self.k+q, grid.npoints)[0]
            weights = np.array([.12, .19, .45, .24])
            rho = sum(w*density_pair(a, p, b) for w, a, p, b in zip(weights, left, self.p, self.chi))
            v = np.array([project_field(a, self.f, b, self.dv) for a, b in zip(left, self.chi)])
            d = grid.density(self.p, weights, q)
            h = grid.project(self.f, q)
            np.testing.assert_allclose(d, rho, atol=2e-12, rtol=0)
            np.testing.assert_allclose(h, v, atol=2e-12, rtol=0)
            np.testing.assert_allclose(self.dv*np.vdot(d, self.f),
                                       np.einsum("k,kij,kij->", weights, self.p.conj(), h), atol=2e-12, rtol=0)
        with self.assertRaises(ValueError):
            grid.density(self.p, self.w, q, real=True)

    def test_transported_projection(self):
        grid = PeriodicGrid(GridIntegrator(*self.args), self.mesh, self.k, self.offsets)
        partner = np.array([3, 2, 0, 1])  # +1/4, folded in the input order
        connection = np.stack([self.p, self.p.conj(), 1j*self.p], axis=1)
        z = -self.grad - self.chi[:, None] @ connection
        bra, ket = transported_projection(grid, self.f, partner, connection)
        batch = transported_projection(grid, np.stack([self.f, 1j*self.f]), partner, connection)
        for actual, ref in zip(batch, (bra, ket)):
            np.testing.assert_allclose(actual, np.stack([ref, 1j*ref]), atol=2e-12, rtol=0)
        for k, K in enumerate(partner):
            for d in range(3):
                ref = project_field(z[K, d], self.f, self.chi[k], self.dv)
                np.testing.assert_allclose(bra[k, d], ref, atol=2e-12, rtol=0)
                ref = project_field(self.chi[K], self.f, z[k, d], self.dv)
                np.testing.assert_allclose(ket[k, d], ref, atol=2e-12, rtol=0)

    def test_shared_density_phases(self):
        grid = GridIntegrator(*self.args)
        # Same phase for many translations. A nearby incommensurate mesh
        # must still retain distinguishable translations, with both directions.
        k = np.array([[.25, 0., 0.], [-.25, 0., 0.]])
        dm = self.p[:2]
        for shift in (0., 1.e-9):
            points = k + [0., shift, 0.]
            blocks = BlochGridBlocks(grid, points, self.offsets)
            self.assertLess(len(blocks.groups), len(grid.block_layout))
            packed = pack_density(grid, dm, self.offsets, kpoints=points)
            raw = np.arange(blocks.size, dtype=float)/blocks.size
            expected = np.zeros_like(dm)
            for i, j, r, start, n, m in grid.block_layout:
                u = slice(self.offsets[i], self.offsets[i+1])
                v = slice(self.offsets[j], self.offsets[j+1])
                phase = np.exp(2j*np.pi*(points @ r))
                s = slice(start, start+n*m)
                p = np.einsum("k,kij->ij", phase.conj(), dm[:, u, v])
                np.testing.assert_allclose(packed[s], p.real.ravel(), atol=2.e-14, rtol=0.)
                expected[:, u, v] += phase[:, None, None]*raw[s].reshape(n, m)
            np.testing.assert_allclose(blocks.fold(raw), expected, atol=2.e-13, rtol=0.)

    def test_momentum_projection(self):
        grid = PeriodicGrid(GridIntegrator(*self.args), self.mesh, self.k, self.offsets)
        field = np.column_stack([self.f, np.roll(self.f, 1), self.f.conj()])
        for q in ([0., 0., 0.], [-.5, 0., 0.], [.25, -.1, .3]):
            left, grad, _ = sample_bloch(grid.integrator, self.k+q, grid.npoints, gradients=True)
            ref = np.zeros_like(self.p)
            for k, d in np.ndindex(len(self.k), 3):
                ref[k] += project_field(left[k], field[:, d], self.grad[k, d], self.dv)
                ref[k] -= project_field(grad[k, d], field[:, d], self.chi[k], self.dv)
            np.testing.assert_allclose(grid.project_momentum(field, q), ref/(2j), atol=2e-12, rtol=0)

    def test_grid_slices(self):
        full = PeriodicGrid(GridIntegrator(*self.args), self.mesh, self.k, self.offsets)
        for q in ([0., 0., 0.], [.25, 0., 0.]):
            rho, v = [], np.zeros_like(self.p)
            for start, stop in [(0, 3), (3, 11)]:
                box = (slice(start, stop), slice(None), slice(None))
                grid = GridIntegrator(*self.args, grid_slice=box)
                part = PeriodicGrid(grid, (stop-start, *self.mesh[1:]), self.k, self.offsets)
                rho.append(part.density(self.p, self.w, q))
                v += part.project(self.f.reshape(self.mesh)[box], q)
            np.testing.assert_allclose(np.concatenate(rho), full.density(self.p, self.w, q), atol=1e-12)
            np.testing.assert_allclose(v, full.project(self.f, q), atol=1e-12)

    def test_moving_centres(self):
        grid = PeriodicGrid(GridIntegrator(*self.args), self.mesh, self.k, self.offsets)
        p = self.p+self.p.conj().swapaxes(1, 2)
        q = np.array([.25, 0., 0.])
        partner = [3, 2, 0, 1]
        dn = grid.basis_density([p], self.w, q)[0]
        batch = grid.basis_density([p, 2*p], self.w, [q, -q], atoms=[1, 0])
        np.testing.assert_allclose(batch[0, 0], dn[::-1], atol=2e-12)
        np.testing.assert_allclose(batch[1, 1], 2*dn[::-1].conj(), atol=2e-12)
        ket = grid.ket_derivative(self.f.real)
        for k, a in enumerate(self.chi):
            for axis in range(3):
                ref = project_field(a, self.f.real, -self.grad[k, axis], self.dv)
                np.testing.assert_allclose(ket[k, axis], ref, atol=1e-8, rtol=0)
        for i, axis in np.ndindex(2, 3):
            sl = slice(*self.offsets[i:i+2])
            grad = -self.grad[:, axis, :, sl]
            ref = sum(self.w[k]*(density_pair(grad[K], p[k, sl], self.chi[k])
                                + density_pair(self.chi[K], p[K, :, sl], grad[k]))
                      for k, K in enumerate(partner))
            np.testing.assert_allclose(dn[i, axis], ref, atol=2e-12, rtol=0)
