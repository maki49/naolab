"""Primitive-cell quadrature for local operators between k and k+q."""
import numpy as np

from .grid import BlochGridBlocks


def _transfer(q):
    q = np.asarray(q, float)
    if q.shape != (3,) or not np.all(np.isfinite(q)):
        raise ValueError("Expected three finite reciprocal coordinates")
    return q-np.rint(q)


class PeriodicGrid:
    """Weighted density and unweighted potential projection on a primitive grid.

    The supplied GridIntegrator can cover a local box of shape 'shape'. All k
    points and q use reciprocal fractional coordinates. P[k] has k+q on the
    left and k on the right. Both directed block orientations are retained.
    """
    def __init__(self, grid, shape, kpoints, offsets):
        self.integrator = grid
        self.shape = tuple(shape)
        self.npoints = int(np.prod(shape))
        self.k = np.asarray(kpoints, float)
        if (len(self.shape) != 3 or min(self.shape) <= 0 or self.k.ndim != 2 or self.k.shape[1] != 3
                or len(self.k) == 0 or not np.isfinite(self.k).all()):
            raise ValueError("Expected local grid shape (nx,ny,nz) and k points (nk,3)")
        self.blocks = BlochGridBlocks(grid, self.k, offsets)

    def density(self, dm, weights, q=(0., 0., 0.), *, real=False):
        """Full Bloch density. Set real only for a known real density at 2q=G."""
        q = _transfer(q)
        data = self.blocks.pack(dm, weights, real=real)
        if real:
            if not np.allclose(2*q, np.rint(2*q), atol=1e-10, rtol=0):
                raise ValueError("Real response requires a self-inverse q")
        if not np.any(q):
            if real:
                return self.integrator.cal_gint_rho(data, symmetric=False).ravel()
            # The two real channels share one sweep over native grid blocks.
            parts = np.stack((data.real, data.imag))
            re, im = self.integrator.cal_gint_rho(parts, symmetric=False)
            return (re+1j*im).ravel()
        result = self.integrator.cal_gint_rho_q(data, q).ravel()
        return result.real if real else result

    def project(self, field, q=(0., 0., 0.)):
        """Project a full Bloch field. No k weights or MPI reduction."""
        q = _transfer(q)
        field = np.asarray(field).reshape(self.shape)
        if not np.any(q):
            data = self.integrator.cal_gint_vl(field.real.copy())
            if np.iscomplexobj(field) and field.imag.any():
                data = data + 1j*self.integrator.cal_gint_vl(field.imag.copy())
            return self.blocks.fold(data)
        return self.blocks.fold(self.integrator.cal_gint_vl_q(field, q))

    def project_momentum(self, field, q=(0., 0., 0.)):
        """Project (p.F + F.p)/2 from k to k+q for a full Bloch vector field."""
        field = np.asarray(field).reshape(*self.shape, 3)
        return self.blocks.fold(self.integrator.cal_gint_momentum_q(field, q))

    def basis_density(self, dm, weights, q, atoms=None):
        """AO centre derivatives per spin, optionally batched over q and selected atoms."""
        packed = np.stack([self.blocks.pack(p, weights, real=True) for p in dm])
        out = self.integrator.cal_gint_basis_density_q(packed, q, atoms)
        return out.reshape(*out.shape[:-3], self.npoints)

    def ket_derivative(self, field):
        """Return <mu,k|V|-grad nu,k> for a periodic real field."""
        data = self.integrator.cal_gint_dvlocal(np.asarray(field).reshape(self.shape))
        return -np.stack([self.blocks.fold(axis) for axis in data], axis=1)


def sample_orbitals(grid, k, coeff, points):
    """Temporary Bloch sums on sorted local point indices, then AO -> orbital."""
    result = np.empty((len(k), len(points), coeff.shape[-1]), complex)
    phases = {}
    for tile in grid.tiles(512):
        start, stop = np.searchsorted(points, [tile.points.start, tile.points.stop])
        if start == stop:
            continue
        rows = points[start:stop]-tile.points.start
        chi = np.zeros((len(k), len(rows), grid.nao), complex)
        for image in tile.images:
            r = tuple(image.translation)
            if r not in phases:
                phases[r] = np.exp(2j*np.pi*(k @ r))
            chi[:, :, image.orbitals] += phases[r][:, None, None]*image.values[rows]
        result[:, start:stop] = chi @ coeff
    return result
