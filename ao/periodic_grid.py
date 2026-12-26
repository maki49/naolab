"""Primitive-cell quadrature for local operators between k and k+q."""
import numpy as np

from .grid import BlochGridBlocks


def _transfer(q):
    q = np.asarray(q, float)
    if q.shape != (3,) or not np.all(np.isfinite(q)):
        raise ValueError("Expected three finite reciprocal coordinates")
    return q-np.rint(q)


class _Tile:
    """Real AO samples with the absolute image labels needed at nonzero q."""
    def __init__(self, points, images, rows, offsets, size):
        self.points = points
        self.phi = np.concatenate([x.values[rows] for x in images], axis=1)
        self.atoms = np.array([x.atom for x in images])
        self.cells = np.array([x.translation for x in images])
        widths = np.array([x.values.shape[1] for x in images])
        self.starts = np.cumsum(widths)-widths
        self.image = np.repeat(np.arange(len(images)), widths)
        self.local = np.arange(len(self.image))-self.starts[self.image]
        # The native layout stores (i,j,U-T) only once. Image pairs with
        # disjoint support need no entry and address the extra zero element.
        shift = self.cells[None, :, :] - self.cells[:, None, :]
        start = np.array([[offsets.get((i, j, tuple(r)), -1) for j, r in zip(self.atoms, line)]
                          for i, line in zip(self.atoms, shift)])
        base = start[self.image]
        self.base = np.where(base < 0, size, base + self.local[:, None]*widths)
        self.size = size

    def indices(self):
        # Expand only this tile's pair indices, not a grid of AO products.
        index = self.base[:, self.image] + self.local
        return np.minimum(index, self.size, out=index)

    def phases(self, q, real=False):
        angle = 2*np.pi*(self.cells @ q)
        return np.cos(angle) if real else np.exp(1j*angle)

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
        self.offsets, self.dim, self.size = self.blocks.offsets, self.blocks.dim, self.blocks.size
        self.lookup = {(i, j, r): start for i, j, r, start, _, _ in grid.block_layout}

    def _sample(self, gradients=False):
        # tiles() streams contiguous strips. Cut each strip into small xyz
        # boxes so that most pairs of retained images actually overlap.
        _, ny, nz = self.shape
        budget = 4096 if gradients else 16384
        lines = min(4*ny, max(1, budget//nz))
        if lines >= ny:
            lines -= lines % ny
        for strip in self.integrator.tiles(lines*nz, gradients=gradients):
            if not strip.images:
                continue
            points = np.arange(strip.points.start, strip.points.stop)
            planes = max(1, len(points)//(ny*nz))
            points = points.reshape(planes, -1, nz)
            for y in range(0, points.shape[1], 8):
                for z in range(0, nz, 12):
                    local = points[:, y:y+8, z:z+12].ravel()
                    rows = local-strip.points.start
                    images = [x for x in strip.images if x.support[rows].any()]
                    if images:
                        tile = _Tile(local, images, rows, self.lookup, self.size)
                        grad = None
                        if gradients:
                            grad = np.concatenate([x.gradients[:, rows] for x in images], axis=2)
                        yield tile, grad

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

    def basis_density(self, dm, weights, q):
        """Centre derivatives for a Hermitian ground-state density per spin."""
        q = _transfer(q)
        packed = [self.blocks.pack(p, weights, real=True, pad=True) for p in dm]
        result = np.zeros((len(packed), len(self.offsets)-1, 3, self.npoints), complex)
        for tile, grad in self._sample(gradients=True):
            index = tile.indices()
            phase = tile.phases(q)
            for d, out in zip(packed, result):
                # Interchanging bra and ket, and relabelling k+q -> k,
                # gives twice the real ground-state DM times the same phase.
                products = grad*(tile.phi @ d[index].T)
                summed = np.add.reduceat(products, tile.starts, axis=2)
                for i, atom in enumerate(tile.atoms):
                    out[atom][:, tile.points] -= (2*phase[i])*summed[:, :, i]
        return result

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
