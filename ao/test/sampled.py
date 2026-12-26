"""Explicit Bloch sums and dense grid contractions for independent test references."""
import numpy as np

from periodic.mesh import k_partners


def sample_bloch(grid, kpoints, npoints, *, gradients=False):
    """Sample the spatial Bloch basis on the integrator's local grid."""
    chi = np.zeros((len(kpoints), npoints, grid.nao), complex)
    grad = np.zeros((len(kpoints), 3, npoints, grid.nao), complex) if gradients else None
    for tile in grid.tiles(512, gradients=gradients):
        for image in tile.images:
            phase = np.exp(2j*np.pi*(kpoints @ image.translation))
            chi[:, tile.points, image.orbitals] += phase[:, None, None]*image.values
            if gradients:
                grad[:, :, tile.points, image.orbitals] += phase[:, None, None, None]*image.gradients
    return chi, grad, grid.grid_weight


def sample_psi(g):
    """Sample all KS bands on the local grid, retaining spinor components."""
    chi = sample_bloch(g.grid.integrator, g.k, g.grid.npoints)[0]
    if g.nspin == 4:
        chi = chi[:, None]
    return chi @ g.c


def project_field(bra, field, ket, weight):
    """Return <bra,K|field_q|ket,k> from cell samples, including their full Bloch phases."""
    return weight * (bra.conj().T @ (np.asarray(field).reshape(-1, 1) * ket))


def density_pair(left, dm, right):
    """Pointwise diagonal of left @ dm @ right^H on this grid slice."""
    return np.einsum("pi,pi->p", left @ dm, right.conj())


class SampledGrid:
    """AO contraction interface for synthetic bases with known grid values."""
    def __init__(self, k, chi, dv=1.):
        self.k, self.chi, self.dv = k, chi, dv
        self.npoints = chi.shape[1]

    def density(self, dm, weights, q):
        partner = k_partners(self.k, np.ones(len(self.k)), q)
        return sum(w*density_pair(a, p, b) for w, a, p, b in zip(weights, self.chi[partner], dm, self.chi))

    def project(self, field, q):
        partner = k_partners(self.k, np.ones(len(self.k)), q)
        return np.array([project_field(a, field, b, self.dv) for a, b in zip(self.chi[partner], self.chi)])
