"""One-sided centre derivatives and parallel transport of nonorthogonal Bloch AOs."""
import numpy as np

from periodic.images import derivative_tiles
from periodic.mesh import same_q
from .two_center import overlap_matrices


def ao_connection(basis, lattice, sites, species, kpoints):
    """Return S^-1 <Phi|d_ket Phi> [k, axis, AO, AO] for all ket centres.

    At transfer q, use the row momentum k+q and select the moving columns
    *after* solving in the full AO space. Supply a fresh radial collection.
    """
    s, ds = overlap_matrices(basis, lattice, sites, species, kpoints, ket_center_derivative=True)
    return np.linalg.solve(s[:, None], ds)


def transported_projection(grid, field, partner, connection):
    """Local <Z_K|field|Phi_k> and <Phi_K|field|Z_k> for K=partner[k].

    Each column of Z is the centre derivative of its own AO with the
    in-span component removed. A field of shape (...,npoints) yields two
    (...,k,axis,AO_K,AO_k) arrays. No k weights or MPI reduction.
    """
    field = np.asarray(field)
    if field.shape[-1:] != (grid.npoints,):
        raise ValueError("Expected field[..., npoints] on the local grid")
    batch = field.shape[:-1]
    field = field.reshape(-1, grid.npoints)*grid.integrator.grid_weight
    nk, _, nao, _ = connection.shape
    bra = np.zeros((len(field), *connection.shape), complex)
    # With real AOs, exchanging the legs and reversing both k points
    # preserves the complex field. This does not require real TDA roots.
    match = same_q(grid.k[:, None], -grid.k)
    reverse = match.argmax(axis=1)
    paired = (np.all(match.sum(axis=1) == 1)
              and np.array_equal(partner[reverse[partner]], reverse)
              and np.allclose(connection[reverse], connection.conj(), rtol=0., atol=1.e-12))
    if not paired:
        ket = np.zeros_like(bra)
    for part, images in derivative_tiles(grid.integrator, None, grid.k):
        size = part.stop-part.start
        phi = np.zeros((nk, size, nao), complex)
        z = np.zeros((nk, 3, size, nao), complex)
        for orbitals, copies in images.values():
            phases, values, gradients, _ = zip(*copies)
            phase = np.stack(phases, axis=1)
            phi[:, :, orbitals] = (phase @ np.stack(values).reshape(len(copies), -1)).reshape(nk, size, -1)
            z[:, :, :, orbitals] = (-phase @ np.stack(gradients).reshape(len(copies), -1)).reshape(nk, 3, size, -1)
        z -= phi[:, None] @ connection
        v = field[:, part, None]
        for k, K in enumerate(partner):
            # All axes and fields share the same tile of Bloch samples.
            left = z[K].conj().transpose(0, 2, 1).reshape(3*nao, size)
            right = (v*phi[k]).transpose(1, 0, 2).reshape(size, -1)
            bra[:, k] += (left @ right).reshape(3, nao, -1, nao).transpose(2, 0, 1, 3)
            if not paired:
                ket[:, k] += (v*phi[K].conj())[:, None].swapaxes(-1, -2) @ z[k]
    if paired:
        ket = bra[:, reverse[partner]].swapaxes(-1, -2)
    shape = (*batch, *connection.shape)
    return bra.reshape(shape), ket.reshape(shape)


class PolarTransport:
    """Derivatives of the reference polar frame, resolved by Bloch momentum.

    Derivative matrices contain all moving columns. For a wave at k and
    perturbations (i,q),(j,p), take intermediate legs at k+q and k+p and
    the output at k+q+p. Conjugate legs use the opposite transfers.
    """
    component = ((0, 1, 2), (1, 3, 4), (2, 4, 5))

    def __init__(self, basis, lattice, sites, species, k):
        self.k = k
        self.offsets = np.cumsum([0, *(len(basis.orbital_indices(t)) for t in species)])
        self.ao = [slice(i, j) for i, j in zip(self.offsets, self.offsets[1:])]
        s, ds, dds = overlap_matrices(basis, lattice, sites, species, k, hessians=True)
        self.inverse = np.linalg.inv(s)
        self.w = self.inverse[:, None] @ ds
        self.w2 = self.inverse[:, None] @ dds
        # <Xi_i|Xi_j>. The bare mixed overlap is minus the ket Hessian.
        self.gram = -dds[:, self.component]
        self.gram -= ds.conj().transpose(0, 1, 3, 2)[:, :, None] @ self.w[:, None]

    def coefficients(self, c, out, indices, intermediate):
        """One or two derivatives of C_PT. c can include a leading spinor axis."""
        i, x = divmod(indices[0], 3)
        u = self.ao[i]
        if len(indices) == 1:
            return -self.w[out, x, :, u] @ c[..., u, :]
        j, y = divmod(indices[1], 3)
        v = self.ao[j]
        kq, kp = intermediate
        a, b = c[..., u, :], c[..., v, :]
        value = self.w[out, x, :, u] @ (self.w[kp, y, u, v] @ b)
        value += self.w[out, y, :, v] @ (self.w[kq, x, v, u] @ a)
        if i == j:
            value -= self.w2[out, self.component[x][y], :, u] @ a
        # -1/2 S^{-1} (Xi_i^H Xi_j + Xi_j^H Xi_i) C_0, in the full AO span.
        value -= .5*self.inverse[out, :, u] @ (self.gram[kp, x, y, u, v] @ b)
        value -= .5*self.inverse[out, :, v] @ (self.gram[kq, y, x, v, u] @ a)
        return value

    def tiles(self, grid, *, second):
        """Yield Phi, Xi_i and optionally Q_0 Phi_ij on a primitive grid tile."""
        nk, nao = len(self.k), self.offsets[-1]
        width = max(1, min(1024, (32 << 20)//(16*10*nk*nao)))
        for part, images in grid.integrator.tiles(width, hessians=True):
            shape = (part.stop-part.start, nao)
            phi = np.zeros((nk, *shape), complex)
            z = np.zeros((nk, 3, *shape), complex)
            zz = np.zeros((nk, 6, *shape), complex) if second else None
            for im in images:
                phase = np.exp(2j*np.pi*(self.k @ im.translation))[:, None, None]
                phi[..., im.orbitals] += phase*im.values
                z[..., im.orbitals] -= phase[:, None]*im.gradients
                if second:
                    zz[..., im.orbitals] += phase[:, None]*im.hessians
            z -= phi[:, None] @ self.w
            if second:
                zz -= phi[:, None] @ self.w2
            yield part, phi, z, zz
