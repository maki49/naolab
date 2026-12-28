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
