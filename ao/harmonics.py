"""Real spherical harmonics in ABACUS order 0, +1, -1, +2, -2, ..."""
import numpy as np
from scipy.linalg import block_diag


def real_harmonics(l, theta, phi):
    from scipy.special import sph_harm_y

    values = [sph_harm_y(l, 0, theta, phi).real]
    for m in range(1, l+1):
        y = np.sqrt(2)*sph_harm_y(l, m, theta, phi)
        values.extend((y.real, y.imag))
    return np.array(values)


def rotation(l, q):
    """Columns expand Y_lm(q^-1 r) in Y_lm'(r), including improper rotations."""
    # Exact angular quadrature for a product of two degree-l polynomials.
    z, weights = np.polynomial.legendre.leggauss(l+1)
    dphi = 2*np.pi/(2*l+1)
    theta, phi = np.meshgrid(np.arccos(z), dphi*np.arange(2*l+1), indexing="ij")
    unit = np.stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)], -1)
    x, y, z = np.moveaxis(unit @ q, -1, 0)
    source = real_harmonics(l, np.arctan2(np.hypot(x, y), z), np.arctan2(y, x))
    target = real_harmonics(l, theta, phi)
    matrix = dphi*np.einsum("mij,nij,i->mn", target, source, weights)
    matrix[abs(matrix) < 1.e-14] = 0.
    return matrix


def atom_rotations(basis, species, q):
    """Block-diagonal real AO rotations, shared by equivalent atoms."""
    shells = {it: [l for _, l, _, m in basis.orbital_indices(it) if m == 0] for it in set(species)}
    transforms = {l: rotation(l, q) for ls in shells.values() for l in set(ls)}
    by_type = {it: block_diag(*(transforms[l] for l in ls)) for it, ls in shells.items()}
    return tuple(by_type[it] for it in species)
