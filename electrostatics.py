"""Periodic ion electrostatics in Ry and Bohr."""
import numpy as np
from scipy.special import erfc

from xc import derivatives_lda  # historical import location


def ion_force(lattice, sites, charges):
    """Periodic Ewald point-charge forces in Ry/Bohr for a fixed cell."""
    return _ewald(lattice, sites, charges, forces=True)


def ion_energy(lattice, sites, charges):
    """Ewald energy in Ry, with the compensating uniform background for G=0."""
    return _ewald(lattice, sites, charges, forces=False)


def _ewald(lattice, sites, charges, *, forces):
    charges = np.asarray(charges, float)
    volume = abs(np.linalg.det(lattice))
    alpha = np.sqrt(np.pi) / volume**(1/3)
    sites = (sites @ np.linalg.inv(lattice) % 1) @ lattice
    reciprocal = 2*np.pi*np.linalg.inv(lattice).T

    def vectors(cell, cutoff, extra):
        extent = np.ceil(cutoff*np.linalg.norm(np.linalg.inv(cell), axis=0)).astype(int) + extra
        indices = np.stack(np.meshgrid(*(np.arange(-n, n+1) for n in extent), indexing='ij'), axis=-1)
        return indices.reshape(-1, 3) @ cell

    # With alpha*r and G/(2*alpha) >= 7 the Gaussian tail is below 6e-22.
    cutoff = 7/alpha
    images = vectors(lattice, cutoff, 1)
    force = np.zeros_like(sites)
    real = 0.
    for i, ri in enumerate(sites):
        for j, rj in enumerate(sites):
            if not forces and j > i:
                continue
            delta = ri - rj - images
            radius = np.linalg.norm(delta, axis=1)
            if i != j and np.any(radius < 1e-12):
                raise ValueError("Two ions occupy the same periodic position")
            keep = (radius > 0) & (radius < cutoff)
            r = radius[keep]
            if not forces:
                real += (1 if i == j else 2)*charges[i]*charges[j]*np.sum(erfc(alpha*r)/r)
                continue
            weights = erfc(alpha*r)/r**3 + 2*alpha/np.sqrt(np.pi)*np.exp(-(alpha*r)**2)/r**2
            force[i] += charges[i]*charges[j] * (weights @ delta[keep])
    g = vectors(reciprocal, 14*alpha, 0)
    g2 = np.sum(g**2, axis=1)
    keep = (g2 > 0) & (g2 < (14*alpha)**2)
    g, g2 = g[keep], g2[keep]
    phases = np.exp(1j * sites @ g.T)
    sf = charges @ phases
    weights = 4*np.pi/volume*np.exp(-g2/(4*alpha**2))/g2
    if not forces:
        # The pair factor 1/2 cancels the Hartree-to-Ry conversion.
        self_term = 2*alpha/np.sqrt(np.pi)*(charges @ charges)
        background = np.pi/(volume*alpha**2)*charges.sum()**2
        return float(real + weights @ abs(sf)**2 - self_term - background)
    force += charges[:, None] * (((phases*sf.conj()).imag * weights) @ g)
    return 2*force
