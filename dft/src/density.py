"""SCF densities on the local real grid and in the AO basis."""
import numpy as np

from ao import density, pack_density


def normalize(rho, ne, dv, domain):
    np.maximum(rho, 0., out=rho)
    charge = dv*domain.sum(rho.sum())
    if not np.isfinite(charge) or charge <= 0.:
        raise FloatingPointError("Invalid integrated SCF density")
    return rho*(ne/charge)


def weighted_matrix(coeff, occupation, weights):
    """Form w_k C_k f_k C_k^H, including a possibly empty spin channel."""
    active = np.flatnonzero(np.any(occupation != 0, axis=0))
    n = active[-1]+1 if len(active) else 0
    c = coeff[:, :, :n]
    return weights[:, None, None]*((c*occupation[:, None, :n]) @ c.conj().swapaxes(-1, -2))


class Density:
    """Retain the k matrices and packed grid blocks only for force calculations."""
    def __init__(self, orbitals, coeff, occupation):
        g, grid = orbitals.g, orbitals.grid
        fields, p, blocks = [], [], []
        for c, f in zip(coeff, occupation):
            ne = g.weights @ f.sum(axis=1)
            dm = weighted_matrix(c, f, g.weights)
            if orbitals.gamma and not g.cal_force:
                rho = density(grid, dm[0], symmetric=True)
            else:
                packed = (pack_density(grid, dm[0], orbitals.offsets) if orbitals.gamma else
                          pack_density(grid, dm, orbitals.offsets, kpoints=g.k))
                rho = density(grid, packed, symmetric=True, packed=True)
                if g.cal_force:
                    p.append(dm)
                    blocks.append(packed)
            fields.append(normalize(rho, ne, grid.grid_weight, orbitals.domain) if ne else rho)
        self.fields = np.array(fields)
        self.p, self.blocks = p, blocks
