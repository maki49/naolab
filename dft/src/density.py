"""SCF densities on the local real grid and in the AO basis."""
import numpy as np

from ao import density, pack_density


def normalize(rho, ne, dv, domain, *, spinor=False):
    """Normalize valence charge, scaling all spinor components together."""
    valence = rho[0] if spinor else rho
    np.maximum(valence, 0., out=valence)
    if spinor:
        # Bound nonphysical mixed densities without clipping signed moments.
        length = np.linalg.norm(rho[1:], axis=0)
        rho[1:] *= np.divide(valence, length, out=np.ones_like(length), where=length > valence)
    charge = dv*domain.sum(valence.sum())
    if not np.isfinite(charge) or charge <= 0.:
        raise FloatingPointError("Invalid integrated SCF density")
    return rho*(ne/charge)


def total_charge(fields):
    return fields[0] if len(fields) == 4 else fields.sum(axis=0)


def pauli_components(dm):
    """Tr_spin(sigma_a P) in charge, x, y, z order. Each component is Hermitian."""
    n = dm.shape[-1]//2
    uu, ud = dm[:, :n, :n], dm[:, :n, n:]
    du, dd = dm[:, n:, :n], dm[:, n:, n:]
    yield uu + dd
    yield ud + du
    yield 1j*(ud - du)
    yield uu - dd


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
        self.p, self.blocks = None, []
        self.kdm = []
        self.reduced = None

        def pack(component):
            if orbitals.gamma:
                return pack_density(grid, component[0].real, orbitals.offsets)
            return pack_density(grid, component, orbitals.offsets, kpoints=g.k)

        def contract(component):
            if orbitals.gamma and not g.cal_force:
                return density(grid, component[0].real, symmetric=True)
            packed = pack(component)
            if g.cal_force:
                self.blocks.append(packed)
            return density(grid, packed, symmetric=True, packed=True)

        fields = []
        for c, f in zip(coeff, occupation):
            dm = weighted_matrix(c, f, g.weights)
            if g.alpha or orbitals.integrals is not None:
                unweighted = dm/g.weights[:, None, None]
                if g.alpha:
                    self.kdm.append(unweighted)
                if orbitals.integrals is not None:
                    self.reduced = orbitals.integrals.mapping.pack_density(unweighted)
            if g.cal_force and not orbitals.comm.rank:
                # Only the owner of the two-centre tables needs P(k).
                self.p = dm if self.p is None else self.p+dm
            if g.spinor:
                fields.extend(map(contract, pauli_components(dm)))
            else:
                if orbitals.cached_grid:
                    rho = orbitals.integrals.density(self.reduced)
                    if g.cal_force:
                        # ground_forces consumes this only for the converged iterate.
                        self.blocks = map(pack, (dm,))
                else:
                    rho = contract(dm)
                ne = g.weights @ f.sum(axis=1)
                fields.append(normalize(rho, ne, grid.grid_weight, orbitals.domain) if ne else rho)
        self.fields = np.array(fields)
        if orbitals.sym and not orbitals.cached_grid:
            self.fields = orbitals.sym.fields(self.fields)
        if g.spinor:
            if not g.noncolin:
                self.fields[1:3] = 0.
            self.fields = normalize(self.fields, g.ne, grid.grid_weight, orbitals.domain, spinor=True)
