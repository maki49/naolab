"""SCF Fock matrices from localized RI. All energies and operators are in Ry."""
import numpy as np

from ao import fold_blocks
from ao.ri import atom_rows, density_blocks, fit_periodic, product_mesh
from .density import pauli_components


def expectation(matrices, density, weights):
    """Spin and k trace with unweighted density matrices."""
    return np.einsum("skij,skji,k->", matrices, density, weights).real


class Fock:
    """Fit geometry once. Each iteration updates only P(0,R) and K(k)."""
    def __init__(self, orbitals, backend, device):
        from pylri import PeriodicRIExchange, cuda_compiled

        self.g, self.domain = g, domain = orbitals.g, orbitals.domain
        self.offsets = orbitals.offsets
        self.rows = atom_rows(len(g.sites), orbitals.comm)
        self.sym = orbitals.sym
        mesh = self.sym or g
        self.k = mesh.k
        repeat, shift = product_mesh(mesh.k, mesh.weights)
        self.period = repeat*(1+shift)
        cs, vs, dc, dv = fit_periodic(g.lattice, g.sites, g.species, g.orbitals, repeat,
                                       g.ri, orbitals.comm, derivatives=g.cal_force)
        self.ri = PeriodicRIExchange(g.lattice, g.sites, np.diff(self.offsets), cs, vs, self.period,
                                     comm=orbitals.comm, partitioned=True, backend=backend,
                                     device=device if cuda_compiled else "cpu", **g.thresholds)
        if g.cal_force:
            self.ri.set_derivatives(dc, dv, **g.thresholds)
        self.gamma = orbitals.gamma

    def _blocks(self, component):
        pairs = dict(density_blocks(component, self.k, self.period, self.offsets, self.rows))
        # Native contractions are real and linear. A complex density needs
        # two contractions, with identical control flow on all ranks.
        yield 1., {key: block.real for key, block in pairs.items()}
        if self.domain.sum(int(any(np.any(abs(x.imag) > 1.e-14) for x in pairs.values()))):
            yield 1j, {key: block.imag for key, block in pairs.items()}

    def _components(self, dm):
        if self.sym:
            dm = self.sym.matrices(dm)
        if self.g.spinor:
            # Pauli expansion P = (P0 I + P.sigma)/2. Spin trace gives
            # a factor of two in the energy and the fixed-P force.
            for component in pauli_components(dm[0]):
                yield component*.5, 2
        else:
            for channel in dm:
                yield channel/self.g.degeneracy, self.g.degeneracy

    def matrix(self, dm):
        g = self.g
        fields = []
        for component, _ in self._components(dm):
            local = sum(factor*fold_blocks(self.ri.apply_exchange(blocks), g.lattice, g.k, self.offsets)
                        for factor, blocks in self._blocks(component))
            k = self.domain.sum(local)
            fields.append(.5*g.alpha*(k+k.conj().swapaxes(-1, -2)))
        if g.spinor:
            v, x, y, z = fields
            return np.block([[v+z, x-1j*y], [x+1j*y, v-z]])[None]
        result = np.stack(fields)
        return result.real if self.gamma else result

    def force(self, dm):
        return self.g.alpha*sum(mult*self.ri.exchange_force(blocks)
                                for component, mult in self._components(dm)
                                for _, blocks in self._blocks(component))
