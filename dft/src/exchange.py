"""SCF Fock matrices from localized RI. All energies and operators are in Ry."""
import numpy as np

from ao import fold_blocks
from ao.ri import atom_rows, density_blocks, fit_periodic, product_mesh
from .density import pauli_components
from .exchange_stars import ExchangeStars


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
        self.stars = None
        options = {}
        if g.exx_symmetry_realspace:
            self.stars = ExchangeStars(self.sym, self.period, orbitals.comm, g.nspin)
            options["sectors"] = self.stars.sectors
        cs, vs, dc, dv = fit_periodic(g.lattice, g.sites, g.species, g.orbitals, repeat,
                                       g.ri, orbitals.comm, derivatives=g.cal_force, period=self.period)
        self.ri = PeriodicRIExchange(g.lattice, g.sites, np.diff(self.offsets), cs, vs, self.period,
                                     comm=orbitals.comm, partitioned=True, backend=backend,
                                     device=device if cuda_compiled else "cpu", **options, **g.thresholds)
        if g.cal_force:
            self.ri.set_derivatives(dc, dv, **g.grad_thresholds)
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

    def blocks(self, dm):
        """Local signed exchange blocks, before hybrid scaling and k folding."""
        channels = []
        for component, _ in self._components(dm):
            values = {}
            for factor, blocks in self._blocks(component):
                part = self.ri.apply_exchange(blocks)
                if factor == 1.:
                    values = part
                else:
                    for key, x in part.items():
                        values[key] = values.get(key, 0.) + factor*x
            channels.append(values)
        return self.stars.restore(channels) if self.stars else channels

    def matrix(self, dm):
        g = self.g
        fields = []
        for blocks in self.blocks(dm):
            local = fold_blocks(blocks, g.lattice, g.k, self.offsets)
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
