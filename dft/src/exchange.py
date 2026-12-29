"""SCF Fock matrices from localized RI. All energies and operators are in Ry."""
import numpy as np

from ao import fold_blocks
from periodic.mesh import product_mesh
from ri.integrals import atom_rows, density_blocks, fit_periodic
from ri.low_rank import RIBlocks, exchange_force, exchange_matrix, factor_density, matrix_pairs
from .density import pauli_components
from .exchange_stars import ExchangeStars


def expectation(matrices, density, weights):
    """Spin and k trace with unweighted density matrices."""
    return np.einsum("skij,skji,k->", matrices, density, weights).real


class Fock:
    """Fit geometry once. Each iteration updates only P(0,R) and K(k)."""
    def __init__(self, orbitals, backend, device, low_rank_exchange="off"):
        self.g = g = orbitals.g
        self.domain = orbitals.domain
        self.offsets = orbitals.offsets
        self.comm = orbitals.comm
        self.rows = atom_rows(len(g.sites), orbitals.comm)
        self.sym = orbitals.sym
        mesh = self.sym or g
        self.k = mesh.k
        repeat, shift = product_mesh(mesh.k, mesh.weights)
        self.period = repeat*(1+shift)
        self.stars = None
        options = {}
        if g.exx_symmetry_realspace and low_rank_exchange != "all":
            self.stars = ExchangeStars(self.sym, self.period, orbitals.comm, g.nspin)
            options["sectors"] = self.stars.sectors
        cs, vs, dc, dv = fit_periodic(g.lattice, g.sites, g.species, g.orbitals, repeat,
                                       g.ri, orbitals.comm, derivatives=g.cal_force, period=self.period,
                                       radial=getattr(orbitals, "radial", None))
        self.gamma = orbitals.gamma
        self.products = self.force_blocks = None
        if low_rank_exchange == "all" or (low_rank_exchange == "force" and g.cal_force):
            blocks = RIBlocks(self.period, self.k, np.diff(self.offsets), cs, vs,
                              (dc, dv) if g.cal_force else None, g.thresholds, g.grad_thresholds, self.comm)
            if low_rank_exchange == "all":
                self.products = blocks.products()
                return
            self.force_blocks = blocks
        from pylri import PeriodicRIExchange, cuda_compiled
        self.ri = PeriodicRIExchange(g.lattice, g.sites, np.diff(self.offsets), cs, vs, self.period,
                                     comm=orbitals.comm, partitioned=True, backend=backend,
                                     device=device if cuda_compiled else "cpu", **options, **g.thresholds)
        if g.cal_force and self.force_blocks is None:
            self.ri.set_derivatives(dc, dv, **g.grad_thresholds)

    def _blocks(self, component):
        pairs = dict(density_blocks(component, self.k, self.period, self.offsets, self.rows))
        # Native contractions are real and linear. A complex density needs
        # two contractions, with identical control flow on all ranks.
        yield 1., {key: block.real for key, block in pairs.items()}
        if self.domain.sum(int(any(np.any(abs(x.imag) > 1.e-14) for x in pairs.values()))):
            yield 1j, {key: block.imag for key, block in pairs.items()}

    def _components(self, dm, *, local=False):
        # Native RI consumes just the owned atom rows. Factorization needs
        # square matrices, and spinor Pauli traces need both spin blocks.
        rows = None
        if local and not self.g.spinor:
            rows = slice(self.offsets[self.rows.start], self.offsets[self.rows.stop])
        if self.sym:
            dm = self.sym.matrices(dm, rows=rows)
        elif rows is not None:
            dm = np.asarray(dm)[:, :, rows]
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
        for component, _ in self._components(dm, local=True):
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

    def _matrices(self, dm):
        if self.products is None:
            for blocks in self.blocks(dm):
                yield fold_blocks(blocks, self.g.lattice, self.g.k, self.offsets)
        else:
            for component, _ in self._components(dm):
                pairs = matrix_pairs(len(self.k), self.comm, None if self.sym is None else self.sym.reps)
                h = exchange_matrix(self.products, factor_density(component), pairs=pairs)
                yield h if self.sym is None else h[self.sym.reps]

    def matrix(self, dm):
        g = self.g
        fields = []
        for local in self._matrices(dm):
            k = self.domain.sum(local)
            fields.append(.5*g.alpha*(k+k.conj().swapaxes(-1, -2)))
        if g.spinor:
            v, x, y, z = fields
            return np.block([[v+z, x-1j*y], [x+1j*y, v-z]])[None]
        result = np.stack(fields)
        return result.real if self.gamma else result

    def force(self, dm):
        if self.products is not None or self.force_blocks is not None:
            out = np.zeros_like(self.g.sites)
            for component, mult in self._components(dm):
                f = (self.force_blocks.force(component) if self.products is None else
                     exchange_force(self.products, factor_density(component)))
                out += (.5*self.g.alpha*mult)*f
            return self.domain.sum(out)
        return self.g.alpha*sum(mult*self.ri.exchange_force(blocks)
                                for component, mult in self._components(dm, local=True)
                                for _, blocks in self._blocks(component))
