"""Bind shared pair integrals to SCF's AO density and potential interface."""
from dataclasses import dataclass

import numpy as np

from ao.low_rank import Factors, exchange_matrix
from ao.products import PairProducts
from ao.ri import bvk_mesh
from symbasis.derivatives import InvariantDerivatives
from symbasis.exchange import project_exchange
from symbasis.factorized import FactorizedExchange, factorized_exchange
from symbasis.grid import DensityMap, GridOrbits
from symbasis.invariant import InvariantDensityMap


@dataclass
class SCFIntegrals:
    """Fixed-geometry maps. Both operators consume the same packed density."""
    mapping: InvariantDensityMap
    grid: DensityMap | None
    kernel: np.ndarray | FactorizedExchange | None
    gamma: bool

    def _potential(self, vector):
        v = self.mapping.unpack_potential(vector)
        return v.real if self.gamma else v

    def project(self, field):
        return self._potential(self.grid.project(field))

    def density(self, p):
        mesh = self.grid.orbits.domain.mesh
        return self.grid.density(p).real.reshape(-1, *mesh[1:])

    def exchange(self, p, *, low_rank=False):
        if low_rank and isinstance(self.kernel, FactorizedExchange):
            # The copy coordinates contain sqrt(star weight) and the partner
            # normalization. Restore sqrt(w_k) before the adjoint projection.
            nk = len(self.mapping.sym.k)
            factors = [Factors(u, s) for u, s in self.mapping.density_factors(p)]
            def directed():
                for k, l, count, reverse in self.kernel.pairs:
                    yield k, l, count
                    if reverse:
                        yield l, k, count
            h = exchange_matrix(self.kernel.products, factors, pairs=directed())
            y = self.mapping.project(h.swapaxes(1, 2))*(-self.kernel.scale*np.sqrt(nk)/2)
            return self._potential(self.mapping.sym.domain.sum(y))[None]
        if isinstance(self.kernel, FactorizedExchange):
            return self._potential(self.kernel.apply(self.mapping, p))[None]
        return self._potential(self.kernel @ p)[None]

    @property
    def exchange_gradients(self):
        return isinstance(self.kernel, FactorizedExchange) and self.kernel.products.gradients is not None

    def explicit_force(self, orbitals, p, field):
        """Local forces for the cached grid and/or factorized RI exchange."""
        g = orbitals.g
        frame = self.kernel.products.coeff if self.exchange_gradients else self.mapping.orbital_frame()
        derivative = InvariantDerivatives(self.mapping, p, frame)
        out = np.zeros_like(g.sites)
        if self.grid is not None:
            out += derivative.grid_force(self.grid, orbitals.grid, field)
        if self.exchange_gradients:
            exact = not (any(g.thresholds.values()) or any(g.grad_thresholds.values()))
            out += derivative.exchange_force(self.kernel, reduce_pairs=exact)
        return out


def _exchange(orbitals, options, mapping, frame, partner, required_grid):
    g, sym, comm = orbitals.g, orbitals.sym, orbitals.comm
    if not g.alpha or options.exchange == "ao":
        return None
    try:
        bvk_mesh(sym.k, sym.weights)
    except ValueError:
        if options.exchange == "auto":
            return None
        raise
    size = frame.nbytes if options.factorized else 16*mapping.size**2
    # Matrix mode releases the RI half transforms before sampling the grid.
    # Factorized mode retains them instead of the projected matrix.
    if not options.fits(size+required_grid):
        return None
    products = PairProducts.fit(g.lattice, g.sites, g.species, g.orbitals, sym.k, sym.weights,
                                np.diff(orbitals.offsets), frame, g.ri, g.thresholds, comm,
                                options.limit-size-(required_grid if options.factorized else 0),
                                grad_thresholds=g.grad_thresholds if g.cal_force and options.factorized else None)
    if products is None:
        if options.require_exchange:
            raise MemoryError("RI half transforms and any cached gradients exceed symmetry_memory_mib")
        return None
    # P is spin summed. The shared direct kernel is unsigned, in Hartree.
    scale = -2*g.alpha/(g.degeneracy*len(sym.k))
    if options.factorized:
        action = factorized_exchange(options, products, mapping.operations, partner, slice(None),
                                     slice(None), scale, comm, required_grid+frame.nbytes)
        action.nbytes += frame.nbytes  # Owned by this SCF cache, unlike LR/DFPT's KS frame.
        return action
    return project_exchange(products, mapping.operations, partner, slice(None), slice(None),
                            [mapping], scale, comm)[0]


def prepare_integrals(orbitals, options):
    """Plan fixed-geometry exchange and representative-grid caches together."""
    sym = orbitals.sym
    if not options.enabled:
        return None
    mapping = InvariantDensityMap(sym, orbitals.s, orbitals.blocks)
    partner = np.arange(len(sym.k))
    orbits = grid = None
    required_grid = 0
    if options.grid != "ao":
        orbits = GridOrbits(orbitals.domain, mapping.operations, np.zeros(3))
        required_grid = options.required_grid(*orbits.storage(len(sym.k), mapping.n, mapping))
    frame = mapping.orbital_frame()
    kernel = _exchange(orbitals, options, mapping, frame, partner, required_grid)
    if orbits is not None:
        grid = DensityMap.prepare(orbits, orbitals.grid, sym.k, frame, sym.weights, partner,
                                  slice(None), slice(None), mapping, options,
                                  0 if kernel is None else kernel.nbytes)
    if grid is None and kernel is None:
        return None
    return SCFIntegrals(mapping, grid, kernel, orbitals.gamma)
