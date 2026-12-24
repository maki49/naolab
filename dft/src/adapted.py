"""Bind shared pair integrals to SCF's AO density and potential interface."""
from dataclasses import dataclass

import numpy as np

from ao.products import PairProducts
from ao.ri import bvk_mesh
from symbasis.exchange import project_exchange
from symbasis.grid import DensityMap, GridOrbits
from symbasis.invariant import InvariantDensityMap


@dataclass
class SCFIntegrals:
    """Fixed-geometry maps. Both operators consume the same packed density."""
    mapping: InvariantDensityMap
    grid: DensityMap | None
    kernel: np.ndarray | None
    gamma: bool

    def _potential(self, vector):
        v = self.mapping.unpack_potential(vector)
        return v.real if self.gamma else v

    def project(self, field):
        return self._potential(self.grid.project(field))

    def density(self, p):
        mesh = self.grid.orbits.domain.mesh
        return self.grid.density(p).real.reshape(-1, *mesh[1:])

    def exchange(self, p):
        return self._potential(self.kernel @ p)[None]


def _exchange(orbitals, options, mapping, frame, partner):
    g, sym, comm = orbitals.g, orbitals.sym, orbitals.comm
    if not g.alpha or options.exchange == "ao":
        return None
    try:
        bvk_mesh(sym.k, sym.weights)
    except ValueError:
        if options.exchange == "auto":
            return None
        raise
    size = 16*mapping.size**2
    if not options.fits(size):
        return None
    products = PairProducts.fit(g.lattice, g.sites, g.species, g.orbitals, sym.k, sym.weights,
                                np.diff(orbitals.offsets), frame, g.ri, g.thresholds, comm,
                                options.limit-size)
    if products is None:
        if options.exchange == "matrix":
            raise MemoryError("RI half transforms exceed symmetry_memory_mib")
        return None
    # P is spin summed. The shared direct kernel is unsigned, in Hartree.
    scale = -2*g.alpha/(g.degeneracy*len(sym.k))
    return project_exchange(products, mapping.operations, partner, slice(None), slice(None),
                            [mapping], scale, comm)[0]


def prepare_integrals(orbitals, options):
    """Release the common orbital frame and RI half transforms before iterating."""
    sym = orbitals.sym
    if not options.enabled:
        return None
    mapping = InvariantDensityMap(sym, orbitals.s, orbitals.blocks)
    frame = mapping.orbital_frame()
    partner = np.arange(len(sym.k))
    kernel = _exchange(orbitals, options, mapping, frame, partner)
    grid = None
    if options.grid != "ao":
        orbits = GridOrbits(orbitals.domain, mapping.operations, np.zeros(3))
        grid = DensityMap.prepare(orbits, orbitals.grid, sym.k, frame, sym.weights, partner,
                                  slice(None), slice(None), mapping, options,
                                  0 if kernel is None else kernel.nbytes)
    if grid is None and kernel is None:
        return None
    return SCFIntegrals(mapping, grid, kernel, orbitals.gamma)
