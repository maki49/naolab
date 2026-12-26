"""Explicit Gamma derivatives for a selected real, closed-shell TDA root."""
from types import SimpleNamespace

import numpy as np

from ao import fvl
from symbasis.derivatives import symmetric_grid_forces
from symbasis.force_orbits import closed_line, density_character
from symbasis.grid import GridOrbits
from symbasis.group import scalar_operations


class GammaDerivatives:
    """Use the stabilizer of the actual transition line, including its sign."""

    def __init__(self, domain, grid, offsets, ground, *, geometry=None):
        self.domain, self.grid, self.offsets = domain, grid, offsets
        self.ground = ground
        self.operations = ()
        self.k = np.zeros((1, 3))
        self._group = None
        if geometry is None:
            return
        from abacus_io import load_orbitals
        lattice, sites, species, files = geometry
        basis = load_orbitals(files)
        g = SimpleNamespace(k=self.k, weights=np.ones(1), mesh=domain.mesh, lattice=lattice,
                            sites=sites, species=species, basis=basis)
        operations = tuple(scalar_operations(g))
        if len(operations) < 2:
            return
        self.gs = domain.full_density(grid, ground)[None]
        self.operations = tuple(op for op in operations if density_character(op, self.k, self.gs))
        self.tiles = grid
        if len(self.operations) > 1 and domain.comm is not None:
            # AO rectangles are distributed independently of the FFT slabs.
            from pyabacus.ModuleGint import GridIntegrator
            self.tiles = GridIntegrator(lattice, sites, species, basis, domain.mesh, grid_slice=domain.real_slice)

    def _line(self, directed):
        # An operation mixing degenerate partners is not a symmetry of the
        # selected root, even when its eigenvalue is unchanged.
        p = None if directed is None else self.domain.full_density(self.grid, directed)[None]
        indices, signs = [], []
        for i, op in enumerate(self.operations):
            sign = 1 if p is None else density_character(op, self.k, p, signed=True)
            if sign:
                indices.append(i)
                signs.append(sign)
        ops = tuple(self.operations[i] for i in indices)
        if len(ops) < 2 or not closed_line(ops, signs):
            return (), None
        if indices != self._group:
            self.orbits = GridOrbits(self.domain, ops, np.zeros(3))
            self._group = indices
        return ops, np.asarray(signs)

    def forces(self, terms, *, transition=None):
        """Return the subgroup and moving-AO force per term, transition first.

        terms contains (field, DM) pairs with even DMs. The optional transition
        supplies (field, symmetric DM, directed DM). The field can be arbitrary.
        """
        if transition is not None:
            terms = [transition[:2], *terms]
        groups, forces = [()]*len(terms), [None]*len(terms)
        if len(self.operations) > 1:
            ops, signs = self._line(None if transition is None else transition[2])
            if ops:
                selected = {}
                for i, (field, dm) in enumerate(terms):
                    p = self.gs if dm is self.ground else self.domain.full_density(self.grid, dm)[None]
                    character = signs if i == 0 and transition is not None else np.ones(len(ops))
                    # The relaxed density contains Z. A broken symmetry in Z
                    # should only disable the terms that actually use it.
                    if dm is self.ground or all(density_character(op, self.k, p, signed=True) == sign
                                                for op, sign in zip(ops, character)):
                        selected[i] = field, p, character
                if selected:
                    reduced = symmetric_grid_forces(self.orbits, ops, self.tiles, self.k,
                                                    np.ones(1), list(selected.values()))
                    for i, force in zip(selected, reduced):
                        groups[i], forces[i] = ops, force
        for i, (field, dm) in enumerate(terms):
            if forces[i] is None:
                forces[i] = fvl(self.grid, field, dm, offsets=self.offsets)
        return groups, forces
