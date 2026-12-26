"""Position integrals with the reference bra in cell zero, in Bohr."""
from functools import cached_property

import numpy as np

from periodic.images import image_displacements
from .two_center import _table


class PositionIntegrals:
    """Tabulate the two bra-centred first moments once per TwoCenter radial mesh."""
    def __init__(self, tables):
        self.tables = tables

    @cached_property
    def orbital(self):
        return _table(self.tables.basis, self.tables.basis, "S", self.tables._mesh, with_first_moment=True)

    @cached_property
    def projector(self):
        return _table(self.tables.basis, self.tables.beta, "S", self.tables._mesh, with_first_moment=True)

    def pairs(self, lattice, sites, species, *, projectors=False):
        """Yield i, j, image shifts, overlaps and Cartesian moments, batched over ket images."""
        t = self.tables
        moment = self.projector if projectors else self.orbital
        ket_basis = t.beta if projectors else t.basis
        kets = t.projector_channels if projectors else t.orbitals
        sites = np.asarray(sites)
        for j, jt in enumerate(species):
            ket = kets[jt]
            if not len(ket):
                continue
            for i, it in enumerate(species):
                reach = t.basis.rcut_max(it) + ket_basis.rcut_max(jt)
                shifts, dr = image_displacements(lattice, sites[j] - sites[i], reach)
                if not len(shifts):
                    continue
                s, local = moment.first_moment_batch(t.orbitals[it], ket, dr)
                x = np.moveaxis(local, -1, 1) + sites[i, :, None, None]*s[:, None]
                yield i, j, shifts, s, x


def position_blocks(tables, lattice, sites, species, *, projectors=False):
    """Return (i,j,R) -> <phi_i,0|r|ket_j,R>, shape (3,ni,nj), for AOs or UPF projectors."""
    result = {}
    for i, j, shifts, _, x in tables.position.pairs(lattice, sites, species, projectors=projectors):
        for shift, block in zip(shifts, x):
            result[i, j, tuple(shift)] = block
    return result
